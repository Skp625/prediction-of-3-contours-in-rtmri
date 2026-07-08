#!/usr/bin/env python3
# ==========================================================
# INFERENCE PIPELINE - CONTOUR PREDICTION
# ==========================================================
# Loads 3 trained residual models (contour1, contour2, contour3),
# reads prev.mat / next.mat from TestFiles/, predicts the middle
# contour for each, and saves:
#   - predicted.mat              (annotation.contour1/2/3, 100x2 each)
#   - prediction_visualization.png
#
# IMPORTANT - THIS SCRIPT DOES NOT:
#   - read or access any ground-truth (gt.mat)
#   - compute DTW or any evaluation metric
#   - save or modify prev.mat / next.mat (input files)
# ==========================================================

import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_POINTS = 100
RESIDUAL_SCALE = 0.001  # same for all 3 models (per training scripts)

CONTOUR_NAMES = ["contour1", "contour2", "contour3"]
CONTOUR_COLORS = {"contour1": "#2e8b57", "contour2": "#ff9900", "contour3": "#7d3fc2"}


# ==========================================================
# MODEL DEFINITION
# All three trained models share the identical architecture:
# a single Linear(400 -> 200) layer mapping [prev|future] -> residual
# (verified from the .pth state_dicts: fc.weight [200,400], fc.bias [200])
# ==========================================================
class LinearResidualModel(nn.Module):
    def __init__(self, n_points=N_POINTS):
        super().__init__()
        self.n_points = n_points
        self.fc = nn.Linear(200 + 200, n_points * 2)

    def forward(self, prev_pts, future_pts):
        batch = prev_pts.size(0)
        x = torch.cat([prev_pts.view(batch, -1), future_pts.view(batch, -1)], dim=1)
        residual = self.fc(x)
        return residual.view(batch, self.n_points, 2)


def load_model(weights_path):
    model = LinearResidualModel().to(DEVICE)
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    return model


# ==========================================================
# PREPROCESSING (identical to training scripts)
# ==========================================================
def resample(pts, n=N_POINTS):
    """Arc-length resample a contour (Nx2) to exactly n points."""
    pts = np.array(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        pts = pts.T if pts.shape[0] == 2 else None
    if pts is None or len(pts) < 2:
        raise ValueError("Contour has fewer than 2 valid points after loading.")
    diffs = np.diff(pts, axis=0)
    arc = np.concatenate([[0], np.cumsum(np.sqrt((diffs ** 2).sum(1)))])
    if arc[-1] == 0:
        raise ValueError("Degenerate contour (zero arc length).")
    arc /= arc[-1]
    _, idx = np.unique(arc, return_index=True)
    arc, pts = arc[idx], pts[idx]
    if len(arc) < 2:
        raise ValueError("Contour has fewer than 2 unique points after dedup.")
    t = np.linspace(0, 1, n)
    fx = interp1d(arc, pts[:, 0], kind="linear", fill_value="extrapolate")
    fy = interp1d(arc, pts[:, 1], kind="linear", fill_value="extrapolate")
    return np.stack([fx(t), fy(t)], axis=1).astype(np.float32)


def normalize_pair(prev_pts, future_pts):
    """Mean/std computed from prev+future ONLY (no GT), exactly as in training."""
    all_pts = np.concatenate([prev_pts, future_pts], axis=0)
    mean = all_pts.mean(axis=0)
    std = all_pts.std(axis=0) + 1e-6
    prev_norm = (prev_pts - mean) / std
    future_norm = (future_pts - mean) / std
    return prev_norm, future_norm, mean, std


# ==========================================================
# READING TEST INPUT FILES (prev.mat / next.mat)
# ==========================================================
def _extract_contour_from_struct(struct_obj, contour_name):
    """Pull a contour array out of a loaded .mat struct/array, trying the
    common layouts this project uses."""
    val = getattr(struct_obj, contour_name)
    return np.array(val, dtype=np.float32)


def load_contours_from_mat(mat_path):
    """
    Reads a prev.mat / next.mat file and returns a dict:
        {"contour1": Nx2 array, "contour2": Nx2 array, "contour3": Nx2 array}

    Supports two layouts:
      1) mat['annotation'] is a struct (single) with .contour1/.contour2/.contour3
      2) mat['annotation'] is a struct array -> uses the first element
      3) mat['contour1'], mat['contour2'], mat['contour3'] exist directly at top level
    """
    mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)

    if "annotation" in mat:
        ann = mat["annotation"]
        # struct array -> take first frame; single struct -> use directly
        if isinstance(ann, np.ndarray):
            ann = ann.flat[0]
        contours = {name: _extract_contour_from_struct(ann, name) for name in CONTOUR_NAMES}
        return contours

    # Fallback: top-level keys
    contours = {}
    for name in CONTOUR_NAMES:
        if name not in mat:
            raise KeyError(
                f"Could not find '{name}' in {mat_path}. "
                f"Expected either mat['annotation'].{name} or mat['{name}']."
            )
        contours[name] = np.array(mat[name], dtype=np.float32)
    return contours


# ==========================================================
# INFERENCE FOR ONE CONTOUR
# ==========================================================
def predict_contour(model, prev_raw, future_raw):
    prev_100 = resample(prev_raw, N_POINTS)
    future_100 = resample(future_raw, N_POINTS)

    prev_norm, future_norm, mean, std = normalize_pair(prev_100, future_100)
    linear_norm = (prev_norm + future_norm) / 2.0

    prev_t = torch.tensor(prev_norm, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    future_t = torch.tensor(future_norm, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_residual = model(prev_t, future_t).cpu().numpy()[0]

    pred_norm = linear_norm + RESIDUAL_SCALE * pred_residual
    pred_original = pred_norm * std + mean
    return pred_original.astype(np.float32)  # (100, 2)


# ==========================================================
# SAVE OUTPUTS
# ==========================================================
def save_predicted_mat(predictions, out_path):
    """Saves predicted.mat with an 'annotation' struct whose field names
    match the dataset structure exactly (contour1, contour2, contour3)."""
    annotation = {name: predictions[name] for name in CONTOUR_NAMES}
    sio.savemat(out_path, {"annotation": annotation})


def save_visualization(predictions, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, name in zip(axes, CONTOUR_NAMES):
        pts = predictions[name]
        closed = np.vstack([pts, pts[0]])
        color = CONTOUR_COLORS[name]
        ax.plot(closed[:, 0], closed[:, 1], "-", color=color, linewidth=1.5)
        ax.scatter(pts[:, 0], pts[:, 1], color=color, s=12)
        ax.set_title(name.capitalize())
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()  # image-style coordinates
    fig.suptitle("Predicted Contours", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ==========================================================
# MAIN
# ==========================================================
def run_inference(test_dir, model_paths, output_dir):
    test_dir = Path(test_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prev_path = test_dir / "prev.mat"
    next_path = test_dir / "next.mat"
    if not prev_path.exists() or not next_path.exists():
        raise FileNotFoundError(
            f"Expected prev.mat and next.mat inside {test_dir}. "
            f"Found: {list(test_dir.glob('*.mat'))}"
        )

    print(f"Reading input files from: {test_dir}")
    prev_contours = load_contours_from_mat(prev_path)
    next_contours = load_contours_from_mat(next_path)

    print("Loading trained models...")
    models = {name: load_model(model_paths[name]) for name in CONTOUR_NAMES}

    predictions = {}
    for name in CONTOUR_NAMES:
        print(f"Running inference for {name}...")
        predictions[name] = predict_contour(
            models[name], prev_contours[name], next_contours[name]
        )

    predicted_mat_path = output_dir / "predicted.mat"
    viz_path = output_dir / "prediction_visualization.png"

    save_predicted_mat(predictions, predicted_mat_path)
    print(f"Saved predictions -> {predicted_mat_path}")

    save_visualization(predictions, viz_path)
    print(f"Saved visualization -> {viz_path}")

    return {f"{name}_prediction": predictions[name] for name in CONTOUR_NAMES}


def parse_args():
    parser = argparse.ArgumentParser(description="Contour prediction inference pipeline")
    parser.add_argument("--test_dir", type=str, default="TestFiles",
                         help="Folder containing prev.mat and next.mat")
    parser.add_argument("--contour1_model", type=str, default="contour1_best.pth")
    parser.add_argument("--contour2_model", type=str, default="contour2_best.pth")
    parser.add_argument("--contour3_model", type=str, default="contour3_best.pth")
    parser.add_argument("--output_dir", type=str, default=".",
                         help="Where predicted.mat and prediction_visualization.png are saved")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model_paths = {
        "contour1": args.contour1_model,
        "contour2": args.contour2_model,
        "contour3": args.contour3_model,
    }
    run_inference(args.test_dir, model_paths, args.output_dir)
    print("\n✅ Inference complete.")
