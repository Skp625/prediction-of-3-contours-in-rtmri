# Contour Prediction — Inference Pipeline

This project predicts an in-between contour (`contour1`, `contour2`, `contour3`) given a
**previous** and a **future/next** frame's contours, using three independently trained
residual regression models — one per contour type. The inference pipeline loads the three
trained models, reads `prev.mat` / `next.mat`, runs prediction, and saves the results as
`predicted.mat` and `prediction_visualization.png`.

---

## 1. Model Details

### 1.1 Model Architecture

Each contour (`contour1`, `contour2`, `contour3`) has its own independently trained model.
All three share the **exact same architecture** — a single fully-connected (linear) layer:

```
Input:  prev_contour (100 x 2) + future_contour (100 x 2)  -> flattened to a 400-dim vector
Layer:  nn.Linear(400, 200)
Output: reshaped to (100, 2)  -> predicted RESIDUAL, not the final contour directly
```

```python
class LinearResidualModel(nn.Module):
    def __init__(self, n_points=100):
        super().__init__()
        self.fc = nn.Linear(200 + 200, n_points * 2)

    def forward(self, prev_pts, future_pts):
        batch = prev_pts.size(0)
        x = torch.cat([prev_pts.view(batch, -1), future_pts.view(batch, -1)], dim=1)
        residual = self.fc(x)
        return residual.view(batch, n_points, 2)
```

This was verified directly against the saved `.pth` weight files — each contains only
`fc.weight` of shape `[200, 400]` and `fc.bias` of shape `[200]`, confirming a single linear
layer per model.

### 1.2 Overall Approach

The task is framed as **temporal contour interpolation with residual correction**:

1. Given a `prev` contour (frame `i-n`) and a `future` contour (frame `i+n`), a simple
   **linear baseline** is first computed: `linear = (prev + future) / 2`.
2. The neural network **does not predict the contour directly**. Instead, it predicts a
   small **residual correction** on top of the linear baseline. This residual is scaled down
   by a fixed `RESIDUAL_SCALE = 0.001` before being added, keeping the network's contribution
   a fine correction rather than a full reconstruction — this stabilizes training and prevents
   the tiny linear model from overfitting/diverging.
3. Final prediction = `linear_baseline + RESIDUAL_SCALE * model_output`, followed by
   denormalization back to original coordinate space.

This "predict-the-residual-on-a-baseline" design is why all three networks can be as simple
as a single linear layer — the linear averaging baseline already does most of the work, and
the network only needs to learn a small correction.

---

## 2. Preprocessing

The same preprocessing is applied identically at training and inference time.

### 2.1 Interpolation / Resampling Method

Each raw contour (arbitrary number of points) is resampled to a fixed **100 points** using
**arc-length parameterized linear interpolation**:

1. Compute the Euclidean distance between consecutive points (`diffs`).
2. Compute the cumulative arc length and normalize it to the range `[0, 1]`.
3. Remove duplicate arc-length values (`np.unique`) to keep the interpolant well-defined.
4. Interpolate `x` and `y` coordinates independently as functions of normalized arc length
   using `scipy.interpolate.interp1d(kind="linear", fill_value="extrapolate")`.
5. Sample at 100 uniformly spaced arc-length positions (`np.linspace(0, 1, 100)`).

This ensures every contour — regardless of its original point count — is represented as a
uniformly-spaced `(100, 2)` array before being fed to the model.

### 2.2 Normalization Method

Per-sample **z-score normalization**, computed **only from the `prev` and `future` contours**
(never from ground truth, so this is safe/consistent to use at inference time):

```python
all_pts = concatenate(prev_pts, future_pts)
mean = all_pts.mean(axis=0)      # per-axis (x, y) mean
std  = all_pts.std(axis=0) + 1e-6  # per-axis (x, y) std, epsilon for stability

prev_norm   = (prev_pts   - mean) / std
future_norm = (future_pts - mean) / std
```

Both `mean` and `std` are cached and reused later to **denormalize** the model's output back
into original coordinate space (see Postprocessing).

### 2.3 Feature Engineering

No hand-crafted features beyond the geometry itself. The only engineered "feature" fed to the
model is the **linear baseline** (`(prev_norm + future_norm) / 2`), which is used both as a
model residual reference and directly as an input signal to the correction target.

### 2.4 Other Preprocessing Steps

- **Offset-based pair construction (training only):** during training, for every frame `i`
  in a sequence, `(prev = frame[i-n], future = frame[i+n])` pairs were built for **all valid
  offsets `n`**, with `frame[i]` as the target. This augments the dataset with many
  prev/future gaps rather than only adjacent frames. *(Not relevant to inference — inference
  simply uses whatever single `prev.mat` / `next.mat` pair is provided.)*
- **No data augmentation** (rotation/flip/noise) was used for any of the three models.
- Contours failing resampling (degenerate/too few points) are skipped/rejected.

---

## 3. Hyperparameters

All three models were trained with the same overall recipe; a few values differ per contour
(noted below).

| Hyperparameter        | Contour 1 | Contour 2 | Contour 3 |
|------------------------|-----------|-----------|-----------|
| Learning rate           | `1e-5`    | `1e-4`    | `1e-4`    |
| Batch size               | 64        | 64        | 64        |
| Epochs (max)             | 120       | 120       | 120       |
| Early-stopping patience  | 30        | 30        | 40        |
| Optimizer                | AdamW     | AdamW     | AdamW     |
| Weight decay              | `1e-3`    | `1e-3`    | `1e-3`    |
| LR scheduler              | `ReduceLROnPlateau` (factor 0.5, patience 10) | `ReduceLROnPlateau` (factor 0.5, patience 8) | `ReduceLROnPlateau` (factor 0.5, patience 8) |
| Residual scale             | `0.001`   | `0.001`   | `0.001`   |
| Smoothness loss weight      | `0.01`    | `0.01`    | `0.01`    |

**Loss function** (identical for all three models):

```
final_prediction = linear_baseline + RESIDUAL_SCALE * model_output
target           = linear_baseline + true_residual

reg_loss    = HuberLoss(delta=1.0)(final_prediction, target)
smooth_loss = mean((diff of final_prediction along contour points)^2)
total_loss  = reg_loss + SMOOTH_WEIGHT * smooth_loss
```

- **HuberLoss** (delta=1.0) is used instead of plain MSE for robustness to outlier points.
- **Smoothness regularization** penalizes large jumps between consecutive predicted contour
  points (first-order difference along the 100 points), encouraging smoother contour shapes.
- Gradients are clipped to a max norm of `1.0` during training (`clip_grad_norm_`).
- Model selection: the checkpoint with the **lowest dev-set loss** is saved as `*_best.pth`
  (this is what should be used for inference).

---

## 4. Postprocessing

Steps applied to the raw model output to produce the final usable contour.

### 4.1 Residual Addition

The model output is **not** the final contour — it is a residual correction applied on top
of the linear baseline, scaled by `RESIDUAL_SCALE = 0.001`:

```python
linear_norm = (prev_norm + future_norm) / 2.0
pred_norm   = linear_norm + RESIDUAL_SCALE * model(prev_norm, future_norm)
```

### 4.2 Denormalization Method

The prediction (still in normalized space) is converted back to original coordinate space
using the **same `mean`/`std`** computed during preprocessing for that specific `prev`/`future`
pair:

```python
pred_original = pred_norm * std + mean
```

### 4.3 Coordinate Reconstruction

Output is a `(100, 2)` array of `(x, y)` coordinates per contour, in the same coordinate
space/units as the original input contours (no further coordinate transforms are applied).

### 4.4 Output Transformations

None beyond denormalization — no smoothing, filtering, or clipping is applied post-inference
(smoothness is already encouraged during training via the loss function).

### 4.5 Operations After Model Prediction

1. Repeat the above (predict → residual add → denormalize) independently for `contour1`,
   `contour2`, `contour3` using their respective trained models.
2. Package all three `(100, 2)` predictions into a MATLAB-compatible `annotation` struct with
   field names `contour1`, `contour2`, `contour3` (matching the original dataset structure)
   and save as `predicted.mat`.
3. Plot all three predicted contours (closed loop, points + connecting line) side-by-side and
   save as `prediction_visualization.png`.

**Note:** No ground-truth data is read, and no evaluation metric (e.g. DTW) is computed during
inference — this pipeline only produces predictions.

---

## 5. Execution

### 5.1 Required Package Installations

```bash
pip install torch numpy scipy matplotlib
```

| Package     | Purpose                                   |
|-------------|--------------------------------------------|
| `torch`     | Loading models and running inference        |
| `numpy`     | Array operations                             |
| `scipy`     | `.mat` file I/O (`scipy.io`) and interpolation (`scipy.interpolate`) |
| `matplotlib`| Saving the prediction visualization           |

(Optional `requirements.txt`)
```
torch
numpy
scipy
matplotlib
```

### 5.2 Expected Folder Structure

```
project/
├── inference.py
├── contour1_best.pth
├── contour2_best.pth
├── contour3_best.pth
└── TestFiles/
    ├── prev.mat
    └── next.mat
```

### 5.3 Steps to Run the Inference Script

```bash
python inference.py \
  --test_dir TestFiles \
  --contour1_model contour1_best.pth \
  --contour2_model contour2_best.pth \
  --contour3_model contour3_best.pth \
  --output_dir .
```

| Argument            | Default          | Description                                  |
|---------------------|------------------|-----------------------------------------------|
| `--test_dir`         | `TestFiles`      | Folder containing `prev.mat` and `next.mat`     |
| `--contour1_model`   | `contour1_best.pth` | Path to trained Contour 1 model weights       |
| `--contour2_model`   | `contour2_best.pth` | Path to trained Contour 2 model weights       |
| `--contour3_model`   | `contour3_best.pth` | Path to trained Contour 3 model weights       |
| `--output_dir`       | `.`              | Where `predicted.mat` / `prediction_visualization.png` are written |

The script automatically uses a GPU if available (`torch.cuda.is_available()`), otherwise
falls back to CPU.

### 5.4 Input Files

- **`prev.mat`** — the "previous" frame. Contains contour data for `contour1`, `contour2`,
  `contour3`, either as `annotation.contourX` (MATLAB struct) or top-level `contourX` arrays.
- **`next.mat`** — the "future/next" frame, same structure as `prev.mat`.

Each contour inside these files can have an arbitrary number of raw points — the pipeline
resamples them to 100 points internally.

### 5.5 Output Files

- **`predicted.mat`** — a MATLAB file containing an `annotation` struct with fields:
  - `contour1` — `(100, 2)` array
  - `contour2` — `(100, 2)` array
  - `contour3` — `(100, 2)` array

  Field names match the original dataset structure exactly, so this file can be loaded with
  the same code used to load training/dev/test data (`sio.loadmat(..., struct_as_record=False)`).

- **`prediction_visualization.png`** — a single image with 3 side-by-side subplots, one per
  contour, each showing the predicted 100-point contour as a closed, colored loop.

### 5.6 Constraints Honored by This Pipeline

- Does **not** read or access any ground-truth file (`gt.mat`).
- Does **not** compute DTW or any other evaluation metric.
- Does **not** save or modify the input files (`prev.mat` / `next.mat`) — read-only access.
