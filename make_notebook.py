import nbformat.v4 as nbf
from pathlib import Path
import textwrap, json, os, re

nb = nbf.new_notebook()
cells = []

def md(s):
    cells.append(nbf.new_markdown_cell(textwrap.dedent(s).strip()+"\n"))
def code(s):
    cells.append(nbf.new_code_cell(textwrap.dedent(s).strip()+"\n"))

# -------------------------
# Notebook content
# -------------------------
md(r"""
# Analysing Intrinsic Dimensions and Generalisation Error (Grokking)

This notebook is a **self-contained** implementation of the analysis described in the report section:

**“Analysing Intrinsic Dimensions and Generalisation Error”**.

It is designed to produce **paper-ready plots and tables** for:
- intrinsic metric trajectories (per layer),
- smoothed derivatives,
- **lead–lag association** between intrinsic dynamics and accuracy dynamics,
- confidence intervals (bootstrap / Fisher z),
- statistical significance (permutation tests with temporal dependence),
- **granulated Kendall** within-sweep robustness.

> **Data expectation**: the notebook can load your existing logs (e.g. `loggs/<run_id>/{args.json, metrics.csv, dims.csv}`).
> If those files are not found, it generates **synthetic example runs** so that all code executes end-to-end.

---

## Contents
1. Setup
2. Data loading (real logs or synthetic fallback)
3. Basic run diagnostics and regime selection (grokking / early generalization / overfitting)
4. Metric trajectories and “grokking-time” annotation plots
5. Smoothing + rolling-OLS derivatives
6. Lead–lag association curves (Pearson, Spearman, Kendall)
7. Confidence intervals (bootstrap, Fisher z) and permutation tests (block-shuffle max-statistic)
8. Signal-time extraction and lead-time (Δt) distributions
9. Granulated Kendall Ψ within hyperparameter sweeps
10. Exporting figures/tables for your report
""")

code(r"""
# =====================
# 1) Setup / Imports
# =====================

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from scipy import stats
from scipy.signal import savgol_filter

# Optional: nicer tick formatting
from matplotlib.ticker import MaxNLocator

# Reproducibility for synthetic fallback + bootstrap/permutation
RNG = np.random.default_rng(0)

# Plot defaults (matplotlib only, paper-friendly)
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
""")

md(r"""
## 2) Data loading

We assume each run directory contains:
- `args.json` (hyperparameters)
- `metrics.csv` with columns like: `epoch, metric_name, input_type, value`
- `dims.csv` with columns like: `epoch, metric_name, layer, value`

This matches the schema used in your `dimensions.ipynb`.
""")

code(r""" # not working
# =====================
# 2) Data loading utils
# =====================

@dataclass
class Run:
    run_id: str
    path: Path
    args: dict
    metrics: pd.DataFrame
    dims: pd.DataFrame

def _load_json(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def discover_runs(log_root: Path) -> Dict[str, Run]:
  
    runs = {}
    if not log_root.exists():
        return runs

    for run_dir in sorted([p for p in log_root.iterdir() if p.is_dir()]):
        args_p = run_dir / "args.json"
        metrics_p = run_dir / "metrics.csv"
        dims_p = run_dir / "dims.csv"
        if not (args_p.exists() and metrics_p.exists() and dims_p.exists()):
            continue

        args = _load_json(args_p)
        metrics = pd.read_csv(metrics_p)
        dims = pd.read_csv(dims_p)

        # Basic schema normalisation
        for df in (metrics, dims):
            if "epoch" in df.columns:
                df["epoch"] = pd.to_numeric(df["epoch"], errors="coerce")
            if "value" in df.columns:
                df["value"] = pd.to_numeric(df["value"], errors="coerce")

        run_id = run_dir.name
        runs[run_id] = Run(run_id=run_id, path=run_dir, args=args, metrics=metrics, dims=dims)

    return runs

# ---- Synthetic fallback (so notebook is runnable even without logs) ----

def _make_sigmoid(x, x0, k):
    return 1 / (1 + np.exp(-k * (x - x0)))

def make_synthetic_runs(
    n_runs: int = 24,
    n_points: int = 500,
    epoch_max: int = 80000,
) -> Dict[str, Run]:
   
    runs = {}
    epochs = np.linspace(0, epoch_max, n_points)

    # synthetic hyperparameter grid (rough)
    train_fracs = np.linspace(0.39, 0.45, 4)
    lrs = np.linspace(0.05, 0.2, 4)
    wds = np.array([0.0, 3e-4, 3e-3, 3e-2])

    for i in range(n_runs):
        tf = float(RNG.choice(train_fracs))
        lr = float(RNG.choice(lrs))
        wd = float(RNG.choice(wds))

        # grokking time depends on hyperparams (toy)
        base = (0.45 - tf) * 1.5 + (0.2 - lr) * 0.6 + (0.03 - wd) * 0.2
        tgrok = int(np.clip(epoch_max * (0.25 + 0.5 * base + 0.15 * RNG.normal()), 5000, epoch_max * 0.95))

        # test acc: plateau then sigmoid
        acc = 1/113 + 0.02*RNG.normal(size=len(epochs))
        acc += 0.95 * _make_sigmoid(epochs, tgrok, k=8/epoch_max*500)  # steep-ish jump
        acc = np.clip(acc, 0, 1)

        # train acc: reaches 1 early
        train_acc = np.clip(_make_sigmoid(epochs, epoch_max*0.05, k=8/epoch_max*400) + 0.02*RNG.normal(size=len(epochs)), 0, 1)

        # loss: can increase then drop for grokking; keep simple
        loss = 1.5 + 0.8*_make_sigmoid(epochs, epoch_max*0.1, k=8/epoch_max*250)
        loss -= 1.0*_make_sigmoid(epochs, tgrok, k=8/epoch_max*500)
        loss = np.clip(loss + 0.05*RNG.normal(size=len(epochs)), 0.05, None)

        # dims metrics per layer (3 layers)
        layers = ["layers.0", "layers.1", "layers.2"]
        dims_rows = []
        for li, layer in enumerate(layers):
            # metric peak earlier in shallow layers (toy)
            peak = tgrok * (0.6 + 0.15*(2-li))  # layer0 earlier
            peak = np.clip(peak, 1000, epoch_max)
            rise = _make_sigmoid(epochs, peak*0.6, k=8/epoch_max*180) * (1.0 + 0.2*li)
            fall = _make_sigmoid(epochs, peak, k=8/epoch_max*180) * (1.0 + 0.2*li)

            # Example metrics:
            pca_pr = 60 + 30*rise - 40*fall + 1.0*RNG.normal(size=len(epochs))
            corr_dim = 12 + 8*rise - 9*fall + 1.5*RNG.normal(size=len(epochs))
            mst_alpha = 0.92 - 0.04*rise + 0.08*fall + 0.01*RNG.normal(size=len(epochs))

            for e, v in zip(epochs, pca_pr):
                dims_rows.append((e, "pca_participation_ratio", layer, float(v)))
            for e, v in zip(epochs, corr_dim):
                dims_rows.append((e, "corr_dim", layer, float(v)))
            for e, v in zip(epochs, mst_alpha):
                dims_rows.append((e, "mst_alpha", layer, float(v)))

        dims = pd.DataFrame(dims_rows, columns=["epoch", "metric_name", "layer", "value"])

        # metrics df
        metrics = pd.DataFrame({
            "epoch": np.concatenate([epochs, epochs, epochs]),
            "metric_name": (["accuracy"]*len(epochs) + ["accuracy"]*len(epochs) + ["loss"]*len(epochs)),
            "input_type": (["test"]*len(epochs) + ["train"]*len(epochs) + ["train"]*len(epochs)),
            "value": np.concatenate([acc, train_acc, loss]),
        })

        args = {"train_fraction": tf, "lr": lr, "weight_decay": wd, "synthetic": True}
        run_id = f"synthetic_{i:03d}"
        runs[run_id] = Run(run_id=run_id, path=Path("."), args=args, metrics=metrics, dims=dims)

    return runs


# ---- Load real runs if present, else synthetic fallback ----

LOG_ROOT = Path("loggs")  # change if needed
runs = discover_runs(LOG_ROOT)

if len(runs) == 0:
    print(f"No runs found under {LOG_ROOT.resolve()}. Using synthetic fallback so notebook runs end-to-end.")
    runs = make_synthetic_runs()

print(f"Loaded {len(runs)} runs.")
""")

md(r"""
### Quick view of hyperparameters

We extract a small run-level table from `args.json` for grouping and slicing.
""")

code(r"""
# ==============================
# Run-level table from args.json
# ==============================

VARYING_KEYS = ["train_fraction", "lr", "weight_decay", "batch_size"]

def runs_table(runs: Dict[str, Run], keys: List[str]) -> pd.DataFrame:
    rows = []
    for rid, r in runs.items():
        row = {"run_id": rid}
        for k in keys:
            row[k] = r.args.get(k, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)

runs_df = runs_table(runs, VARYING_KEYS)
runs_df.head()
""")

md(r"""
## 3) Helper functions: extracting series, smoothing, derivatives, grokking time

### Definitions (as used in the report)
- Let **m(t)** be an intrinsic metric at epoch *t*.
- Let **A(t)** be test accuracy; test error is **E(t)=1−A(t)**.
- Define **grokking time** *t_grok* as the first time a smoothed accuracy crosses a threshold (fallback: largest jump).

### Rolling-OLS slope (derivative estimate)
To suppress noise but preserve abrupt transitions, we estimate derivatives via a **rolling least-squares slope**
on a window of points (as described in the report).
""")

code(r""" # not working
# ============================================
# 3) Series extraction / smoothing / derivatives
# ============================================

def get_series(metrics_or_dims: pd.DataFrame, *, metric_name: str,
               input_type: Optional[str] = None,
               layer: Optional[str] = None,
               agg_layers: Optional[str] = None) -> pd.Series:
   
    df = metrics_or_dims.copy()
    df = df[df["metric_name"] == metric_name]

    if input_type is not None and "input_type" in df.columns:
        df = df[df["input_type"] == input_type]

    if layer is not None and "layer" in df.columns:
        df = df[df["layer"] == layer]

    if agg_layers is not None and "layer" in df.columns:
        if agg_layers == "mean":
            s = df.groupby("epoch")["value"].mean().sort_index()
        elif agg_layers == "median":
            s = df.groupby("epoch")["value"].median().sort_index()
        else:
            raise ValueError("agg_layers must be one of {None,'mean','median'}")
    else:
        s = df.groupby("epoch")["value"].mean().sort_index()

    s = s.dropna()
    return s


def smooth_series(y: pd.Series, method: str = "savgol",
                  window: int = 31, poly: int = 3) -> pd.Series:
   
    if len(y) < window:
        return y.copy()
    x = y.index.to_numpy()
    yy = y.to_numpy()

    if method == "savgol":
        w = window if window % 2 == 1 else window + 1
        # ensure odd and <= len
        if w >= len(yy):
            w = len(yy) - 1 if len(yy) % 2 == 0 else len(yy)
        if w < poly + 2:
            return y.copy()
        ys = savgol_filter(yy, window_length=w, polyorder=min(poly, w-2))
        return pd.Series(ys, index=x, name=y.name)
    elif method == "rolling_mean":
        return y.rolling(window=window, min_periods=max(3, window//3), center=True).mean()
    else:
        raise ValueError("Unknown smoothing method")

def rolling_ols_slope(y: pd.Series, window: int = 21) -> pd.Series:
   
    if len(y) < window:
        return pd.Series(np.nan, index=y.index, name=f"d({y.name})/dt")
    x = y.index.to_numpy(dtype=float)
    v = y.to_numpy(dtype=float)

    half = window // 2
    slopes = np.full_like(v, np.nan, dtype=float)

    for i in range(half, len(v) - half):
        xs = x[i-half:i+half+1]
        ys = v[i-half:i+half+1]
        dx = xs - xs.mean()
        denom = np.sum(dx*dx)
        if denom <= 0:
            continue
        slopes[i] = np.sum(dx*(ys - ys.mean())) / denom

    return pd.Series(slopes, index=y.index, name=f"d({y.name})/dt")


def grokking_time_from_accuracy(acc: pd.Series,
                               smooth: bool = True,
                               smooth_window: int = 51,
                               threshold: float = 0.50) -> Tuple[float, pd.Series]:
    
    if smooth:
        acc_s = smooth_series(acc, method="savgol", window=smooth_window, poly=3)
    else:
        acc_s = acc.copy()

    above = acc_s >= threshold
    if above.any():
        tgrok = float(acc_s.index[above.argmax()])
        return tgrok, acc_s

    dv = np.diff(acc_s.to_numpy())
    if len(dv) == 0:
        return float(acc_s.index.max()), acc_s

    j = int(np.argmax(dv))
    tgrok = float(acc_s.index[j+1])
    return tgrok, acc_s
""")

md(r"""
## 4) Basic diagnostics and regime selection

We recreate the “generalization vs grokking vs overfitting” view from the report.

**Practical definition (editable):**
- **Early generalization**: reaches high test accuracy quickly (small *t_grok*).
- **Grokking**: long plateau near chance, then late rapid rise; final accuracy high.
- **Overfitting**: training accuracy high but test accuracy stays low.

These labels are for plotting and analysis partitioning; adjust thresholds as needed.
""")

code(r""" # not working
# ===================================
# 4) Regime selection / representative
# ===================================

def final_value(s: pd.Series) -> float:
    return float(s.dropna().iloc[-1]) if len(s.dropna()) else np.nan

def estimate_regime(run: Run,
                    acc_threshold: float = 0.95,
                    grok_threshold: float = 0.50,
                    early_grok_epoch: float = 8000,
                    min_plateau_len: int = 25) -> str:
    
    test_acc = get_series(run.metrics, metric_name="accuracy", input_type="test")
    train_acc = get_series(run.metrics, metric_name="accuracy", input_type="train") if "input_type" in run.metrics.columns else pd.Series(dtype=float)

    if len(test_acc) < 10:
        return "unknown"

    tgrok, acc_s = grokking_time_from_accuracy(test_acc, threshold=grok_threshold)
    acc_final = final_value(acc_s)

    chance_level = np.nanmin(acc_s) + 0.02
    pre = acc_s[acc_s.index <= tgrok]
    plateau = (pre < (chance_level + 0.08)).sum() >= min_plateau_len

    if acc_final >= acc_threshold:
        if tgrok <= early_grok_epoch:
            return "early_generalization"
        if plateau:
            return "grokking"
        return "generalization"
    else:
        if len(train_acc) and final_value(train_acc) > 0.98:
            return "overfitting"
        return "low_generalization"


regimes = {rid: estimate_regime(r) for rid, r in runs.items()}
runs_df = runs_df.copy()
runs_df["regime"] = runs_df["run_id"].map(regimes)
runs_df["regime"].value_counts()
""")

code(r"""
def plot_accuracy_loss(run: Run,
                       grok_threshold: float = 0.50,
                       title: str = "",
                       show_train: bool = True):
    test_acc = get_series(run.metrics, metric_name="accuracy", input_type="test")
    train_acc = get_series(run.metrics, metric_name="accuracy", input_type="train") if show_train else None
    loss = get_series(run.metrics, metric_name="loss", input_type="train")

    tgrok, test_acc_s = grokking_time_from_accuracy(test_acc, threshold=grok_threshold)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    ax[0].plot(test_acc.index, test_acc, label="test acc", alpha=0.35)
    ax[0].plot(test_acc_s.index, test_acc_s, label="test acc (smooth)")
    if show_train and train_acc is not None and len(train_acc):
        ax[0].plot(train_acc.index, train_acc, label="train acc", alpha=0.75)
    ax[0].axvline(tgrok, linestyle="--", label=f"t_grok≈{tgrok:.0f}")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("accuracy")
    ax[0].set_title(title or f"{run.run_id}: accuracy")

    if len(loss):
        ax[1].plot(loss.index, loss, label="train loss")
        ax[1].set_xlabel("epoch")
        ax[1].set_ylabel("loss")
        ax[1].set_title(f"{run.run_id}: loss")

    for a in ax:
        a.legend()
        a.xaxis.set_major_locator(MaxNLocator(6))
    plt.show()


rep = (runs_df.sort_values("run_id")
              .groupby("regime")["run_id"]
              .first()
              .dropna()
              .to_dict())
rep
""")

code(r"""
for regime, rid in rep.items():
    print(f"=== {regime}: {rid} ===")
    plot_accuracy_loss(runs[rid], title=f"Regime: {regime}")
""")

md(r"""
## 5) Metric trajectories (per layer) with grokking annotation

This reproduces paper-style plots like:
- MST alpha across all layers (highlighting structural change near grokking),
- PCA participation ratio / effective rank / correlation dimension trends.

The notebook auto-detects which intrinsic metrics exist in `dims.csv`.
""")

code(r"""
def available_dim_metrics(runs: Dict[str, Run]) -> List[str]:
    names = set()
    for r in runs.values():
        if "metric_name" in r.dims.columns:
            names |= set(r.dims["metric_name"].dropna().unique().tolist())
    return sorted(names)

def available_layers(runs: Dict[str, Run]) -> List[str]:
    layers = set()
    for r in runs.values():
        if "layer" in r.dims.columns:
            layers |= set(r.dims["layer"].dropna().unique().tolist())
    return sorted(layers)

DIM_METRICS = available_dim_metrics(runs)
LAYERS = available_layers(runs)

DIM_METRICS, LAYERS[:6], len(LAYERS)
""")

code(r"""
def plot_metric_by_layer(run: Run,
                         dim_metric: str,
                         grok_threshold: float = 0.50,
                         smooth: bool = True,
                         smooth_window: int = 31):
    test_acc = get_series(run.metrics, metric_name="accuracy", input_type="test")
    tgrok, _ = grokking_time_from_accuracy(test_acc, threshold=grok_threshold)

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)

    if "layer" in run.dims.columns:
        layers = sorted(run.dims["layer"].dropna().unique().tolist())
        for layer in layers:
            s = get_series(run.dims, metric_name=dim_metric, layer=layer)
            if len(s) == 0:
                continue
            if smooth:
                s2 = smooth_series(s, window=smooth_window)
                ax.plot(s2.index, s2, label=f"{layer}")
                ax.plot(s.index, s, alpha=0.12)
            else:
                ax.plot(s.index, s, label=f"{layer}")
    else:
        s = get_series(run.dims, metric_name=dim_metric, agg_layers="mean")
        ax.plot(s.index, s, label=dim_metric)

    ax.axvline(tgrok, linestyle="--", label=f"t_grok≈{tgrok:.0f}")
    ax.set_title(f"{run.run_id} — {dim_metric} (per layer)")
    ax.set_xlabel("epoch")
    ax.set_ylabel(dim_metric)
    ax.legend(ncols=3)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    plt.show()

grok_runs = runs_df[runs_df["regime"] == "grokking"]["run_id"].tolist()
example_id = grok_runs[0] if len(grok_runs) else list(runs.keys())[0]
example_id
""")

code(r"""
PREFERRED_METRICS = ["mst_alpha", "pca_participation_ratio", "corr_dim", "mst_dim", "participation_ratio", "weight_effective_rank"]
for m in PREFERRED_METRICS:
    if m in DIM_METRICS:
        plot_metric_by_layer(runs[example_id], m)
""")

md(r"""
## 6) Lead–lag association analysis (time-resolved)

We follow the report’s definitions:

- compute smoothed derivatives **ṁ(t)** and **Ȧ(t)** via rolling OLS slope,
- compute lead–lag association for leads Δ ≥ 0:

\[
r(\Delta) = \mathrm{assoc}\left(ṁ(t), Ȧ(t+\Delta)\right)
\]

A metric is considered “leading” if the max |r(Δ)| occurs at Δ⋆ > 0 (with sufficient sample size).
""")

code(r"""
# ==================================
# 6) Lead–lag association computations
# ==================================

def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    tau, _ = stats.kendalltau(x, y, variant="b", nan_policy="omit")
    return float(tau)

def corr_assoc(x: np.ndarray, y: np.ndarray, method: str) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    xx, yy = x[mask], y[mask]
    if method == "pearson":
        return float(np.corrcoef(xx, yy)[0, 1])
    elif method == "spearman":
        r, _ = stats.spearmanr(xx, yy)
        return float(r)
    elif method == "kendall":
        return kendall_tau_b(xx, yy)
    else:
        raise ValueError("unknown method")


def lead_lag_curve(mdot: pd.Series,
                   adot: pd.Series,
                   lags_steps: np.ndarray,
                   method: str = "pearson",
                   min_pairs: int = 30) -> pd.DataFrame:
    df = pd.concat([mdot.rename("m"), adot.rename("a")], axis=1).dropna()
    if len(df) == 0:
        return pd.DataFrame({"lag_steps": lags_steps, "r": np.nan, "n": 0})

    m = df["m"].to_numpy()
    a = df["a"].to_numpy()

    out = []
    for L in lags_steps:
        L = int(L)
        if L == 0:
            x, y = m, a
        else:
            x, y = m[:-L], a[L:]
        n = min(len(x), len(y))
        if n < min_pairs:
            out.append((L, np.nan, n))
            continue
        r = corr_assoc(x[:n], y[:n], method=method)
        out.append((L, r, n))

    return pd.DataFrame(out, columns=["lag_steps", "r", "n"])


def compute_derivatives_for_run(run: Run,
                               dim_metric: str,
                               layer: Optional[str],
                               deriv_window: int = 21,
                               smooth_window: int = 31,
                               grok_threshold: float = 0.50) -> dict:
    A = get_series(run.metrics, metric_name="accuracy", input_type="test")
    tgrok, A_s = grokking_time_from_accuracy(A, threshold=grok_threshold)

    m = get_series(run.dims, metric_name=dim_metric, layer=layer) if layer else get_series(run.dims, metric_name=dim_metric, agg_layers="mean")
    if len(m) == 0 or len(A_s) == 0:
        return {"ok": False}

    df = pd.concat([m.rename("m"), A_s.rename("A")], axis=1, join="inner").dropna()
    if len(df) < max(deriv_window, 10):
        return {"ok": False}

    m_al = df["m"]
    A_al = df["A"]

    m_s = smooth_series(m_al, window=smooth_window)
    mdot = rolling_ols_slope(m_s, window=deriv_window)
    adot = rolling_ols_slope(A_al, window=deriv_window)

    return {"ok": True, "tgrok": tgrok, "m": m_al, "m_s": m_s, "A": A_al, "A_s": A_al, "mdot": mdot, "adot": adot, "epochs": df.index.to_numpy()}
""")

code(r"""
def infer_step_size(epochs: np.ndarray) -> float:
    if len(epochs) < 2:
        return np.nan
    d = np.diff(np.sort(epochs))
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if len(d) else np.nan

# Global lag config (editable)
MAX_LAG_EPOCHS = 20000
MIN_PAIRS = 40
DERIV_WINDOW = 21
SMOOTH_WINDOW = 31

tmp_metric = DIM_METRICS[0] if len(DIM_METRICS) else "pca_participation_ratio"
tmp_layer = (LAYERS[0] if len(LAYERS) else None)
tmp = compute_derivatives_for_run(runs[example_id], dim_metric=tmp_metric, layer=tmp_layer,
                                  deriv_window=DERIV_WINDOW, smooth_window=SMOOTH_WINDOW)
step = infer_step_size(tmp["epochs"]) if tmp.get("ok") else 100.0

max_lag_steps = int(MAX_LAG_EPOCHS / step) if np.isfinite(step) and step > 0 else 100
LAGS_STEPS = np.arange(0, max_lag_steps + 1, 1, dtype=int)

print(f"Using step≈{step:.1f} epochs per logged point; max lag={MAX_LAG_EPOCHS} epochs => {max_lag_steps} steps")
""")

md(r"""
## 7) Aggregate lead–lag curves across runs

For each intrinsic metric + layer + correlation type, we compute:
- per-run r(Δ) curves,
- aggregated mean curve across runs (with **bootstrap CI across runs**),
- the argmax Δ⋆ of |mean r(Δ)| (excluding lags with insufficient samples),
- a **max-statistic permutation test** per metric/layer to control for scanning across lags.

> Tip: If this is slow on your machine, reduce `N_BOOT` and `N_PERM`.
""")

code(r"""
CORR_METHODS = ["pearson", "spearman", "kendall"]

N_BOOT = 200
N_PERM = 200
BLOCK_SIZE = 12  # in "steps" (should be > smoothing/deriv window scale)

def bootstrap_ci(values: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    lo = np.nanpercentile(values, 100*alpha/2)
    hi = np.nanpercentile(values, 100*(1-alpha/2))
    return float(lo), float(hi)

def fisher_ci_pearson(r: float, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if not np.isfinite(r) or n < 4:
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1 / np.sqrt(n - 3)
    z_lo = z + stats.norm.ppf(alpha/2) * se
    z_hi = z + stats.norm.ppf(1 - alpha/2) * se
    return float(np.tanh(z_lo)), float(np.tanh(z_hi))

def block_shuffle(x: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    if n <= block:
        return rng.permutation(x)
    idx = np.arange(n)
    blocks = [idx[i:i+block] for i in range(0, n, block)]
    rng.shuffle(blocks)
    shuf_idx = np.concatenate(blocks)[:n]
    return x[shuf_idx]

def max_stat_perm_test(mdot: pd.Series,
                       adot: pd.Series,
                       lags_steps: np.ndarray,
                       method: str,
                       block_size: int,
                       n_perm: int,
                       min_pairs: int,
                       rng: np.random.Generator) -> dict:
    df = pd.concat([mdot.rename("m"), adot.rename("a")], axis=1).dropna()
    if len(df) < min_pairs:
        return {"p": np.nan, "obs": np.nan}

    m = df["m"].to_numpy()
    a = df["a"].to_numpy()

    curve_obs = lead_lag_curve(pd.Series(m), pd.Series(a), lags_steps, method=method, min_pairs=min_pairs)
    obs = np.nanmax(np.abs(curve_obs["r"].to_numpy()))

    null = []
    for _ in range(n_perm):
        m_shuf = block_shuffle(m, block=block_size, rng=rng)
        curve = lead_lag_curve(pd.Series(m_shuf), pd.Series(a), lags_steps, method=method, min_pairs=min_pairs)
        null.append(np.nanmax(np.abs(curve["r"].to_numpy())))

    null = np.array(null, dtype=float)
    p = (np.sum(null >= obs) + 1) / (len(null) + 1)
    return {"p": float(p), "obs": float(obs), "null": null}

def aggregate_lead_lag_for_metric(
    runs: Dict[str, Run],
    run_ids: List[str],
    dim_metric: str,
    layer: Optional[str],
    method: str,
    lags_steps: np.ndarray,
    deriv_window: int,
    smooth_window: int,
    min_pairs: int,
    n_boot: int,
    n_perm: int,
    block_size: int,
    rng: np.random.Generator,
) -> dict:
    curves = []
    ok_ids = []
    step_sizes = []
    for rid in run_ids:
        r = runs[rid]
        d = compute_derivatives_for_run(r, dim_metric=dim_metric, layer=layer,
                                        deriv_window=deriv_window, smooth_window=smooth_window)
        if not d.get("ok"):
            continue
        curve = lead_lag_curve(d["mdot"], d["adot"], lags_steps, method=method, min_pairs=min_pairs)
        curves.append(curve["r"].to_numpy())
        ok_ids.append(rid)
        step_sizes.append(infer_step_size(d["epochs"]))

    if len(curves) == 0:
        return {"ok": False}

    R = np.vstack(curves)  # (n_runs, n_lags)
    mean_r = np.nanmean(R, axis=0)

    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(R), size=len(R))
        boot.append(np.nanmean(R[idx], axis=0))
    boot = np.vstack(boot)
    ci_lo = np.nanpercentile(boot, 2.5, axis=0)
    ci_hi = np.nanpercentile(boot, 97.5, axis=0)

    best = int(np.nanargmax(np.abs(mean_r)))
    best_lag_steps = int(lags_steps[best])
    best_r = float(mean_r[best])

    # representative-run max-statistic permutation test
    rep_run = runs[ok_ids[0]]
    drep = compute_derivatives_for_run(rep_run, dim_metric=dim_metric, layer=layer,
                                       deriv_window=deriv_window, smooth_window=smooth_window)
    perm = max_stat_perm_test(drep["mdot"], drep["adot"], lags_steps, method=method,
                              block_size=block_size, n_perm=n_perm, min_pairs=min_pairs, rng=rng)

    return {
        "ok": True,
        "ok_ids": ok_ids,
        "mean_r": mean_r,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "best_lag_steps": best_lag_steps,
        "best_r": best_r,
        "step_median": float(np.nanmedian(step_sizes)),
        "perm_p_rep_run": perm.get("p"),
        "perm_obs_rep_run": perm.get("obs"),
        "perm_null_rep_run": perm.get("null"),
    }
""")

code(r"""
RUNS_FOR_ANALYSIS = runs_df[runs_df["regime"] == "grokking"]["run_id"].tolist()
if len(RUNS_FOR_ANALYSIS) == 0:
    RUNS_FOR_ANALYSIS = runs_df["run_id"].tolist()
print(f"Using {len(RUNS_FOR_ANALYSIS)} runs for lead–lag analysis.")

METRICS_TO_ANALYSE = [m for m in PREFERRED_METRICS if m in DIM_METRICS]
if len(METRICS_TO_ANALYSE) == 0:
    METRICS_TO_ANALYSE = DIM_METRICS[:3]  # fallback

LAYERS_TO_ANALYSE = LAYERS if len(LAYERS) else [None]
METRICS_TO_ANALYSE, LAYERS_TO_ANALYSE
""")

code(r"""
results = []
agg_curves = {}

for metric in METRICS_TO_ANALYSE:
    for layer in LAYERS_TO_ANALYSE:
        for method in CORR_METHODS:
            key = (metric, layer, method)
            out = aggregate_lead_lag_for_metric(
                runs=runs,
                run_ids=RUNS_FOR_ANALYSIS,
                dim_metric=metric,
                layer=layer,
                method=method,
                lags_steps=LAGS_STEPS,
                deriv_window=DERIV_WINDOW,
                smooth_window=SMOOTH_WINDOW,
                min_pairs=MIN_PAIRS,
                n_boot=N_BOOT,
                n_perm=N_PERM,
                block_size=BLOCK_SIZE,
                rng=RNG,
            )
            if not out.get("ok"):
                continue

            agg_curves[key] = out
            results.append({
                "metric": metric,
                "layer": layer if layer is not None else "agg",
                "method": method,
                "n_runs": len(out["ok_ids"]),
                "step_median_epochs": out["step_median"],
                "best_lag_steps": out["best_lag_steps"],
                "best_lag_epochs": out["best_lag_steps"] * out["step_median"],
                "best_r": out["best_r"],
                "perm_p_rep_run": out["perm_p_rep_run"],
            })

summary_df = pd.DataFrame(results).sort_values(["metric", "layer", "method"])
summary_df.head(12)
""")

md(r"""
### Summary table: best lead (Δ⋆) and association strength
""")

code(r"""
display_df = summary_df.copy()
display_df["best_lag_epochs"] = display_df["best_lag_epochs"].round(0).astype(int)
display_df["best_r"] = display_df["best_r"].round(3)
display_df["perm_p_rep_run"] = display_df["perm_p_rep_run"].round(4)
display_df.sort_values(["method", "metric", "layer"]).reset_index(drop=True)
""")

code(r"""
def plot_lead_lag_curves(metric: str,
                         layer: Optional[str],
                         methods: List[str] = CORR_METHODS):
    fig, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)
    for method in methods:
        key = (metric, layer, method)
        if key not in agg_curves:
            continue
        out = agg_curves[key]
        lags_epochs = LAGS_STEPS * out["step_median"]
        ax.plot(lags_epochs, out["mean_r"], label=f"{method} (mean)")
        ax.fill_between(lags_epochs, out["ci_lo"], out["ci_hi"], alpha=0.15)

        best_epoch = out["best_lag_steps"] * out["step_median"]
        ax.axvline(best_epoch, linestyle="--", alpha=0.35)

    ax.axhline(0, linewidth=1)
    layer_name = layer if layer is not None else "agg"
    ax.set_title(f"Lead–lag association: {metric} | layer={layer_name} | across runs")
    ax.set_xlabel("lead Δ (epochs)")
    ax.set_ylabel("association r(Δ)")
    ax.legend(ncols=3)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    plt.show()

for metric in METRICS_TO_ANALYSE[:3]:
    plot_lead_lag_curves(metric, layer=LAYERS_TO_ANALYSE[-1] if len(LAYERS_TO_ANALYSE) else None)
""")

md(r"""
## 8) Within-run uncertainty bands (optional, run-level)

Run-level curves with uncertainty:
- **Pearson**: Fisher z confidence intervals (approx)
- **Spearman / Kendall**: bootstrap resampling over paired time points

Because time-series points are autocorrelated, bootstrap over individual points can be optimistic;
for *formal* significance we rely on the **block permutation max-statistic** (above).
""")

code(r"""
def bootstrap_curve_timepoints(m: np.ndarray, a: np.ndarray, lags_steps: np.ndarray,
                               method: str, n_boot: int, min_pairs: int, rng: np.random.Generator):
    curves = []
    n = len(m)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mb = m[idx]
        ab = a[idx]
        out = []
        for L in lags_steps:
            L = int(L)
            if L == 0:
                x, y = mb, ab
            else:
                x, y = mb[:-L], ab[L:]
            nn = min(len(x), len(y))
            if nn < min_pairs:
                out.append(np.nan)
                continue
            out.append(corr_assoc(x[:nn], y[:nn], method=method))
        curves.append(out)
    return np.array(curves, dtype=float)


def plot_single_run_details(run: Run,
                            dim_metric: str,
                            layer: Optional[str],
                            method: str = "spearman",
                            lags_steps: np.ndarray = None,
                            deriv_window: int = 21,
                            smooth_window: int = 31,
                            min_pairs: int = 40,
                            n_boot: int = 300):
    lags_steps = lags_steps if lags_steps is not None else LAGS_STEPS

    d = compute_derivatives_for_run(run, dim_metric=dim_metric, layer=layer,
                                   deriv_window=deriv_window, smooth_window=smooth_window)
    assert d["ok"], "Run does not have enough data for this metric/layer"

    df = pd.concat([d["mdot"].rename("m"), d["adot"].rename("a")], axis=1).dropna()
    m = df["m"].to_numpy()
    a = df["a"].to_numpy()
    epochs = df.index.to_numpy()

    curve = lead_lag_curve(pd.Series(m), pd.Series(a), lags_steps, method=method, min_pairs=min_pairs)
    step = infer_step_size(epochs)
    lags_epochs = curve["lag_steps"].to_numpy() * step

    if method == "pearson":
        ci = np.array([fisher_ci_pearson(r, n, alpha=0.05) for r, n in zip(curve["r"], curve["n"])])
        ci_lo, ci_hi = ci[:, 0], ci[:, 1]
    else:
        boots = bootstrap_curve_timepoints(m, a, lags_steps, method=method, n_boot=n_boot, min_pairs=min_pairs, rng=RNG)
        ci_lo = np.nanpercentile(boots, 2.5, axis=0)
        ci_hi = np.nanpercentile(boots, 97.5, axis=0)

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)

    ax[0].plot(epochs, df["a"], label="Ȧ(t) (test acc slope)")
    ax[0].plot(epochs, df["m"], label="ṁ(t) (metric slope)")
    ax[0].axhline(0, linewidth=1)
    ax[0].set_title(f"{run.run_id}: derivatives | metric={dim_metric} layer={layer}")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("rolling OLS slope")
    ax[0].legend(ncols=2)

    ax[1].plot(lags_epochs, curve["r"], label=f"{method} r(Δ)")
    ax[1].fill_between(lags_epochs, ci_lo, ci_hi, alpha=0.2, label="95% CI")
    ax[1].axhline(0, linewidth=1)
    ax[1].set_title("Lead–lag association curve (single run)")
    ax[1].set_xlabel("lead Δ (epochs)")
    ax[1].set_ylabel("association")
    ax[1].legend()
    ax[1].xaxis.set_major_locator(MaxNLocator(7))

    plt.show()

plot_single_run_details(runs[example_id],
                        dim_metric=METRICS_TO_ANALYSE[0],
                        layer=LAYERS_TO_ANALYSE[-1] if len(LAYERS_TO_ANALYSE) else None,
                        method="spearman")
""")

md(r"""
## 9) Signal-time extraction and lead time Δt distributions

We extract intrinsic “event times” **T_signal** and compare them to **T_grok**:

\[
\Delta t = T_\mathrm{grok} - T_\mathrm{signal}
\]

Intrinsic-only event definitions implemented:
- `peak_metric_pre_grok`: time of maximum m(t) before T_grok
- `max_abs_slope_pre_grok`: time of maximum |ṁ(t)| before T_grok
- `reversal_sustained`: first point after which slope becomes negative for L consecutive steps (compression onset)

We summarize Δt across runs with:
- median, IQR, fraction Δt > 0
- bootstrap CI for median
- sign test and Wilcoxon signed-rank test
""")

code(r""" # not working
def detect_signal_time(m: pd.Series, mdot: pd.Series, tgrok: float,
                       method: str = "max_abs_slope_pre_grok",
                       sustain_L: int = 8) -> float:
    if np.isfinite(tgrok):
        m_pre = m[m.index <= tgrok]
        md_pre = mdot[mdot.index <= tgrok]
    else:
        m_pre, md_pre = m, mdot

    if len(m_pre) < 5 or len(md_pre) < 5:
        return np.nan

    if method == "peak_metric_pre_grok":
        return float(m_pre.index[np.nanargmax(m_pre.to_numpy())])

    if method == "max_abs_slope_pre_grok":
        arr = np.abs(md_pre.to_numpy())
        j = int(np.nanargmax(arr))
        return float(md_pre.index[j])

    if method == "reversal_sustained":
        s = md_pre.dropna()
        vals = s.to_numpy()
        idx = s.index.to_numpy()
        for i in range(0, len(vals) - sustain_L):
            if np.all(vals[i:i+sustain_L] < 0):
                return float(idx[i])
        return np.nan

    raise ValueError("Unknown signal-time method")


def summarise_lead_times(delta_t: np.ndarray, n_boot: int = 2000) -> dict:
    delta_t = delta_t[np.isfinite(delta_t)]
    if len(delta_t) == 0:
        return {}

    med = float(np.median(delta_t))
    q1 = float(np.percentile(delta_t, 25))
    q3 = float(np.percentile(delta_t, 75))
    frac_pos = float(np.mean(delta_t > 0))

    boots = []
    for _ in range(n_boot):
        samp = RNG.choice(delta_t, size=len(delta_t), replace=True)
        boots.append(np.median(samp))
    ci_med = bootstrap_ci(np.array(boots), alpha=0.05)

    npos = int(np.sum(delta_t > 0))
    n = int(len(delta_t))
    p_sign = float(stats.binomtest(npos, n, 0.5, alternative="greater").pvalue)

    try:
        p_wil = float(stats.wilcoxon(delta_t, alternative="greater").pvalue)
    except Exception:
        p_wil = np.nan

    return {
        "n": n,
        "median": med,
        "IQR": (q1, q3),
        "frac_pos": frac_pos,
        "median_CI95": ci_med,
        "p_sign_greater0": p_sign,
        "p_wilcoxon_greater0": p_wil,
    }


def extract_run_features(run: Run,
                         dim_metric: str,
                         layer: Optional[str],
                         signal_method: str,
                         deriv_window: int = 21,
                         smooth_window: int = 31,
                         grok_threshold: float = 0.50,
                         sustain_L: int = 8,
                         post_window_steps: int = 10) -> dict:
    
    A = get_series(run.metrics, metric_name="accuracy", input_type="test")
    tgrok, A_s = grokking_time_from_accuracy(A, threshold=grok_threshold)

    d = compute_derivatives_for_run(run, dim_metric=dim_metric, layer=layer,
                                   deriv_window=deriv_window, smooth_window=smooth_window,
                                   grok_threshold=grok_threshold)
    if not d.get("ok"):
        return {"ok": False}

    m_s = d["m_s"].dropna()
    mdot = d["mdot"].dropna()
    if len(m_s) < 10 or len(mdot) < 10:
        return {"ok": False}

    Tsignal = detect_signal_time(m_s, mdot, tgrok, method=signal_method, sustain_L=sustain_L)
    delta_t = float(tgrok - Tsignal) if np.isfinite(Tsignal) else np.nan

    # peak before tgrok
    m_pre = m_s[m_s.index <= tgrok]
    peak_pre = float(m_pre.max()) if len(m_pre) else np.nan

    # max abs slope before tgrok
    md_pre = mdot[mdot.index <= tgrok]
    max_abs_slope_pre = float(np.nanmax(np.abs(md_pre.to_numpy()))) if len(md_pre) else np.nan

    # mean post value (short window after tgrok, in logged steps)
    idx = m_s.index.to_numpy()
    # find nearest index to tgrok
    j = np.searchsorted(idx, tgrok, side="left")
    post = m_s.iloc[j:j+post_window_steps] if j < len(m_s) else pd.Series(dtype=float)
    mean_post = float(post.mean()) if len(post) else np.nan
    drop_pre_to_post = float(peak_pre - mean_post) if np.isfinite(peak_pre) and np.isfinite(mean_post) else np.nan

    return {
        "ok": True,
        "tgrok": float(tgrok),
        "Tsignal": float(Tsignal) if np.isfinite(Tsignal) else np.nan,
        "delta_t": delta_t,
        "peak_pre": peak_pre,
        "mean_post": mean_post,
        "drop_pre_to_post": drop_pre_to_post,
        "max_abs_slope_pre": max_abs_slope_pre,
        "final_acc": float(A_s.dropna().iloc[-1]) if len(A_s.dropna()) else np.nan,
    }
""")

code(r"""
# Compute lead-time distributions for a chosen metric/layer and multiple signal methods

SIGNAL_METHODS = ["peak_metric_pre_grok", "max_abs_slope_pre_grok", "reversal_sustained"]

metric_for_leadtime = METRICS_TO_ANALYSE[0] if len(METRICS_TO_ANALYSE) else (DIM_METRICS[0] if len(DIM_METRICS) else None)
layer_for_leadtime = LAYERS_TO_ANALYSE[-1] if len(LAYERS_TO_ANALYSE) else None

rows = []
for rid in RUNS_FOR_ANALYSIS:
    run = runs[rid]
    for sm in SIGNAL_METHODS:
        feat = extract_run_features(run, dim_metric=metric_for_leadtime, layer=layer_for_leadtime,
                                    signal_method=sm, deriv_window=DERIV_WINDOW, smooth_window=SMOOTH_WINDOW)
        if not feat.get("ok"):
            continue
        rows.append({"run_id": rid, "signal_method": sm, "metric": metric_for_leadtime, "layer": layer_for_leadtime, **feat})

lead_df = pd.DataFrame(rows)
lead_df.head()
""")

code(r"""
# Summary table for Δt by signal method
summaries = []
for sm in SIGNAL_METHODS:
    dt = lead_df.loc[lead_df["signal_method"] == sm, "delta_t"].to_numpy(dtype=float)
    s = summarise_lead_times(dt)
    if s:
        summaries.append({"signal_method": sm, **s})
summary_lead = pd.DataFrame(summaries)
summary_lead
""")

code(r"""
# Plot Δt histograms (paper-friendly)
fig, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)

for sm in SIGNAL_METHODS:
    dt = lead_df.loc[lead_df["signal_method"] == sm, "delta_t"].to_numpy(dtype=float)
    dt = dt[np.isfinite(dt)]
    if len(dt) == 0:
        continue
    ax.hist(dt, bins=18, alpha=0.35, label=f"{sm} (n={len(dt)})")

ax.axvline(0, linestyle="--", linewidth=1)
ax.set_title(f"Lead-time distributions Δt = T_grok - T_signal\nmetric={metric_for_leadtime}, layer={layer_for_leadtime}")
ax.set_xlabel("Δt (epochs)")
ax.set_ylabel("count")
ax.legend(ncols=2)
plt.show()
""")

md(r"""
## 10) Granulated Kendall Ψ (within-sweep robustness)

A single global correlation can be inflated by confounds from hyperparameters.
We therefore evaluate whether a relationship holds **within controlled slices**, varying **one**
hyperparameter at a time.

Implementation:
- Choose a run-level intrinsic summary µ(run), e.g. `delta_t`, `drop_pre_to_post`, `max_abs_slope_pre`.
- Choose an outcome y(run), e.g. `tgrok` or `final_acc`.
- For each hyperparameter axis θᵢ:
  - fix all other hyperparameters and vary only θᵢ (a slice),
  - compute Kendall τ within that slice (requires ≥3 runs),
  - average across slices → ψᵢ.
- Average across axes → Ψ.

The output is a small table you can use directly in the report.
""")

code(r""" # not working
def granulated_kendall(
    df: pd.DataFrame,
    mu_col: str,
    y_col: str,
    hyper_cols: List[str],
    min_points_slice: int = 3
) -> dict:

    out = {}
    psis = []
    details = []

    for axis in hyper_cols:
        other = [c for c in hyper_cols if c != axis]
        # group by all other hyperparams (defining slices)
        if len(other) == 0:
            groups = [(("all",), df)]
        else:
            groups = list(df.groupby(other, dropna=False))

        taus = []
        used = 0
        for _, g in groups:
            g2 = g[[mu_col, y_col, axis]].dropna()
            # ensure at least min points and at least 2 distinct axis values
            if len(g2) < min_points_slice:
                continue
            if g2[axis].nunique() < 2:
                continue
            tau, _ = stats.kendalltau(g2[mu_col], g2[y_col], variant="b", nan_policy="omit")
            if np.isfinite(tau):
                taus.append(float(tau))
                used += 1

        psi = float(np.mean(taus)) if len(taus) else np.nan
        out[axis] = psi
        if np.isfinite(psi):
            psis.append(psi)
        details.append({"axis": axis, "n_slices_total": len(groups), "n_slices_used": used, "psi_axis": psi})

    Psi = float(np.mean(psis)) if len(psis) else np.nan
    return {"psi": out, "Psi": Psi, "details": pd.DataFrame(details)}


# Build a run-level dataset for Ψ from lead_df (pick one signal_method)
chosen_signal = "max_abs_slope_pre_grok"
gdf = lead_df[lead_df["signal_method"] == chosen_signal].merge(runs_df, on="run_id", how="left")

# Choose a mu summary + outcome y (editable)
MU_COLS = ["delta_t", "drop_pre_to_post", "max_abs_slope_pre", "peak_pre"]
Y_COLS = ["tgrok", "final_acc"]

hyper_cols = [c for c in ["train_fraction", "lr", "weight_decay"] if c in gdf.columns]

rows = []
for mu in MU_COLS:
    for y in Y_COLS:
        if mu not in gdf.columns or y not in gdf.columns:
            continue
        res = granulated_kendall(gdf, mu_col=mu, y_col=y, hyper_cols=hyper_cols, min_points_slice=3)
        rows.append({"signal_method": chosen_signal, "mu": mu, "y": y, "Psi": res["Psi"]})

psi_table = pd.DataFrame(rows).sort_values("Psi", ascending=False)
psi_table
""")

code(r"""
# Show axis-wise breakdown for the best row
if len(psi_table):
    best = psi_table.iloc[0]
    res = granulated_kendall(gdf, mu_col=best["mu"], y_col=best["y"], hyper_cols=hyper_cols, min_points_slice=3)
    res["details"]
""")

md(r"""
## 11) Reporting tables: global correlations and within-sweep robustness

For convenience, we compute global Pearson/Spearman/Kendall between (µ, y) as well,
and display alongside granulated Kendall Ψ.
""")

code(r"""
def global_corrs(df: pd.DataFrame, x: str, y: str) -> dict:
    d = df[[x, y]].dropna()
    if len(d) < 4:
        return {"pearson": np.nan, "spearman": np.nan, "kendall": np.nan, "n": len(d)}
    pear = np.corrcoef(d[x], d[y])[0,1]
    spear, _ = stats.spearmanr(d[x], d[y])
    kend, _ = stats.kendalltau(d[x], d[y], variant="b")
    return {"pearson": float(pear), "spearman": float(spear), "kendall": float(kend), "n": len(d)}

rows = []
for mu in MU_COLS:
    for y in Y_COLS:
        if mu not in gdf.columns or y not in gdf.columns:
            continue
        gc = global_corrs(gdf, mu, y)
        res = granulated_kendall(gdf, mu_col=mu, y_col=y, hyper_cols=hyper_cols, min_points_slice=3)
        rows.append({
            "signal_method": chosen_signal,
            "mu": mu, "y": y,
            "n": gc["n"],
            "pearson": gc["pearson"],
            "spearman": gc["spearman"],
            "kendall": gc["kendall"],
            "Psi": res["Psi"],
        })

corr_table = pd.DataFrame(rows).sort_values(["Psi","kendall"], ascending=False)
corr_table.round(3)
""")

md(r"""
## 12) (Optional) Kolmogorov complexity / compression length

If you have per-epoch (or per-checkpoint) complexity values logged, you can integrate them here
exactly like other `dims.csv` metrics (as `metric_name="kolmogorov_bits"` or similar).

### Expected schema
- `dims.csv`: `epoch, metric_name="kolmogorov_bits", layer="global", value`

Then add it to `PREFERRED_METRICS`, and all plots/lead–lag analysis will run.

Below is a template that checks for a complexity metric and plots it.
""")

code(r"""
complexity_names = [m for m in DIM_METRICS if "complex" in m.lower() or "kolmog" in m.lower() or "bits" in m.lower()]
complexity_names
""")

code(r"""
if len(complexity_names):
    for cname in complexity_names:
        plot_metric_by_layer(runs[example_id], cname)
else:
    print("No complexity metric detected in dims.csv. (This is fine; add it as described above to enable complexity plots.)")
""")

md(r"""
## 13) Exporting figures and tables

This section writes:
- figures to `./figures/`
- summary tables to `./tables/`

These paths are safe defaults for a paper project.
""")

code(r"""
FIG_DIR = Path("figures")
TAB_DIR = Path("tables")
FIG_DIR.mkdir(exist_ok=True, parents=True)
TAB_DIR.mkdir(exist_ok=True, parents=True)

# Save key tables
display_df.to_csv(TAB_DIR / "lead_lag_summary.csv", index=False)
summary_lead.to_csv(TAB_DIR / "lead_time_summary.csv", index=False)
psi_table.to_csv(TAB_DIR / "granulated_kendall_summary.csv", index=False)
corr_table.to_csv(TAB_DIR / "global_and_granulated_correlations.csv", index=False)

print("Saved tables to:", TAB_DIR.resolve())

# Example: save a couple of lead–lag plots
for metric in METRICS_TO_ANALYSE[:2]:
    layer = LAYERS_TO_ANALYSE[-1] if len(LAYERS_TO_ANALYSE) else None
    fig, ax = plt.subplots(1, 1, figsize=(10, 4), constrained_layout=True)
    for method in CORR_METHODS:
        key = (metric, layer, method)
        if key not in agg_curves:
            continue
        out = agg_curves[key]
        lags_epochs = LAGS_STEPS * out["step_median"]
        ax.plot(lags_epochs, out["mean_r"], label=f"{method}")
        ax.fill_between(lags_epochs, out["ci_lo"], out["ci_hi"], alpha=0.15)
    ax.axhline(0, linewidth=1)
    ax.set_title(f"Lead–lag association: {metric} | layer={layer}")
    ax.set_xlabel("lead Δ (epochs)")
    ax.set_ylabel("association r(Δ)")
    ax.legend(ncols=3)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    outpath = FIG_DIR / f"lead_lag_{metric}_layer-{str(layer).replace('.','_')}.png"
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

print("Saved example figures to:", FIG_DIR.resolve())
""")

md(r"""
## 14) Notes for integrating your real logs

1. Set `LOG_ROOT = Path("loggs")` to point at your run folders.
2. Ensure each run contains:
   - `args.json`
   - `metrics.csv` with `epoch, metric_name, input_type, value`
   - `dims.csv` with `epoch, metric_name, layer, value`
3. Ensure intrinsic metrics are stored in `dims.csv` with consistent names, e.g.
   - `mst_alpha`
   - `pca_participation_ratio`
   - `corr_dim`
   - `kolmogorov_bits` (optional)
4. Re-run cells. The notebook will automatically:
   - label regimes,
   - plot per-layer metric trajectories with t_grok,
   - produce lead–lag curves with CI and permutation tests,
   - compute lead-time Δt distributions,
   - compute granulated Kendall Ψ within sweeps,
   - export figures/tables.
""")

# finalize notebook
nb['cells'] = cells

out_path = Path("grokking_intrinsic_dimension_analysis.ipynb")
with out_path.open("w", encoding="utf-8") as f:
    import nbformat
    nbformat.write(nb, f)

str(out_path)
