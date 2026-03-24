import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

TRAIN_EPOCH_CSV = "../artifacts/train_run_mlx_v2/train_epoch_metrics.csv"
TRAIN_STEP_CSV = "../artifacts/train_run_mlx_v2/train_step_metrics.csv"
VAL_EVAL_CSV = "../artifacts/train_run_mlx_v2/val_eval_metrics.csv"
VAL_STEP_CSV = "../artifacts/train_run_mlx_v2/val_step_metrics.csv"
TRAIN_OUTPUT = "./training.png"
VAL_OUTPUT = "./validation.png"

BLUE_PALETTE = {
    "deep": "#0A2A66",
    "primary": "#1558C0",
    "accent": "#2D7BFF",
    "light": "#66A4FF",
    "soft": "#A6CBFF",
    "grid": "#BBD8FF",
    "axis": "#F2F8FF",
}


def normalize_series(values, out_min=0.5, out_max=4.0, invert=False):
    finite_values = [v for v in values if math.isfinite(v)]
    if not finite_values:
        return []

    src_min = min(finite_values)
    src_max = max(finite_values)
    if math.isclose(src_min, src_max):
        mid = (out_min + out_max) / 2.0
        return [mid if math.isfinite(v) else float("nan") for v in values]

    normalized = []
    for v in values:
        if not math.isfinite(v):
            normalized.append(float("nan"))
            continue
        t = (v - src_min) / (src_max - src_min)
        if invert:
            t = 1.0 - t
        normalized.append(out_min + t * (out_max - out_min))
    return normalized


def safe_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return result if math.isfinite(result) else float("nan")


def safe_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return -1


def read_rows(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def series_from_rows(rows, x_col, y_col):
    xs=[]
    ys=[]
    for row in rows:
        x_val = safe_int(row.get(x_col, ""))
        y_val = safe_float(row.get(y_col, ""))
        if x_val < 0 or not math.isfinite(y_val):
            continue
        xs.append(x_val)
        ys.append(y_val)
    return xs, ys


def merge_validation_rows(val_step_rows, val_eval_rows):
    by_step={}
    for row in val_step_rows:
        step = safe_int(row.get("global_step", ""))
        if step >= 0:
            by_step[step] = row
    for row in val_eval_rows:
        step = safe_int(row.get("global_step", ""))
        if step >= 0:
            by_step[step] = row
    return [by_step[step] for step in sorted(by_step)]


def style_axes(ax):
    ax.set_facecolor((1, 1, 1, 0))
    ax.grid(True, alpha=0.32, color=BLUE_PALETTE["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BLUE_PALETTE["axis"])
    ax.spines["bottom"].set_color(BLUE_PALETTE["axis"])
    ax.tick_params(colors=BLUE_PALETTE["axis"])


def style_legend(ax):
    legend = ax.legend(loc="best", frameon=False)
    if legend:
        for text in legend.get_texts():
            text.set_color(BLUE_PALETTE["axis"])


def plot_training_metrics():
    train_step_rows = read_rows(TRAIN_STEP_CSV)
    train_epoch_rows = read_rows(TRAIN_EPOCH_CSV)

    step_x, step_loss = series_from_rows(train_step_rows, "global_step", "loss")
    _, step_avg_loss = series_from_rows(train_step_rows, "global_step", "avg_train_loss")
    epoch_x, epoch_loss = series_from_rows(train_epoch_rows, "global_step", "train_loss")

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_alpha(0.0)
    style_axes(ax)

    norm_step_avg_loss = normalize_series(step_avg_loss)
    norm_epoch_loss = normalize_series(epoch_loss)

    if step_x and step_avg_loss:
        ax.plot(
            step_x[: len(norm_step_avg_loss)],
            norm_step_avg_loss,
            color=BLUE_PALETTE["primary"],
            linewidth=2.2,
            label="avg train loss (normalized)",
        )
    if epoch_x and epoch_loss:
        ax.plot(
            epoch_x[: len(norm_epoch_loss)],
            norm_epoch_loss,
            color=BLUE_PALETTE["accent"],
            marker="o",
            linewidth=2.0,
            label="epoch train loss (normalized)",
        )

    ax.set_xlabel("Global Step", color=BLUE_PALETTE["axis"])
    ax.set_ylabel("Normalized Metric Value", color=BLUE_PALETTE["axis"])
    ax.set_ylim(0.5, 4.0)
    style_legend(ax)

    fig.tight_layout()
    fig.savefig(TRAIN_OUTPUT, dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_validation_metrics():
    val_eval_rows = read_rows(VAL_EVAL_CSV)
    val_step_rows = read_rows(VAL_STEP_CSV)
    merged_rows = merge_validation_rows(val_step_rows, val_eval_rows)

    step_x, mrr10 = series_from_rows(merged_rows, "global_step", "val_mrr_at_10")
    _, recall10 = series_from_rows(merged_rows, "global_step", "val_recall_at_10")
    _, recall5 = series_from_rows(merged_rows, "global_step", "val_recall_at_5")
    _, ndcg10 = series_from_rows(merged_rows, "global_step", "val_ndcg_at_10")
    _, recall1 = series_from_rows(merged_rows, "global_step", "val_recall_at_1")

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_alpha(0.0)
    style_axes(ax)

    norm_mrr10 = normalize_series(mrr10)
    norm_recall10 = normalize_series(recall10)
    norm_recall5 = normalize_series(recall5)
    norm_ndcg10 = normalize_series(ndcg10)
    norm_recall1 = normalize_series(recall1)

    if step_x and mrr10:
        ax.plot(step_x[: len(norm_mrr10)], norm_mrr10, color=BLUE_PALETTE["primary"], linewidth=2.2, label="MRR@10 (normalized)")
    if step_x and recall10:
        ax.plot(
            step_x[: len(norm_recall10)],
            norm_recall10,
            color=BLUE_PALETTE["accent"],
            linewidth=2.0,
            label="Recall@10 (normalized)",
        )
    if step_x and recall5:
        ax.plot(
            step_x[: len(norm_recall5)],
            norm_recall5,
            color=BLUE_PALETTE["deep"],
            linewidth=2.0,
            label="Recall@5 (normalized)",
        )
    if step_x and ndcg10:
        ax.plot(
            step_x[: len(norm_ndcg10)],
            norm_ndcg10,
            color=BLUE_PALETTE["light"],
            linewidth=1.9,
            label="NDCG@10 (normalized)",
        )
    if step_x and recall1:
        ax.plot(
            step_x[: len(norm_recall1)],
            norm_recall1,
            color=BLUE_PALETTE["soft"],
            linewidth=1.8,
            linestyle="--",
            label="Recall@1 (normalized)",
        )

    ax.set_xlabel("Global Step", color=BLUE_PALETTE["axis"])
    ax.set_ylabel("Normalized Metric Value", color=BLUE_PALETTE["axis"])
    ax.set_ylim(0.5, 4.0)
    style_legend(ax)

    fig.tight_layout()
    fig.savefig(VAL_OUTPUT, dpi=220, bbox_inches="tight", transparent=True)
    plt.close(fig)


def main():
    plot_training_metrics()
    plot_validation_metrics()
    print(f"Saved {TRAIN_OUTPUT}")
    print(f"Saved {VAL_OUTPUT}")


if __name__ == "__main__":
    main()
