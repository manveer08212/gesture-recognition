"""
analytics.py
────────────
Matplotlib analytics dashboard and deep-dive plots generated
from the Pandas session log produced by GestureLogger.

Can be imported (called from main.py on quit) or run standalone:
    python -m src.analytics output/gesture_log.csv
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ── colour palette ────────────────────────────────────────────────
BG      = "#0f0f1a"
TC      = "#e0e0f0"
ACCENT  = "#7c6af7"
PALETTE = [
    "#7c6af7", "#f76a6a", "#6af7b8", "#f7c46a", "#6ab8f7",
    "#f76af7", "#b8f76a", "#f7966a", "#6af7f7", "#c86af7",
]


# ── helpers ──────────────────────────────────────────────────────

def _style_ax(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=TC, labelsize=8)
    ax.spines[:].set_color("#333355")


# ── public API ───────────────────────────────────────────────────

def plot_dashboard(df: pd.DataFrame, save_path: str = "output/gesture_analytics.png") -> None:
    """
    5-panel session dashboard:
      1. Gesture frequency (horizontal bar)
      2. Confidence over time (line + fill)
      3. Gesture distribution (pie)
      4. Hold duration per gesture (box plot)
      5. Gesture timeline (scatter)
    """
    if df.empty:
        print("[!] No gesture data — skipping dashboard.")
        return

    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    fig.suptitle(
        "🖐  Gesture Recognition — Session Analytics",
        fontsize=18, color="white", fontweight="bold", y=0.98,
    )
    gs   = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    freq = df["gesture"].value_counts()

    # 1 ── Frequency bar ──────────────────────────────────────────
    ax1   = fig.add_subplot(gs[0, 0])
    bars  = ax1.barh(freq.index, freq.values,
                     color=PALETTE[:len(freq)], edgecolor="none", height=0.6)
    ax1.set_title("Gesture Frequency", color=TC, fontsize=11, pad=8)
    ax1.spines[:].set_visible(False)
    _style_ax(ax1)
    for bar, val in zip(bars, freq.values):
        ax1.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
                 str(val), va="center", color=TC, fontsize=8)

    # 2 ── Confidence over events ─────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(range(len(df)), df["confidence"],
             color=ACCENT, linewidth=1.5, marker="o", markersize=3)
    ax2.fill_between(range(len(df)), df["confidence"], alpha=0.2, color=ACCENT)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Confidence Over Events", color=TC, fontsize=11, pad=8)
    ax2.set_ylabel("Confidence", color=TC, fontsize=8)
    _style_ax(ax2)

    # 3 ── Pie ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.pie(
        freq.values, labels=freq.index,
        colors=PALETTE[:len(freq)],
        autopct="%1.0f%%",
        textprops={"color": TC, "fontsize": 7},
        pctdistance=0.8, startangle=90,
        wedgeprops={"edgecolor": BG, "linewidth": 1.5},
    )
    ax3.set_title("Gesture Distribution", color=TC, fontsize=11, pad=8)
    ax3.set_facecolor(BG)

    # 4 ── Hold duration boxplot ──────────────────────────────────
    ax4     = fig.add_subplot(gs[1, 0])
    grouped = df.groupby("gesture")["duration_s"].apply(list)
    bp      = ax4.boxplot(grouped.values, patch_artist=True,
                          medianprops={"color": "white", "linewidth": 2})
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax4.set_xticks(range(1, len(grouped) + 1))
    ax4.set_xticklabels(grouped.index, rotation=45, ha="right",
                        color=TC, fontsize=7)
    ax4.set_title("Hold Duration (s)", color=TC, fontsize=11, pad=8)
    ax4.set_ylabel("Seconds", color=TC, fontsize=8)
    _style_ax(ax4)

    # 5 ── Timeline ───────────────────────────────────────────────
    ax5      = fig.add_subplot(gs[1, 1:])
    g_labels = df["gesture"].unique().tolist()
    cmap     = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(g_labels)}
    for _, row in df.iterrows():
        y = g_labels.index(row["gesture"])
        ax5.scatter(row["timestamp"], y,
                    color=cmap[row["gesture"]], s=60, zorder=3)
    ax5.set_yticks(range(len(g_labels)))
    ax5.set_yticklabels(g_labels, color=TC, fontsize=8)
    ax5.set_title("Gesture Timeline", color=TC, fontsize=11, pad=8)
    plt.setp(ax5.xaxis.get_majorticklabels(), rotation=20, ha="right",
             color=TC, fontsize=7)
    _style_ax(ax5)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[✓] Dashboard saved → {save_path}")


def plot_confidence_trend(df: pd.DataFrame,
                          window: int = 5,
                          save_path: str = "output/confidence_trend.png") -> None:
    """Rolling-average confidence trend line."""
    if df.empty:
        return
    df = df.copy().reset_index(drop=True)
    df["roll"] = df["confidence"].rolling(window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 4), facecolor=BG)
    ax.plot(df.index, df["confidence"], alpha=0.3, color=ACCENT, label="Raw")
    ax.plot(df.index, df["roll"], color="#f76a6a", linewidth=2,
            label=f"Rolling avg (w={window})")
    ax.set_ylim(0, 1.05)
    ax.set_title("Confidence Trend", color="white", fontsize=12)
    ax.set_ylabel("Confidence", color=TC)
    ax.legend(labelcolor="white", facecolor=BG)
    _style_ax(ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[✓] Confidence trend saved → {save_path}")


def plot_transition_matrix(df: pd.DataFrame,
                           save_path: str = "output/transition_matrix.png") -> None:
    """Markov-style gesture-to-gesture transition heatmap."""
    if df.empty or len(df) < 2:
        return
    gestures = df["gesture"].tolist()
    labels   = sorted(set(gestures))
    n        = len(labels)
    idx      = {g: i for i, g in enumerate(labels)}
    mat      = np.zeros((n, n), dtype=int)
    for a, b in zip(gestures[:-1], gestures[1:]):
        mat[idx[a]][idx[b]] += 1

    fig, ax = plt.subplots(figsize=(8, 7), facecolor=BG)
    im = ax.imshow(mat, cmap="magma")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", color="white", fontsize=8)
    ax.set_yticklabels(labels, color="white", fontsize=8)
    ax.set_title("Gesture Transition Matrix", color="white", fontsize=13)
    ax.set_xlabel("Next gesture", color="white")
    ax.set_ylabel("Current gesture", color="white")
    cb = fig.colorbar(im, ax=ax)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, mat[i, j], ha="center", va="center",
                    color="white", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"[✓] Transition matrix saved → {save_path}")


def print_summary(df: pd.DataFrame) -> None:
    """Print tabular session summary to stdout."""
    if df.empty:
        print("[!] No data to summarise.")
        return
    print("\n── Session Summary ─────────────────────────────────────")
    print(
        df.groupby("gesture").agg(
            count         = ("gesture",    "count"),
            avg_conf      = ("confidence", "mean"),
            total_hold_s  = ("duration_s", "sum"),
        )
        .sort_values("count", ascending=False)
        .round(3)
        .to_string()
    )
    print("────────────────────────────────────────────────────────\n")


# ── standalone entry-point ────────────────────────────────────────
if __name__ == "__main__":
    import os
    path = sys.argv[1] if len(sys.argv) > 1 else "output/gesture_log.csv"
    if not os.path.exists(path):
        print(f"[!] File not found: {path}")
        sys.exit(1)
    df = pd.read_csv(path)
    print_summary(df)
    plot_confidence_trend(df)
    plot_transition_matrix(df)
    print("[✓] All analytics saved to output/")
