"""Matplotlib charts and small formatting helpers used by app.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

BIN_MIN = 5

# Fixed colour per emotion, shared by every chart.
EMOTION_COLORS = {
    "neutral": "#9e9e9e",
    "anger": "#d62728",
    "happy": "#ffbf00",
    "hopeful": "#2ca02c",
    "sad": "#1f77b4",
    "sarcastic": "#9467bd",
    "contempt": "#8c564b",
    "excited": "#ff7f0e",
    "surprise": "#e377c2",
    "sympathetic": "#17becf",
    "disgust": "#6b8e23",
    "fear": "#393b79",
}
_FALLBACK = plt.get_cmap("tab20").colors


def color_for(label, labels):
    if label in EMOTION_COLORS:
        return EMOTION_COLORS[label]
    return _FALLBACK[list(labels).index(label) % len(_FALLBACK)]


def mmss(seconds):
    s = int(round(float(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def shorten(text, n=90):
    text = str(text).replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def _clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def bin_shares(df, labels, bin_min=BIN_MIN):
    """Share of each predicted emotion per bin. Index = bin start (minutes)."""
    minutes = df["start_s"].astype(float) / 60.0
    bins = (minutes // bin_min).astype(int) * bin_min
    counts = pd.crosstab(bins, df["pred_emotion"]).reindex(columns=labels, fill_value=0)
    counts = counts.reindex(range(0, int(bins.max()) + bin_min, bin_min), fill_value=0)
    totals = counts.sum(1).astype(float)
    share = counts.div(totals.where(totals > 0), axis=0).fillna(0.0)
    return share, counts


def trend_figure(df, labels, bin_min=BIN_MIN):
    """Stacked bars: share of each emotion in each bin. Returns (fig, share table)."""
    share, counts = bin_shares(df, labels, bin_min)
    present = [l for l in labels if counts[l].sum() > 0]
    x = np.asarray(share.index, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = np.zeros(len(share))
    for lab in present:
        ax.bar(x + bin_min / 2, share[lab].values, width=bin_min * 0.95, bottom=bottom,
               color=color_for(lab, labels), label=lab, edgecolor="white", linewidth=0.4)
        bottom += share[lab].values
    ax.set_xlabel(f"Minutes from start ({bin_min}-minute bins)")
    ax.set_ylabel("Share of clips")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, x.max() + bin_min)
    ax.set_xticks(np.append(x, x.max() + bin_min))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    ax.set_title(f"Emotion share per {bin_min}-minute bin")
    _clean_axes(ax)
    fig.tight_layout()
    return fig, share


def timeline_figure(df, labels):
    """One row per emotion; each clip is a segment from start to end, coloured by emotion."""
    start = df["start_s"].astype(float).values / 60.0
    end_s = pd.to_numeric(df["end_s"], errors="coerce") if "end_s" in df.columns else None
    if end_s is not None and end_s.notna().all():
        end = end_s.values / 60.0
    else:  # no end times: extend each clip to the next start (last clip: 24 s)
        end = np.append(start[1:], start[-1] + 24 / 60.0)
    width = np.maximum(end - start, 1 / 60.0)
    present = [l for l in labels if (df["pred_emotion"] == l).any()]
    row = {lab: i for i, lab in enumerate(present)}

    fig, ax = plt.subplots(figsize=(10, max(2.2, 0.35 * len(present) + 1.2)))
    for s, w, lab, c in zip(start, width, df["pred_emotion"], df["pred_confidence"]):
        ax.barh(row[lab], w, left=s, height=0.8, color=color_for(lab, labels),
                alpha=0.35 + 0.65 * float(c), edgecolor="none")
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present)
    ax.set_ylim(len(present) - 0.5, -0.5)
    ax.set_xlim(0, max(end.max(), 1 / 60.0) * 1.01)
    ax.set_xlabel("Minutes from start")
    ax.set_title("Per-clip emotion timeline (opacity = confidence)")
    ax.legend(handles=[Patch(color=color_for(l, labels), label=l) for l in present],
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    _clean_axes(ax)
    fig.tight_layout()
    return fig
