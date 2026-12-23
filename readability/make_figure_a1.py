#!/usr/bin/env python3
"""A1: readability ladder figure (five endpoints x frozen-encoder / score arms).

Run from anywhere:
    python3 readability/make_figure_a1.py
    python3 readability/make_figure_a1.py --out-dir /tmp/readability-out

Reads only readability/source_numbers.json (on-file aggregate numbers).
Writes:
  readability/results/figure_readability_ladder.png  (300 dpi)
  readability/results/figure_readability_ladder.pdf
  readability/results/figure_readability_ladder_plotdata.csv

Requires matplotlib (not in the project's repro extra): pip install matplotlib.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from common import (
    RESULTS_DIR,
    REVIEW_BADGE,
    SOURCE_PATH,
    fmt_plain,
    is_provisional,
    load_source_numbers,
    primary_endpoints,
)

# Color-blind-friendly enough for print; markers differ by shape as well.
ARM_STYLES = {
    "nih": {"color": "#1f5fa8", "marker": "o", "label": "NIH DenseNet121", "size": 58},
    "imagenet": {"color": "#c0392b", "marker": "s", "label": "ImageNet DenseNet121", "size": 52},
    "deit": {"color": "#2e8b57", "marker": "^", "label": "DeiT-Tiny", "size": 66},
    "vim": {"color": "#7b4fa0", "marker": "D", "label": "Vim-Tiny", "size": 46},
    "scores": {"color": "#d98c1f", "marker": "*", "label": "Two finding scores", "size": 130},
}
ARM_ORDER = ["nih", "imagenet", "deit", "vim"]

X_LIMITS = (-0.48, 0.48)
X_TICKS = (-0.4, -0.2, 0.0, 0.2, 0.4)
INK = "#1f2328"
MUTED = "#57606a"


def style_key(arm_id: str, endpoint_id: str) -> str:
    if arm_id == "two_scores":
        return "scores"
    if arm_id == "nih_global_added":
        return "nih"
    return arm_id


def row_offsets(endpoint: dict) -> dict[str, float]:
    """Vertical offsets inside an endpoint row; rows with fewer arms collapse."""
    if endpoint["id"] == "hf_readmission_30d":
        return {"nih_global_added": -0.11, "two_scores": 0.11}
    arms = [a["id"] for a in endpoint["arms"]]
    if len(arms) == 4:
        return {"nih": -0.24, "imagenet": -0.08, "deit": 0.08, "vim": 0.24}
    return {arm_id: 0.0 for arm_id in arms}


def tick_label(endpoint: dict) -> str:
    if endpoint["events"] is not None:
        sample = f"{endpoint['n_test']} admissions \u00b7 {endpoint['events']} events"
    else:
        sample = f"{endpoint['n_test']} {endpoint['unit']} \u00b7 {endpoint['positives']} positive"
    dagger = "\u2020" if is_provisional(endpoint) else ""
    return f"{endpoint['label']}{dagger}\n{sample}"


def x_formatter(value: float, _position: int) -> str:
    if abs(value) < 1e-12:
        return "0"
    return fmt_plain(value, 1)


def build_plot_rows(source: dict) -> list[dict]:
    rows = []
    for endpoint in primary_endpoints(source):
        offsets = row_offsets(endpoint)
        for arm in endpoint["arms"]:
            key = style_key(arm["id"], endpoint["id"])
            for metric in ("ap", "auroc"):
                rows.append(
                    {
                        "endpoint_id": endpoint["id"],
                        "endpoint_label": endpoint["label"],
                        "endpoint_order": endpoint["order"],
                        "arm_id": arm["id"],
                        "arm_label": arm["label"],
                        "style_key": key,
                        "metric": metric,
                        "delta": arm[f"{metric}_delta"],
                        "ci_low": arm[f"{metric}_ci"][0],
                        "ci_high": arm[f"{metric}_ci"][1],
                        "provisional": is_provisional(endpoint),
                        "review_status": REVIEW_BADGE if is_provisional(endpoint) else "",
                        "y": len(primary_endpoints(source)) - endpoint["order"] + offsets[arm["id"]],
                    }
                )
    return rows


def make_figure(source: dict, out_dir: Path) -> None:
    endpoints = sorted(primary_endpoints(source), key=lambda e: e["order"])
    plot_rows = build_plot_rows(source)
    n = len(endpoints)
    y_positions = {e["id"]: n - e["order"] for e in endpoints}

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#c9ced6",
            "axes.linewidth": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(13.4, 8.4), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, left=0.205, right=0.985, top=0.835, bottom=0.265, wspace=0.075
    )
    axes = {
        "ap": fig.add_subplot(gs[0, 0]),
        "auroc": fig.add_subplot(gs[0, 1]),
    }

    panel_titles = {
        "ap": "A.  Paired difference in average precision (\u0394AP)",
        "auroc": "B.  Paired difference in AUROC (\u0394AUROC)",
    }

    for metric, ax in axes.items():
        # Alternating row bands and a divider between current-image and future-event targets.
        for y in range(n):
            if y % 2 == 0:
                ax.axhspan(y - 0.46, y + 0.46, color="#f3f5f8", zorder=0, linewidth=0)
        ax.axhline(1.5, color="#aeb5bf", linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.axvline(0.0, color="#3b4250", linewidth=1.0, zorder=2)
        ax.grid(axis="x", color="#d7dce3", linewidth=0.7, zorder=1)
        ax.set_axisbelow(True)

        for row in [r for r in plot_rows if r["metric"] == metric]:
            style = ARM_STYLES[row["style_key"]]
            delta, lo, hi = row["delta"], row["ci_low"], row["ci_high"]
            if row["provisional"]:
                # Provisional: dashed CI bar with manual caps and open marker.
                ax.plot(
                    [lo, hi], [row["y"], row["y"]],
                    color=style["color"], linestyle=(0, (4, 2.4)), linewidth=1.9, zorder=3,
                )
                for bound in (lo, hi):
                    ax.plot(
                        [bound, bound], [row["y"] - 0.042, row["y"] + 0.042],
                        color=style["color"], linewidth=1.25, zorder=3,
                    )
                ax.scatter(
                    [delta], [row["y"]], s=style["size"], marker=style["marker"],
                    facecolor="white", edgecolor=style["color"], linewidth=1.6, zorder=4,
                )
            else:
                ax.errorbar(
                    delta,
                    row["y"],
                    xerr=[[delta - lo], [hi - delta]],
                    fmt="none",
                    ecolor=style["color"],
                    elinewidth=1.7,
                    capsize=2.6,
                    capthick=1.25,
                    zorder=3,
                )
                ax.scatter(
                    [delta],
                    [row["y"]],
                    s=style["size"],
                    marker=style["marker"],
                    facecolor=style["color"],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=4,
                )

        ax.set_xlim(*X_LIMITS)
        ax.set_xticks(X_TICKS)
        ax.xaxis.set_major_formatter(FuncFormatter(x_formatter))
        ax.set_ylim(-0.58, n - 0.42)
        ax.set_yticks([y_positions[e["id"]] for e in endpoints])
        ax.set_yticklabels([tick_label(e) for e in endpoints], fontsize=9.9, linespacing=1.25)
        if metric == "ap":
            ax.tick_params(axis="y", pad=8)
        else:
            ax.tick_params(axis="y", labelleft=False, left=False)
        ax.tick_params(axis="x", labelsize=9.3, length=3, width=0.8)
        ax.tick_params(axis="y", length=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.set_xlabel("lower than baseline  \u2190   paired \u0394   \u2192  higher than baseline", fontsize=9.3, color=MUTED, labelpad=7)
        ax.set_title(panel_titles[metric], loc="left", fontsize=11.6, fontweight="bold", pad=10)

    fig.text(
        0.018,
        0.975,
        "Readability ladder: frozen-encoder gains shrink from current-image findings to future events",
        fontsize=17.2,
        fontweight="bold",
        ha="left",
        va="top",
        color=INK,
    )
    fig.text(
        0.018,
        0.932,
        "Points are observed paired differences; bars are 95% paired patient-bootstrap CIs. "
        "Top three endpoints: added to AP/PA projection alone.  Bottom two: added to a structured clinical baseline.\n"
        "Absence of an encoder row means that contrast was not run; the 48-h arm is a two-score probe, not a four-encoder benchmark.",
        fontsize=9.8,
        ha="left",
        va="top",
        color=MUTED,
        linespacing=1.45,
    )

    handles = []
    labels = []
    for key in ARM_ORDER:
        style = ARM_STYLES[key]
        handles.append(
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker=style["marker"],
                markersize=8.2 if style["marker"] != "*" else 11,
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=style["label"],
            )
        )
        labels.append(style["label"])
    score = ARM_STYLES["scores"]
    handles.append(
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker=score["marker"],
            markersize=11,
            markerfacecolor=score["color"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=score["label"],
        )
    )
    labels.append(score["label"])
    handles.append(
        Line2D(
            [0], [0],
            color=MUTED,
            linestyle=(0, (4, 2.4)),
            linewidth=1.8,
            marker="o",
            markersize=7.8,
            markerfacecolor="white",
            markeredgecolor=MUTED,
            markeredgewidth=1.4,
            label="Provisional\u2020 (CI under review)",
        )
    )
    labels.append("Provisional\u2020 (CI under review)")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=6,
        columnspacing=1.25,
        frameon=False,
        fontsize=9.8,
        handletextpad=0.5,
    )
    fig.text(
        0.5,
        0.022,
        f"\u2020 LVEF \u2264 40%: {REVIEW_BADGE} (open markers, dashed CIs; pending v2 fold-scaler + weighted-bootstrap rerun).\n"
        "48-h ward: two NIH finding scores (edema, effusion) added to laboratories + AP/PA projection.  "
        "HF 30-day readmission: NIH global embedding added, and edema + cardiomegaly scores added, to the structured clinical baseline.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        linespacing=1.5,
        color=MUTED,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "figure_readability_ladder.png"
    pdf_path = out_dir / "figure_readability_ladder.pdf"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)

    csv_path = out_dir / "figure_readability_ladder_plotdata.csv"
    fieldnames = [
        "endpoint_id",
        "endpoint_label",
        "endpoint_order",
        "arm_id",
        "arm_label",
        "style_key",
        "metric",
        "delta",
        "ci_low",
        "ci_high",
        "provisional",
        "review_status",
        "y",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in plot_rows:
            writer.writerow(row)

    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {csv_path} ({len(plot_rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    source = load_source_numbers(args.source)
    make_figure(source, args.out_dir)


if __name__ == "__main__":
    main()
