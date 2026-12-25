#!/usr/bin/env python3
"""Deterministic aggregate-only figures for course/report.tex and extension JSONs.

Default figure (no extra inputs needed; only matplotlib is required):
    python3 readability/plot_report_figures.py

Writes into readability/results/:
  figure_finding_contrast.pdf (vector, byte-deterministic), .png (300 dpi), _plotdata.csv

Optional figures from real reproduce_extensions.py aggregate envelopes:
    python3 readability/plot_report_figures.py \
        --pairwise-json /private/encoder_pairwise.aggregate.json \
        --view-strata-json /private/view_strata.aggregate.json \
        --out-dir readability/results

Reads aggregate scalars only. Never draws violin/density shapes from summary CIs,
never reads patient-level arrays, and refuses synthetic smoke envelopes for report
figures unless --allow-synthetic is passed explicitly (which watermarks the figure).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

HERE = Path(__file__).resolve().parent
SOURCE_PATH = HERE / "source_numbers.json"
RESULTS_DIR = HERE / "results"

INK = "#1f2328"
MUTED = "#57606a"
ZERO_COLOR = "#4b5563"
ARM_COLORS = {
    "nih": "#1f5fa8",
    "imagenet": "#c0392b",
    "deit": "#2e8b57",
    "vim": "#7b4fa0",
}
SHORT_ARM = {
    "view_plus_nih": "NIH",
    "view_plus_imagenet": "ImageNet",
    "view_plus_deit": "DeiT",
    "view_plus_vim": "Vim",
    "cxr_only_nih": "NIH (CXR-only)",
    "cxr_only_imagenet": "ImageNet (CXR-only)",
    "cxr_only_deit": "DeiT (CXR-only)",
    "cxr_only_vim": "Vim (CXR-only)",
    "nih": "NIH DenseNet121",
    "imagenet": "ImageNet DenseNet121",
    "deit": "DeiT-Tiny",
    "vim": "Vim-Tiny",
}
ENCODERS = ("nih", "imagenet", "deit", "vim")
LABEL_TITLES = {"edema": "Pulmonary edema", "effusion": "Pleural effusion"}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.edgecolor": "#c9ced6",
            "axes.linewidth": 0.7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
        }
    )


def _fmt_signed(value: float, digits: int = 3) -> str:
    text = f"{value:+.{digits}f}"
    return text.replace("-", "\u2212")


def _fmt_ci(lo: float, hi: float, digits: int = 3) -> str:
    def part(x: float) -> str:
        return f"{x:.{digits}f}".replace("-", "\u2212")

    return f"[{part(lo)}, {part(hi)}]"


def _endpoint(source: dict, endpoint_id: str) -> dict:
    for ep in source["endpoints"]:
        if ep["id"] == endpoint_id:
            return ep
    raise KeyError(f"endpoint not found in source_numbers.json: {endpoint_id}")


def build_contrast_rows(source: dict) -> list[dict]:
    """Two panels: finding-probe ΔAP vs view_only, and ward ΔAP/ΔAUROC vs labs+view."""
    rows: list[dict] = []
    for ep_id in ("pulmonary_edema", "pleural_effusion"):
        ep = _endpoint(source, ep_id)
        for arm in ep["arms"]:
            rows.append(
                {
                    "panel": "finding_probe",
                    "endpoint_id": ep_id,
                    "arm_id": arm["id"],
                    "label": arm["label"],
                    "metric": "ap",
                    "baseline": ep["baseline"]["ap"],
                    "value": arm["ap"],
                    "delta": arm["ap_delta"],
                    "ci_low": arm["ap_ci"][0],
                    "ci_high": arm["ap_ci"][1],
                    "n_test": ep["n_test"],
                    "positives": ep["positives"],
                    "events": ep["events"],
                }
            )
    ward = _endpoint(source, "ward_48h")
    for arm in ward["arms"]:
        if arm["id"] != "two_scores":
            continue
        for metric in ("ap", "auroc"):
            rows.append(
                {
                    "panel": "ward_boundary",
                    "endpoint_id": "ward_48h",
                    "arm_id": arm["id"],
                    "label": arm["label"],
                    "metric": metric,
                    "baseline": ward["baseline"][metric],
                    "value": arm[metric],
                    "delta": arm[f"{metric}_delta"],
                    "ci_low": arm[f"{metric}_ci"][0],
                    "ci_high": arm[f"{metric}_ci"][1],
                    "n_test": ward["n_test"],
                    "positives": ward["positives"],
                    "events": ward["events"],
                }
            )
    for row in rows:
        assert row["ci_low"] - 1e-9 <= row["delta"] <= row["ci_high"] + 1e-9
    return rows


def _off_text_axis(ax: plt.Axes) -> None:
    ax.axis("off")


def make_contrast_figure(source: dict, out_dir: Path) -> list[Path]:
    _apply_style()
    rows = build_contrast_rows(source)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.2, 3.05))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.15], wspace=0.32)
    ga = outer[0].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.04)
    gb = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.7], wspace=0.04)
    ax_a = fig.add_subplot(ga[0, 0])
    txt_a = fig.add_subplot(ga[0, 1], sharey=ax_a)
    ax_b = fig.add_subplot(gb[0, 0])
    txt_b = fig.add_subplot(gb[0, 1], sharey=ax_b)

    top_group = [r for r in rows if r["panel"] == "finding_probe" and r["endpoint_id"] == "pulmonary_edema"]
    bot_group = [r for r in rows if r["panel"] == "finding_probe" and r["endpoint_id"] == "pleural_effusion"]
    ordered = top_group + bot_group
    y_positions = [7.6, 6.6, 5.6, 4.6, 2.4, 1.4, 0.4, -0.6]
    ylim_a = (-1.5, 9.8)

    for row, y in zip(ordered, y_positions):
        color = ARM_COLORS[row["arm_id"]]
        ax_a.errorbar(
            row["delta"], y,
            xerr=[[row["delta"] - row["ci_low"]], [row["ci_high"] - row["delta"]]],
            fmt="o", color=color, ecolor=color, elinewidth=1.4, capsize=2.5, markersize=4.5, zorder=3,
        )
    ax_a.axvline(0.0, color=ZERO_COLOR, linestyle="--", linewidth=0.9, zorder=1)
    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([r["label"] for r in ordered], fontsize=7.0)
    ax_a.set_ylim(*ylim_a)
    ax_a.set_xlim(-0.05, 0.46)
    ax_a.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_a.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax_a.tick_params(axis="x", labelsize=7.0)
    ax_a.set_xlabel("Paired \u0394AP vs. AP/PA (95% CI)", fontsize=7.4)
    ax_a.set_title("A  Report-finding decoding", loc="left", pad=10, fontsize=8.4)
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.text(-0.03, 8.8, "Edema (n=170, 82 pos.)", fontsize=6.7, fontweight="bold", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax_a.text(-0.03, 3.5, "Effusion (n=256, 166 pos.)", fontsize=6.7, fontweight="bold", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    _off_text_axis(txt_a)
    txt_a.set_ylim(*ylim_a)
    txt_a.text(0.0, 9.15, "Test AP | \u0394AP [95% CI]", fontsize=6.8, fontweight="bold", va="center")
    for row, y in zip(ordered, y_positions):
        txt_a.text(
            0.0, y,
            f"{row['value']:.3f} | {_fmt_signed(row['delta'])} {_fmt_ci(row['ci_low'], row['ci_high'])}",
            fontsize=6.5, va="center", family="DejaVu Sans Mono",
        )

    b_rows = [r for r in rows if r["panel"] == "ward_boundary"]
    b_y = [2.3, 0.9]
    ylim_b = (0.0, 3.8)
    for row, y in zip(b_rows, b_y):
        color = "#00675e" if row["metric"] == "ap" else "#1f5fa8"
        ax_b.errorbar(
            row["delta"], y,
            xerr=[[row["delta"] - row["ci_low"]], [row["ci_high"] - row["delta"]]],
            fmt="s" if row["metric"] == "ap" else "D", color=color, ecolor=color,
            elinewidth=1.5, capsize=3, markersize=4.5,
        )
    ax_b.axvline(0.0, color=ZERO_COLOR, linestyle="--", linewidth=0.9, zorder=1)
    ax_b.set_yticks(b_y)
    ax_b.set_yticklabels(["\u0394AP", "\u0394AUROC"], fontsize=7.0)
    ax_b.set_ylim(*ylim_b)
    ax_b.set_xlim(-0.11, 0.09)
    ax_b.set_xticks([-0.10, 0.0, 0.05])
    ax_b.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_b.tick_params(axis="x", labelsize=6.8)
    ax_b.set_xlabel("Paired diff. (95% CI)", fontsize=7.4)
    ax_b.set_title("B  48-h ward boundary", loc="left", pad=10, fontsize=8.4)
    ax_b.spines[["top", "right"]].set_visible(False)

    _off_text_axis(txt_b)
    txt_b.set_ylim(*ylim_b)
    txt_b.text(0.0, 3.35, "Difference [95% CI]", fontsize=6.6, fontweight="bold", va="center")
    for row, y in zip(b_rows, b_y):
        txt_b.text(
            0.0, y,
            f"{_fmt_signed(row['delta'])} {_fmt_ci(row['ci_low'], row['ci_high'])}",
            fontsize=6.3, va="center", family="DejaVu Sans Mono",
        )
    txt_b.text(0.0, 0.15, "Base 0.244 / 0.679\nn=198, 26 events", fontsize=6.2, color=MUTED, va="bottom")

    fig.text(
        0.0, -0.04,
        "Exploratory test; nominal 95% CIs from 2,000 patient-cluster draws. "
        "Intervals compare each arm with its baseline, not encoders pairwise.",
        fontsize=6.3, color=MUTED,
    )
    fig.subplots_adjust(left=0.15, right=0.985, top=0.88, bottom=0.20)
    paths = [out_dir / "figure_finding_contrast.pdf", out_dir / "figure_finding_contrast.png"]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=0.08, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.08, dpi=300, facecolor="white")
    plt.close(fig)

    csv_path = out_dir / "figure_finding_contrast_plotdata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return [*paths, csv_path]


def load_extension_results(path: Path, expected_subcommand: str, *, allow_synthetic: bool = False) -> tuple[dict, bool]:
    with Path(path).open(encoding="utf-8") as handle:
        env = json.load(handle)
    if not isinstance(env, dict) or "results" not in env:
        raise ValueError(f"Not a reproduce_extensions.py envelope: {path}")
    origin = env.get("result_origin")
    is_synthetic = origin == "synthetic_smoke" or env.get("subcommand") == "smoke"
    if is_synthetic and not allow_synthetic:
        raise ValueError(f"Refusing synthetic smoke JSON for a report figure: {path}")
    if not is_synthetic and origin != "fresh_rerun_from_cache":
        raise ValueError(f"Unexpected result_origin={origin!r} in {path}")
    sub = env.get("subcommand")
    if sub == "smoke":
        results = env["results"].get(expected_subcommand)
    elif sub == expected_subcommand:
        results = env["results"]
    else:
        raise ValueError(f"Envelope subcommand {sub!r} != {expected_subcommand!r}")
    if not isinstance(results, dict):
        raise ValueError(f"Missing {expected_subcommand} results in {path}")
    return results, bool(is_synthetic)


def build_pairwise_rows(results: dict, *, include_cxr_only: bool = False) -> list[dict]:
    arms = [f"view_plus_{k}" for k in ENCODERS]
    if include_cxr_only:
        arms += [f"cxr_only_{k}" for k in ENCODERS]
    canon_pairs = [(arms[i], arms[j]) for i in range(len(arms)) for j in range(i + 1, len(arms))]
    pre_specified = {tuple(p) for p in results.get("primary_pairs_pre_specified", [])}

    rows = []
    for label in ("edema", "effusion"):
        block = results["per_label"][label]["test"]
        contrasts = block["contrasts"]
        holm_map = block.get("primary_holm_ap", {})
        for a, b in canon_pairs:
            direct = f"{a}__minus__{b}"
            reverse = f"{b}__minus__{a}"
            if direct in contrasts:
                entry, sign = contrasts[direct], 1.0
            elif reverse in contrasts:
                entry, sign = contrasts[reverse], -1.0
            else:
                continue
            metric = entry["ap"]
            ci_lo, ci_hi = sorted((sign * metric["ci95_percentile_unadjusted"][0], sign * metric["ci95_percentile_unadjusted"][1]))
            delta = sign * metric["delta"]
            is_primary = direct in holm_map or reverse in holm_map
            hp = holm_map.get(direct, holm_map.get(reverse)) if is_primary else None
            rows.append(
                {
                    "label": label,
                    "arm_a": a,
                    "arm_b": b,
                    "label_a": SHORT_ARM.get(a, a),
                    "label_b": SHORT_ARM.get(b, b),
                    "delta": delta,
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "p_boot_two_sided": metric["p_boot_two_sided"],
                    "bh_q_ap": entry.get("exploratory_six_encoder_pairs_bh_q_ap"),
                    "in_pre_specified_family": bool(is_primary),
                    "holm_p_ap": hp,
                    "n_test": block["rows"],
                    "positives": block["positives"],
                    "prevalence": block["prevalence"],
                }
            )
    return rows


def make_pairwise_figure(results: dict, out_dir: Path, *, is_synthetic: bool = False) -> list[Path]:
    _apply_style()
    rows = build_pairwise_rows(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 5.0))
    outer = fig.add_gridspec(2, 1, hspace=0.62)
    for r_idx, label in enumerate(("edema", "effusion")):
        sub = [r for r in rows if r["label"] == label]
        y = list(range(len(sub)))[::-1]
        ylim = (-0.8, len(sub) + 0.3)
        ga = outer[r_idx].subgridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.03)
        ax = fig.add_subplot(ga[0, 0])
        txt = fig.add_subplot(ga[0, 1], sharey=ax)
        all_lo = min([r["ci_low"] for r in sub] + [0.0])
        all_hi = max([r["ci_high"] for r in sub] + [0.0])
        pad = max(0.02, (all_hi - all_lo) * 0.12)
        for r, yi in zip(sub, y):
            color = "#1f5fa8" if r["in_pre_specified_family"] else "#64748b"
            ax.errorbar(
                r["delta"], yi,
                xerr=[[r["delta"] - r["ci_low"]], [r["ci_high"] - r["delta"]]],
                fmt="o", color=color, ecolor=color, markersize=4, elinewidth=1.3, capsize=2,
            )
        ax.axvline(0.0, color=ZERO_COLOR, linestyle="--", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r['label_a']} \u2212 {r['label_b']}" for r in sub], fontsize=7.2)
        ax.set_ylim(*ylim)
        ax.set_xlim(all_lo - pad, all_hi + pad)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel("\u0394AP (A \u2212 B), nominal 95% CI", fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        n_info = sub[0]
        ax.set_title(
            f"{LABEL_TITLES[label]} (exploratory test n={n_info['n_test']}, prev={n_info['prevalence']:.3f})",
            fontsize=8, loc="left",
        )
        _off_text_axis(txt)
        txt.set_ylim(*ylim)
        txt.text(0.0, len(sub) - 0.25, "\u0394AP [95% CI]  (Holm p if pre-specified)", fontsize=6.6, fontweight="bold", va="center")
        for r, yi in zip(sub, y):
            suffix = f"  (Holm p={r['holm_p_ap']:.3g})" if r["in_pre_specified_family"] and r["holm_p_ap"] is not None else ""
            txt.text(
                0.0, yi,
                f"{_fmt_signed(r['delta'])} {_fmt_ci(r['ci_low'], r['ci_high'])}{suffix}",
                fontsize=6.7, va="center",
            )
    fig.text(
        0.0, 0.005,
        "Blue = pre-specified AP family (m=4 Holm p); grey = exploratory pairs (BH q in JSON). Nominal 95% CIs are unadjusted.",
        fontsize=6.4, color=MUTED,
    )
    if is_synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC SMOKE ONLY - NOT A STUDY RESULT", fontsize=16, color="red", alpha=0.35, ha="center", rotation=25, weight="bold")
    fig.subplots_adjust(left=0.14, right=0.99, top=0.94, bottom=0.12)
    pdf = out_dir / "figure_encoder_pairwise.pdf"
    png = out_dir / "figure_encoder_pairwise.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, bbox_inches="tight", pad_inches=0.08, dpi=300, facecolor="white")
    plt.close(fig)
    csv_path = out_dir / "figure_encoder_pairwise_plotdata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return [pdf, png, csv_path]


def build_view_strata_rows(results: dict) -> list[dict]:
    rows = []
    for label in ("edema", "effusion"):
        subgroups = results["per_label"][label]["test_subgroups_from_all_train_model"]
        for stratum in ("PA_0", "AP_1"):
            block = subgroups.get(stratum, {})
            if not block.get("evaluable"):
                continue
            for enc in ENCODERS:
                arm_id = f"view_plus_{enc}"
                m = block["metrics_by_arm"][arm_id]
                rows.append(
                    {
                        "label": label,
                        "stratum": stratum,
                        "view_label": "PA (view=0)" if stratum == "PA_0" else "AP (view=1)",
                        "arm_id": arm_id,
                        "label_arm": SHORT_ARM[arm_id],
                        "auroc": m["auroc"],
                        "auroc_low": m["auroc_ci95_percentile_unadjusted"][0],
                        "auroc_high": m["auroc_ci95_percentile_unadjusted"][1],
                        "ap": m["ap"],
                        "ap_lift": m["ap_lift"],
                        "n_stratum": block["rows"],
                        "positives": block["positives"],
                        "prevalence": block["prevalence"],
                    }
                )
    return rows


def make_view_strata_figure(results: dict, out_dir: Path, *, is_synthetic: bool = False) -> list[Path]:
    _apply_style()
    rows = build_view_strata_rows(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), sharex=True, sharey=True)
    offsets = {"PA_0": 0.16, "AP_1": -0.16}
    colors = {"PA_0": "#1f5fa8", "AP_1": "#c0392b"}
    for ax, label in zip(axes, ("edema", "effusion")):
        y_base = {enc: 4 - idx for idx, enc in enumerate(ENCODERS)}
        for stratum in ("PA_0", "AP_1"):
            sub = [r for r in rows if r["label"] == label and r["stratum"] == stratum]
            for r in sub:
                yi = y_base[r["arm_id"].replace("view_plus_", "")] + offsets[stratum]
                ax.errorbar(
                    r["auroc"], yi,
                    xerr=[[r["auroc"] - r["auroc_low"]], [r["auroc_high"] - r["auroc"]]],
                    fmt="o" if stratum == "PA_0" else "s",
                    color=colors[stratum], markersize=4, elinewidth=1.3, capsize=2,
                    label=r["view_label"] if r["arm_id"] == "view_plus_nih" else None,
                )
        ax.axvline(0.5, color=ZERO_COLOR, linestyle="--", linewidth=0.9)
        ax.set_ylim(0.2, 4.7)
        ax.set_xlim(0.4, 1.02)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("Within-stratum AUROC (95% CI)", fontsize=7.5)
        ax.set_title(f"{LABEL_TITLES[label]} (all-train fit, exploratory)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(list(y_base.values()))
    axes[0].set_yticklabels([SHORT_ARM[f"view_plus_{k}"] for k in ENCODERS], fontsize=7.4)
    axes[1].tick_params(axis="y", length=0)
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False, fontsize=7.5)
    if is_synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC SMOKE ONLY - NOT A STUDY RESULT", fontsize=14, color="red", alpha=0.35, ha="center", rotation=20, weight="bold")
    fig.subplots_adjust(left=0.10, right=0.99, top=0.80, bottom=0.18, wspace=0.08)
    pdf = out_dir / "figure_view_strata.pdf"
    png = out_dir / "figure_view_strata.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, bbox_inches="tight", pad_inches=0.08, dpi=300, facecolor="white")
    plt.close(fig)
    csv_path = out_dir / "figure_view_strata_plotdata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return [pdf, png, csv_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE_PATH, help="Canonical on-file registry (default: source_numbers.json next to script)")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--pairwise-json", type=Path, help="Optional encoder_pairwise aggregate JSON envelope")
    parser.add_argument("--view-strata-json", type=Path, help="Optional view_strata aggregate JSON envelope")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic smoke envelopes (adds red watermark; tests only)")
    args = parser.parse_args()

    with args.source.open(encoding="utf-8") as handle:
        source = json.load(handle)
    written = make_contrast_figure(source, args.out_dir)
    if args.pairwise_json is not None:
        results, synthetic = load_extension_results(args.pairwise_json, "encoder_pairwise", allow_synthetic=args.allow_synthetic)
        written += make_pairwise_figure(results, args.out_dir, is_synthetic=synthetic)
    if args.view_strata_json is not None:
        results, synthetic = load_extension_results(args.view_strata_json, "view_strata", allow_synthetic=args.allow_synthetic)
        written += make_view_strata_figure(results, args.out_dir, is_synthetic=synthetic)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
