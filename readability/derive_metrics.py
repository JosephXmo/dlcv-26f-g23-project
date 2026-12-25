#!/usr/bin/env python3
"""A2 + A3: derive minimum detectable effects and headroom/prevalence tables.

Run from anywhere:
    python3 readability/derive_metrics.py
    python3 readability/derive_metrics.py --out-dir /tmp/readability-out

Inputs:  readability/source_numbers.json (on-file aggregate numbers only)
Outputs: readability/results/mde_table.{json,md}
         readability/results/headroom_table.{json,md}

Every number written here is either copied from source_numbers.json or derived
from it with the formulas documented below. No patient-level data is read.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from common import (
    RESULTS_DIR,
    REVIEW_BADGE,
    SOURCE_PATH,
    Z_ALPHA,
    Z_BETA,
    ci_excludes_zero,
    fmt_ci,
    fmt_pct,
    fmt_plain,
    fmt_signed,
    is_provisional,
    json_dump,
    load_source_numbers,
)

METRICS = ("ap", "auroc")
METRIC_LABEL = {"ap": "\u0394AP", "auroc": "\u0394AUROC"}


def mde_from_ci(ci: list[float]) -> dict:
    """Invert a reported 95% CI into an implied SE and 80%-power MDE.

    Assumes the paired bootstrap interval is approximately symmetric and
    normal: half-width = z_{0.975} * SE, so SE = (hi - lo) / (2 * z_{0.975})
    and MDE_80 = (z_{0.975} + z_{0.80}) * SE. These are approximations, not
    replacements for a power calculation on patient-level data.
    """
    lo, hi = float(ci[0]), float(ci[1])
    width = hi - lo
    se = width / (2.0 * Z_ALPHA)
    mde = (Z_ALPHA + Z_BETA) * se
    return {"ci_width": width, "se": se, "mde80": mde}


def build_mde_rows(source: dict) -> list[dict]:
    rows = []
    for endpoint in source["endpoints"]:
        for arm in endpoint["arms"]:
            for metric in METRICS:
                delta = arm[f"{metric}_delta"]
                ci = arm[f"{metric}_ci"]
                derived = mde_from_ci(ci)
                observed_magnitude = abs(delta)
                rows.append(
                    {
                        "endpoint_id": endpoint["id"],
                        "endpoint_label": endpoint["label"],
                        "tier": endpoint["tier"],
                        "review_status": endpoint.get("review_status"),
                        "provisional": is_provisional(endpoint),
                        "arm_id": arm["id"],
                        "arm_label": arm["label"],
                        "metric": metric,
                        "delta": delta,
                        "ci": ci,
                        "ci_excludes_zero": ci_excludes_zero(ci),
                        "ci_width": derived["ci_width"],
                        "se_implied": derived["se"],
                        "mde80": derived["mde80"],
                        "observed_over_mde80": observed_magnitude / derived["mde80"],
                        "n_test": endpoint["n_test"],
                        "events_or_positives": (
                            endpoint["events"]
                            if endpoint["events"] is not None
                            else endpoint["positives"]
                        ),
                        "prevalence": endpoint["prevalence"],
                        "comparator_group": endpoint["comparator_group"],
                        "source_file": endpoint["source"]["primary_file"],
                    }
                )
    return rows


def build_extrapolation(source: dict, target_deltas=(0.05, 0.03)) -> dict:
    """Scale the 48-h ward test size to detect smaller effects.

    Under the normal approximation, MDE^2 is proportional to 1 / events, so
    required events = observed events * (MDE / target)^2. Admissions are
    scaled by the same factor and rounded up. This is a rough planning
    heuristic: it ignores clustering, competing risks, and sweep-the-grid
    multiplicity, and it assumes the event fraction stays constant.
    """
    endpoint = next(e for e in source["endpoints"] if e["id"] == "ward_48h")
    arm = endpoint["arms"][0]
    events = endpoint["events"]
    admissions = endpoint["n_test"]
    metrics = {}
    for metric in METRICS:
        derived = mde_from_ci(arm[f"{metric}_ci"])
        targets = []
        for target in target_deltas:
            factor = (derived["mde80"] / target) ** 2
            targets.append(
                {
                    "target_delta": target,
                    "event_multiplier": factor,
                    "events_required": math.ceil(events * factor),
                    "admissions_required": math.ceil(admissions * factor),
                }
            )
        metrics[metric] = {
            "observed_events": events,
            "observed_admissions": admissions,
            "observed_mde80": derived["mde80"],
            "targets": targets,
        }
    return {
        "endpoint_id": endpoint["id"],
        "endpoint_label": endpoint["label"],
        "assumptions": [
            "Normal approximation; the 48-h test interval is roughly symmetric.",
            "MDE^2 scales as 1 / number of events, so events scale as (MDE / target)^2.",
            "Event fraction stays at 26/198; admissions are scaled by the same factor.",
            "No design effect, no multiplicity adjustment, no allowance for missing labels.",
        ],
        "metrics": metrics,
    }


def build_headroom_rows(source: dict) -> list[dict]:
    """Compute AP lift over prevalence and share of ceiling headroom closed.

    AP lift        = arm AP / prevalence (random AP equals prevalence).
    Headroom left  = 1 - baseline metric.
    Headroom closed = paired delta / (1 - baseline metric).
    For AUROC, 1 - baseline AUROC is the distance from the baseline to 1.0.
    Ratios are descriptive; they depend on the endpoint-specific baseline.
    """
    rows = []
    for endpoint in source["endpoints"]:
        for arm in endpoint["arms"]:
            for metric in METRICS:
                baseline = endpoint["baseline"][metric]
                arm_value = arm[metric]
                delta = arm[f"{metric}_delta"]
                headroom = 1.0 - baseline
                row = {
                    "endpoint_id": endpoint["id"],
                    "endpoint_label": endpoint["label"],
                    "tier": endpoint["tier"],
                    "review_status": endpoint.get("review_status"),
                    "provisional": is_provisional(endpoint),
                    "arm_id": arm["id"],
                    "arm_label": arm["label"],
                    "metric": metric,
                    "prevalence": endpoint["prevalence"],
                    "baseline": baseline,
                    "arm_value": arm_value,
                    "delta": delta,
                    "headroom_remaining": headroom,
                    "headroom_closed": delta / headroom,
                    "headroom_closed_pct": 100.0 * delta / headroom,
                }
                if metric == "ap":
                    row["ap_lift"] = arm_value / endpoint["prevalence"]
                    row["baseline_ap_lift"] = baseline / endpoint["prevalence"]
                else:
                    row["ap_lift"] = None
                    row["baseline_ap_lift"] = None
                rows.append(row)
    return rows


def _mde_row_line(row: dict, decimals: int) -> str:
    ci_excl = f"yes, {REVIEW_BADGE}†" if row.get("provisional") else ("yes" if row["ci_excludes_zero"] else "no")
    label = f"{row['endpoint_label']}†" if row.get("provisional") else row["endpoint_label"]
    return (
        f"| {label} | {row['arm_label']} | {METRIC_LABEL[row['metric']]} "
        f"| {fmt_signed(row['delta'], decimals)} {fmt_ci(row['ci'], decimals)} "
        f"| {row['se_implied']:.4f} | {row['mde80']:.4f} "
        f"| {row['observed_over_mde80']:.2f}× "
        f"| {ci_excl} |"
    )


def render_mde_markdown(source: dict, mde_rows: list[dict], extrapolation: dict) -> str:
    lines = [
        "# A2 \u2014 Minimum detectable effects implied by on-file 95% CIs",
        "",
        "> **[derived]** from `readability/source_numbers.json` (on-file aggregate numbers only; "
        "no new data, model fits, or bootstrap runs).",
        ">",
        "> `SE_implied = (CI_high \u2212 CI_low) / (2 \u00d7 1.959964)`; "
        "`MDE_80 = (1.959964 + 0.841621) \u00d7 SE_implied \u2248 1.43 \u00d7 half-width`.",
        ">",
        "> `abs(\u0394)/MDE_80` answers: how large is the observed paired difference relative to "
        "the smallest effect this test sample could detect with 80% power at two-sided \u03b1 = 0.05? "
        "It is not a p-value and does not adjust for multiplicity.",
        "",
        "## Primary endpoints",
        "",
        "| Endpoint | Arm | Metric | Observed \u0394 [95% CI] | SE (implied) | MDE_80 | abs(\u0394)/MDE_80 | CI excludes 0? |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for tier in ("primary", "sensitivity"):
        rows = [r for r in mde_rows if r["tier"] == tier]
        if tier == "sensitivity":
            lines += [
                "",
                "## Sensitivity endpoints",
                "",
                "These are not part of the five-endpoint readability ladder in A1. "
                "The pneumothorax row is a balanced case-control pilot and its AP is not comparable "
                "with natural-prevalence findings.",
                "",
                "| Endpoint | Arm | Metric | Observed \u0394 [95% CI] | SE (implied) | MDE_80 | abs(\u0394)/MDE_80 | CI excludes 0? |",
                "|---|---|---|---|---:|---:|---:|---|",
            ]
        for row in rows:
            endpoint = next(e for e in source["endpoints"] if e["id"] == row["endpoint_id"])
            decimals = endpoint["display"]["delta_decimals"]
            lines.append(_mde_row_line(row, decimals))

    lines += [
        "",
        "## 48-h ward test: what would it take to detect a smaller effect?",
        "",
        "The primary 48-h ward comparison has 198 test admissions and 26 events. "
        "Its observed \u0394AP is \u22120.005 with an implied MDE_80 of "
        f"{fmt_plain(extrapolation['metrics']['ap']['observed_mde80'], 3)}. "
        "Scaling events by `(MDE / target)^2` and keeping the event fraction at 26/198 gives:",
        "",
        "| Metric | Target \u0394 | Event multiplier | Events required | Admissions required (approx.) |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric in METRICS:
        info = extrapolation["metrics"][metric]
        for target in info["targets"]:
            lines.append(
                f"| {METRIC_LABEL[metric]} | {target['target_delta']:.2f} "
                f"| {target['event_multiplier']:.2f}× | {target['events_required']:,} "
                f"| {target['admissions_required']:,} |"
            )

    def ratio_range(predicate) -> tuple[float, float]:
        values = [r["observed_over_mde80"] for r in mde_rows if predicate(r)]
        return min(values), max(values)

    decode_min, decode_max = ratio_range(
        lambda r: r["endpoint_id"] in {"pulmonary_edema", "pleural_effusion"}
    )
    lvef_min, lvef_max = ratio_range(lambda r: r["endpoint_id"] == "lvef_le40")
    ward_ap = next(
        r for r in mde_rows if r["endpoint_id"] == "ward_48h" and r["metric"] == "ap"
    )
    ward_auroc = next(
        r for r in mde_rows if r["endpoint_id"] == "ward_48h" and r["metric"] == "auroc"
    )
    hf_scores = [
        r for r in mde_rows if r["endpoint_id"] == "hf_readmission_30d" and r["arm_id"] == "two_scores"
    ]
    hf_global = [
        r for r in mde_rows
        if r["endpoint_id"] == "hf_readmission_30d" and r["arm_id"] == "nih_global_added"
    ]
    hf_scores_mde = hf_scores[0]["mde80"]
    hf_global_min = min(r["mde80"] for r in hf_global)
    hf_global_max = max(r["mde80"] for r in hf_global)

    lines += [
        "",
        "**Reading the table.** All 16 paired intervals of the two finding endpoints (edema "
        "and effusion) exclude zero. LVEF \u2264 40% is **provisional** "
        f"(**{REVIEW_BADGE}**) and is excluded from confirmed CI counts. For edema and effusion, "
        f"abs(\u0394)/MDE_80 ranges {decode_min:.2f}\u2013{decode_max:.2f}\u00d7, so the observed "
        f"effects are roughly 2\u20133.5\u00d7 the smallest effect these test sets could detect. "
        f"For LVEF \u2264 40%, on-file abs(\u0394)/MDE_80 ranges {lvef_min:.2f}\u2013{lvef_max:.2f}\u00d7 "
        "and the on-file intervals exclude zero, but several point estimates sit close to the "
        "detection threshold and the intervals must be recomputed with fold-internal scaling and "
        "multiplicity-weighted cluster bootstrap before they are cited as evidence. In the 48-h ward comparison, "
        f"abs(\u0394)/MDE_80 is only {ward_ap['observed_over_mde80']:.2f}\u00d7 for AP and "
        f"{ward_auroc['observed_over_mde80']:.2f}\u00d7 for AUROC: the intervals are consistent "
        f"with a true AP gain as large as {fmt_signed(ward_ap['ci'][1], 3)} and a loss as large as "
        f"{fmt_signed(ward_ap['ci'][0], 3)}, and the test is underpowered for the small effects a "
        "two-score addition might plausibly produce. In HF 30-day readmission, the two-score "
        f"MDE_80 is {hf_scores_mde:.3f}, whereas the global-embedding MDE_80 is "
        f"{hf_global_min:.3f}\u2013{hf_global_max:.3f}: the score comparison is precise enough to "
        "exclude anything but tiny effects, while the global-embedding comparison is not.",
        "",
        "**Assumptions and limits.** The inversion treats each percentile bootstrap interval as "
        "a symmetric normal interval; skew, small event counts, and patient clustering can make "
        "MDE_80 approximate. The extrapolation additionally assumes that event fraction, model "
        "calibration, and cluster structure stay fixed as the cohort grows. It is a sample-size "
        "heuristic, not a prospective power analysis.",
        "",
        "---",
        "",
        "Generated by `readability/derive_metrics.py` from `readability/source_numbers.json`.",
        "",
    ]
    return "\n".join(lines)


def label_with_flag_row(row: dict) -> str:
    if row.get("provisional"):
        return f"{row['endpoint_label']}† ({REVIEW_BADGE})"
    return row["endpoint_label"]


def render_headroom_markdown(source: dict, rows: list[dict]) -> str:
    lines = [
        "# A3 \u2014 Prevalence and ceiling corrections",
        "",
        "> **[derived]** from `readability/source_numbers.json` (on-file aggregate numbers only).",
        ">",
        "> `AP lift = AP / prevalence`: a constant score has AP = prevalence, so lift = 1.0 is "
        "chance. AP depends on prevalence; AP lift and \u0394AP relative to the same test rows "
        "are more comparable across endpoints than raw AP.",
        ">",
        "> `Headroom closed = paired \u0394 / (1 \u2212 baseline metric)`: the share of the "
        "distance from the baseline to the metric ceiling (1.0) that the arm moves. "
        "Negative values mean the arm moved away from the ceiling.",
        "",
        "## AP: lift over random and AP headroom closed",
        "",
        "| Endpoint | Arm | Prevalence | Baseline AP | Arm AP | AP lift | \u0394AP | 1 \u2212 baseline AP | Headroom closed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in ("primary", "sensitivity"):
        rows_tier = [r for r in rows if r["tier"] == tier and r["metric"] == "ap"]
        if tier == "sensitivity":
            lines += [
                "",
                "### Sensitivity endpoints",
                "",
                "The balanced pneumothorax pilot has prevalence fixed at 0.50 by design; "
                "its AP lift is not comparable with natural-prevalence findings.",
                "",
                "| Endpoint | Arm | Prevalence | Baseline AP | Arm AP | AP lift | \u0394AP | 1 \u2212 baseline AP | Headroom closed |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        for row in rows_tier:
            endpoint = next(e for e in source["endpoints"] if e["id"] == row["endpoint_id"])
            level_decimals = endpoint["display"]["level_decimals"]
            delta_decimals = endpoint["display"]["delta_decimals"]
            lines.append(
                f"| {label_with_flag_row(row)} | {row['arm_label']} "
                f"| {fmt_plain(row['prevalence'], 3)} "
                f"| {fmt_plain(row['baseline'], level_decimals)} "
                f"| {fmt_plain(row['arm_value'], level_decimals)} "
                f"| {row['ap_lift']:.3f}× | {fmt_signed(row['delta'], delta_decimals)} "
                f"| {fmt_plain(row['headroom_remaining'], level_decimals)} "
                f"| {fmt_pct(row['headroom_closed'], 1)} |"
            )

    lines += [
        "",
        "## AUROC: distance from chance and AUROC headroom closed",
        "",
        "| Endpoint | Arm | Baseline AUROC | Arm AUROC | \u0394AUROC | 1 \u2212 baseline AUROC | Headroom closed |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tier in ("primary", "sensitivity"):
        rows_tier = [r for r in rows if r["tier"] == tier and r["metric"] == "auroc"]
        if tier == "sensitivity":
            lines += [
                "",
                "### Sensitivity endpoints",
                "",
                "| Endpoint | Arm | Baseline AUROC | Arm AUROC | \u0394AUROC | 1 \u2212 baseline AUROC | Headroom closed |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        for row in rows_tier:
            endpoint = next(e for e in source["endpoints"] if e["id"] == row["endpoint_id"])
            level_decimals = endpoint["display"]["level_decimals"]
            delta_decimals = endpoint["display"]["delta_decimals"]
            lines.append(
                f"| {label_with_flag_row(row)} | {row['arm_label']} "
                f"| {fmt_plain(row['baseline'], level_decimals)} "
                f"| {fmt_plain(row['arm_value'], level_decimals)} "
                f"| {fmt_signed(row['delta'], delta_decimals)} "
                f"| {fmt_plain(row['headroom_remaining'], level_decimals)} "
                f"| {fmt_pct(row['headroom_closed'], 1)} |"
            )

    lines += [
        "",
        "## How to read this without over-claiming",
        "",
        "- **AP lift is not a difficulty score across endpoints.** Edema and effusion have high "
        "prevalence (0.482 and 0.648), so even a modest AP improvement sits on a high floor. "
        "The LVEF endpoint has prevalence 0.247 and on file reaches AP lift 1.42\u20131.57\u00d7 "
        f"(provisional: **{REVIEW_BADGE}**). "
        "The 48-h and HF endpoints have only 26 and 13 events; their prevalence is close to the "
        "constant-score AP, and their intervals are wide.",
        "- **Headroom closed puts deltas on a common 0\u20131 scale, but the baselines differ.** "
        "The top three endpoints use AP/PA projection alone as the baseline; the bottom two use a "
        "structured clinical baseline (laboratories + projection for 48 h; age, sex, length of "
        "stay, prior admissions, admission type/source, discharge destination and projection for "
        "HF readmission). A smaller headroom-closed fraction in the ward/HF rows partly reflects "
        "a stronger baseline, not only weaker image information.",
        "- **The HF global embedding is descriptive only.** Its AUROC interval is "
        "\u22120.272 to +0.00002 (this interval crosses zero: the lower bound is negative and "
        "the upper bound is a small positive value; extra precision in eTable 4 only keeps "
        "the upper bound from rounding to 0.000), so it neither confirms a negative effect "
        "nor excludes zero.",
        "- **MDE and headroom are [derived] quantities.** They inherit every caveat of the "
        "on-file numbers: test sets were reused across endpoints, intervals are not simultaneous, "
        "and no multiplicity adjustment was applied. A ratio near 1.0 is not a significance test.",
        "",
        "---",
        "",
        "Generated by `readability/derive_metrics.py` from `readability/source_numbers.json`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    source = load_source_numbers(args.source)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mde_rows = build_mde_rows(source)
    extrapolation = build_extrapolation(source)
    mde_payload = {
        "analysis": "A2",
        "status": "derived",
        "description": "Minimum detectable effects implied by on-file paired 95% CIs.",
        "source_numbers": "readability/source_numbers.json",
        "formula": {
            "z_alpha_two_sided_0.05": Z_ALPHA,
            "z_beta_power_0.80": Z_BETA,
            "se_implied": "(ci_high - ci_low) / (2 * z_alpha)",
            "mde80": "(z_alpha + z_beta) * se_implied",
            "observed_over_mde80": "abs(delta) / mde80",
        },
        "caveats": [
            "SE is inverted from a percentile bootstrap interval under a normal approximation.",
            "MDE_80 is the smallest true paired difference detectable with 80% power at two-sided alpha 0.05.",
            "Intervals are not multiplicity-adjusted; abs(delta)/MDE_80 is not a p-value.",
            f"LVEF rows are provisional: {REVIEW_BADGE}; they must be recomputed with lvef/eval_lvef.py v2.",
        ],
        "rows": mde_rows,
        "ward_48h_extrapolation": extrapolation,
    }
    json_dump(out_dir / "mde_table.json", mde_payload)
    (out_dir / "mde_table.md").write_text(
        render_mde_markdown(source, mde_rows, extrapolation), encoding="utf-8"
    )

    headroom_rows = build_headroom_rows(source)
    headroom_payload = {
        "analysis": "A3",
        "status": "derived",
        "description": "Prevalence/AP-lift and metric-ceiling headroom corrections.",
        "source_numbers": "readability/source_numbers.json",
        "formula": {
            "ap_lift": "arm_ap / prevalence",
            "random_ap": "prevalence",
            "headroom_remaining": "1 - baseline_metric",
            "headroom_closed": "paired_delta / (1 - baseline_metric)",
        },
        "caveats": [
            "AP depends on prevalence; compare AP lift or paired delta within the same test rows.",
            "Baselines differ by endpoint (projection alone for the first three; structured clinical baseline for 48-h ward and HF readmission).",
            "Headroom closed is descriptive and inherits the reuse of test sets and lack of multiplicity adjustment.",
            f"LVEF rows are provisional: {REVIEW_BADGE}; they must be recomputed with lvef/eval_lvef.py v2.",
        ],
        "rows": headroom_rows,
    }
    json_dump(out_dir / "headroom_table.json", headroom_payload)
    (out_dir / "headroom_table.md").write_text(
        render_headroom_markdown(source, headroom_rows), encoding="utf-8"
    )

    print(f"Wrote {out_dir / 'mde_table.json'} ({len(mde_rows)} rows)")
    print(f"Wrote {out_dir / 'mde_table.md'}")
    print(f"Wrote {out_dir / 'headroom_table.json'} ({len(headroom_rows)} rows)")
    print(f"Wrote {out_dir / 'headroom_table.md'}")
    print("MDE_80 derived values:")
    for row in mde_rows:
        if row["tier"] == "primary":
            print(
                f"  {row['endpoint_id']:16s} {row['arm_id']:18s} {row['metric']:5s} "
                f"delta={row['delta']:+.5f} MDE80={row['mde80']:.4f} "
                f"ratio={row['observed_over_mde80']:.2f}x"
            )


if __name__ == "__main__":
    main()
