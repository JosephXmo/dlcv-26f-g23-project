#!/usr/bin/env python3
"""A4: regenerate canonical_numbers.md and audit numeric consistency.

Run from anywhere:
    python3 readability/audit_a4.py
    python3 readability/audit_a4.py --repo-root /path/to/repo --out-dir /tmp/out

Checks performed:
  1. Registry self-consistency: every arm has delta within its CI, CI is ordered,
     and delta agrees with (arm level - baseline level) to the printed precision.
  2. LVEF JSON cross-check: lvef_le40 / lvef_le50 levels, deltas, and CIs equal
     the values in lvef/results/*.aggregate.json after rounding.
  3. Stale-string scan: corrected legacy strings must not remain in the docs.
  4. Required-string scan: canonical strings must be present where expected.
  5. LVEF provisional-flag sync: endpoints backed by the legacy LVEF JSON must
     carry review_status = on_file_ci_validity_under_review; once a v2 aggregate
     JSON replaces them in lvef/results/, the flag must be deliberately cleared
     (or the endpoint re-tiered) following the decision rule in COLLAB.md section 7.

Exits nonzero if any check fails. Only aggregate numbers and text files are read.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from common import (
    HERE,
    REPO_ROOT,
    RESULTS_DIR,
    REVIEW_BADGE,
    REVIEW_STATUS_UNDER_REVIEW,
    SOURCE_PATH,
    fmt_ci,
    fmt_plain,
    fmt_signed,
    is_provisional,
    json_dump,
    load_source_numbers,
)

METRICS = ("ap", "auroc")
LVEF_FILES = {
    "lvef_le40": ("lvef/results/lvef_in_le40.aggregate.json", 40),
    "lvef_le50": ("lvef/results/lvef_in_le50.aggregate.json", 50),
}


def _tolerance(level_decimals: int) -> float:
    # Rounded levels can differ from pre-rounding paired deltas by one unit
    # in the last printed level decimal (e.g. 0.883 - 0.669 = 0.214 vs 0.215).
    return 1.5 * 10 ** (-level_decimals)


def check_arithmetic(source: dict) -> tuple[list[dict], list[dict]]:
    checks, failures = [], []
    for endpoint in source["endpoints"]:
        level_decimals = endpoint["display"]["level_decimals"]
        tol = _tolerance(level_decimals)
        for arm in endpoint["arms"]:
            for metric in METRICS:
                baseline = endpoint["baseline"][metric]
                level = arm[metric]
                delta = arm[f"{metric}_delta"]
                ci = arm[f"{metric}_ci"]
                recomputed = level - baseline
                diff = abs(recomputed - delta)
                ci_ordered = ci[0] < ci[1]
                ci_contains_delta = ci[0] - 1e-12 <= delta <= ci[1] + 1e-12
                bounds_ok = (
                    0.0 <= baseline <= 1.0
                    and 0.0 <= level <= 1.0
                    and -1.0 <= ci[0] < 1.0
                    and -1.0 < ci[1] <= 1.0
                )
                ok = ci_ordered and ci_contains_delta and bounds_ok and diff <= tol + 1e-12
                record = {
                    "endpoint_id": endpoint["id"],
                    "arm_id": arm["id"],
                    "metric": metric,
                    "baseline": baseline,
                    "level": level,
                    "reported_delta": delta,
                    "delta_from_rounded_levels": round(recomputed, 8),
                    "difference": round(diff, 8),
                    "tolerance": tol,
                    "ci": ci,
                    "ci_ordered": ci_ordered,
                    "ci_contains_delta": ci_contains_delta,
                    "bounds_ok": bounds_ok,
                    "ok": ok,
                }
                checks.append(record)
                if not ok:
                    failures.append(record)
    return checks, failures


def check_lvef_json(source: dict, repo_root: Path) -> tuple[list[dict], list[dict]]:
    checks, failures = [], []

    def add(name: str, expected, actual, ok: bool, endpoint_id: str, arm_id: str = "baseline"):
        record = {
            "endpoint_id": endpoint_id,
            "arm_id": arm_id,
            "field": name,
            "expected_from_source_numbers": expected,
            "json_rounded": actual,
            "ok": ok,
        }
        checks.append(record)
        if not ok:
            failures.append(record)

    for endpoint_id, (rel_path, threshold) in LVEF_FILES.items():
        endpoint = next(e for e in source["endpoints"] if e["id"] == endpoint_id)
        path = repo_root / rel_path
        if not path.exists():
            record = {
                "endpoint_id": endpoint_id,
                "arm_id": "file",
                "field": rel_path,
                "expected_from_source_numbers": "file exists",
                "json_rounded": "missing",
                "ok": False,
            }
            checks.append(record)
            failures.append(record)
            continue
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        level_dec = endpoint["display"]["level_decimals"]
        delta_dec = endpoint["display"]["delta_decimals"]

        add("threshold", threshold, data.get("threshold"), data.get("threshold") == threshold, endpoint_id, "meta")
        counts = data["counts"]["test"]
        add("counts.test.n", endpoint["n_test"], counts["n"], counts["n"] == endpoint["n_test"], endpoint_id, "counts")
        add(
            "counts.test.positives",
            endpoint["positives"],
            counts["positives"],
            counts["positives"] == endpoint["positives"],
            endpoint_id,
            "counts",
        )
        add(
            "counts.test.prevalence",
            endpoint["prevalence"],
            counts["prevalence"],
            abs(counts["prevalence"] - endpoint["prevalence"]) <= 5e-5,
            endpoint_id,
            "counts",
        )
        for metric in METRICS:
            actual_base = round(data["view"]["test"][metric], level_dec)
            add(f"view.test.{metric}", endpoint["baseline"][metric], actual_base, actual_base == endpoint["baseline"][metric], endpoint_id, "view")

        for arm in endpoint["arms"]:
            arm_id = arm["id"]
            data_arm = data[arm_id]
            for metric in METRICS:
                actual_level = round(data_arm["test"][metric], level_dec)
                add(
                    f"{arm_id}.test.{metric}",
                    arm[metric],
                    actual_level,
                    actual_level == arm[metric],
                    endpoint_id,
                    arm_id,
                )
                paired = data_arm["paired_test_vs_view"][metric]
                actual_delta = round(paired["delta"], delta_dec)
                add(
                    f"{arm_id}.paired_test_vs_view.{metric}.delta",
                    arm[f"{metric}_delta"],
                    actual_delta,
                    actual_delta == arm[f"{metric}_delta"],
                    endpoint_id,
                    arm_id,
                )
                for idx, bound_name in enumerate(("ci_low", "ci_high")):
                    actual_ci = round(paired["ci"][idx], delta_dec)
                    expected_ci = arm[f"{metric}_ci"][idx]
                    add(
                        f"{arm_id}.paired_test_vs_view.{metric}.{bound_name}",
                        expected_ci,
                        actual_ci,
                        actual_ci == expected_ci,
                        endpoint_id,
                        arm_id,
                    )
    return checks, failures


def check_provisional_sync(source: dict, repo_root: Path) -> tuple[list[dict], list[dict]]:
    """Keep LVEF review_status consistent with which JSON is on disk."""
    checks, failures = [], []
    for endpoint_id, (rel_path, _threshold) in LVEF_FILES.items():
        endpoint = next(e for e in source["endpoints"] if e["id"] == endpoint_id)
        path = repo_root / rel_path
        if not path.exists():
            continue  # reported by check_lvef_json
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        is_v2 = str(data.get("evaluation_version", "")).startswith("2-")
        flagged = is_provisional(endpoint)
        ok = (flagged and not is_v2) or (not flagged and is_v2)
        record = {
            "endpoint_id": endpoint_id,
            "json_is_v2": is_v2,
            "review_status": endpoint.get("review_status"),
            "flagged_provisional": flagged,
            "ok": ok,
        }
        checks.append(record)
        if not ok:
            failures.append(record)
    return checks, failures


def _provisional_banner(endpoint: dict) -> list[str]:
    if not is_provisional(endpoint):
        return []
    return [
        f"> **Review status: {REVIEW_BADGE} (provisional).**",
        ">",
        "> CIs below are copied from the legacy 2026-12-21 evaluation (CV scaler fitted before fold "
        "split; presence-only bootstrap). Await v2 rerun before citing them as confirmed; see "
        "`lvef/README.md` and `COLLAB.md` section 7 for the rerun command and decision rule.",
        "",
    ]


def check_text(repo_root: Path, manifest: dict) -> tuple[list[dict], list[dict]]:
    stale_hits, required_missing = [], []
    for rel_path in manifest["scan_files"]:
        path = repo_root / rel_path
        if not path.exists():
            stale_hits.append({"file": rel_path, "pattern_id": "file_missing", "line": None, "text": "file not found"})
            continue
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for pattern in manifest["stale_patterns"]:
            for match in re.finditer(pattern["regex"], text):
                line_no = text.count("\n", 0, match.start()) + 1
                stale_hits.append(
                    {
                        "file": rel_path,
                        "pattern_id": pattern["id"],
                        "line": line_no,
                        "text": lines[line_no - 1].strip()[:240],
                        "canonical": pattern["canonical"],
                        "reason": pattern["reason"],
                    }
                )
    for requirement in manifest["required_strings"]:
        rel_path = requirement["file"]
        path = repo_root / rel_path
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        for required in requirement["strings"]:
            if required not in text:
                required_missing.append({"file": rel_path, "missing_string": required})
    return stale_hits, required_missing


def render_canonical_markdown(
    source: dict, manifest: dict, arithmetic_checks: list[dict], arithmetic_failures: list[dict],
    lvef_checks: list[dict], lvef_failures: list[dict], stale_hits: list[dict], required_missing: list[dict],
    prov_checks: list[dict] | None = None, prov_failures: list[dict] | None = None,
) -> str:
    prov_checks = prov_checks or []
    prov_failures = prov_failures or []
    lines = [
        "# A4 \u2014 Canonical numbers and consistency audit",
        "",
        "> **Generated by `readability/audit_a4.py`.** Do not hand-edit; edit "
        "`readability/source_numbers.json` or `readability/audit_manifest.json` and re-run.",
        ">",
        "> **[on file]** = copied from an existing repository result; not re-run. "
        "**[derived]** = computed by the A2/A3 scripts (SE, MDE, AP lift, headroom).",
        ">",
        f"> **Canonical source of truth:** `{manifest['canonical_source']}`. Its caption states "
        "that differences are computed before rounding, so the printed paired delta and its CI "
        "are canonical even when subtracting two printed levels gives a value 0.001 away.",
        "",
        "## 1. Primary endpoints [on file]",
        "",
    ]
    primary = [e for e in source["endpoints"] if e["tier"] == "primary"]
    for endpoint in sorted(primary, key=lambda e: e["order"]):
        if endpoint["events"] is not None:
            sample = (
                f"{endpoint['n_test']:,} {endpoint['unit']} "
                f"({endpoint['events']} events; event fraction {endpoint['prevalence']:.3f})"
            )
        else:
            sample = (
                f"{endpoint['n_test']:,} {endpoint['unit']} "
                f"({endpoint['positives']} positive / {endpoint['negatives']} negative; "
                f"prevalence {endpoint['prevalence']:.3f})"
            )
        level_dec = endpoint["display"]["level_decimals"]
        delta_dec = endpoint["display"]["delta_decimals"]
        lines += [f"### {endpoint['order']}. {endpoint['label']}", ""]
        lines += _provisional_banner(endpoint)
        lines += [
            f"- **Test sample:** {sample}.",
            f"- **Baseline:** {endpoint['comparator_label']} \u2014 AP "
            f"{fmt_plain(endpoint['baseline']['ap'], level_dec)}, AUROC "
            f"{fmt_plain(endpoint['baseline']['auroc'], level_dec)}.",
            f"- **Source:** `{endpoint['source']['primary_file']}` \u2014 "
            f"{endpoint['source']['primary_location']}.",
            "",
            "| Arm | AP | \u0394AP [95% CI] | AUROC | \u0394AUROC [95% CI] |",
            "|---|---:|---|---:|---|",
        ]
        for arm in endpoint["arms"]:
            lines.append(
                f"| {arm['label']} "
                f"| {fmt_plain(arm['ap'], level_dec)} "
                f"| {fmt_signed(arm['ap_delta'], delta_dec)} {fmt_ci(arm['ap_ci'], delta_dec)} "
                f"| {fmt_plain(arm['auroc'], level_dec)} "
                f"| {fmt_signed(arm['auroc_delta'], delta_dec)} {fmt_ci(arm['auroc_ci'], delta_dec)} |"
            )
        notes = [arm["note"] for arm in endpoint["arms"] if arm.get("note")]
        if notes:
            lines += ["", "Notes: " + " ".join(notes)]
        lines.append("")

    lines += [
        "## 2. Sensitivity endpoints [on file]",
        "",
        "These are registered for completeness and for the A2/A3 sensitivity tables; they are not "
        "part of the five-endpoint readability ladder in A1.",
        "",
    ]
    for endpoint in sorted(
        [e for e in source["endpoints"] if e["tier"] == "sensitivity"], key=lambda e: e["order"]
    ):
        if endpoint["events"] is not None:
            sample = (
                f"{endpoint['n_test']:,} {endpoint['unit']} "
                f"({endpoint['events']} events; event fraction {endpoint['prevalence']:.3f})"
            )
        else:
            sample = (
                f"{endpoint['n_test']:,} {endpoint['unit']} "
                f"({endpoint['positives']} positive / {endpoint['negatives']} negative; "
                f"prevalence {endpoint['prevalence']:.3f})"
            )
        level_dec = endpoint["display"]["level_decimals"]
        delta_dec = endpoint["display"]["delta_decimals"]
        lines += [f"### {endpoint['label']}", ""]
        lines += _provisional_banner(endpoint)
        lines += [
            f"- **Test sample:** {sample}.",
            f"- **Baseline:** {endpoint['comparator_label']} \u2014 AP "
            f"{fmt_plain(endpoint['baseline']['ap'], level_dec)}, AUROC "
            f"{fmt_plain(endpoint['baseline']['auroc'], level_dec)}.",
            f"- **Source:** `{endpoint['source']['primary_file']}` \u2014 "
            f"{endpoint['source']['primary_location']}.",
            "",
            "| Arm | AP | \u0394AP [95% CI] | AUROC | \u0394AUROC [95% CI] |",
            "|---|---:|---|---:|---|",
        ]
        for arm in endpoint["arms"]:
            lines.append(
                f"| {arm['label']} "
                f"| {fmt_plain(arm['ap'], level_dec)} "
                f"| {fmt_signed(arm['ap_delta'], delta_dec)} {fmt_ci(arm['ap_ci'], delta_dec)} "
                f"| {fmt_plain(arm['auroc'], level_dec)} "
                f"| {fmt_signed(arm['auroc_delta'], delta_dec)} {fmt_ci(arm['auroc_ci'], delta_dec)} |"
            )
        notes = [arm["note"] for arm in endpoint["arms"] if arm.get("note")]
        if notes:
            lines += ["", "Notes: " + " ".join(notes)]
        lines.append("")

    lines += [
        f"## 3. Corrections applied on {manifest['corrected_on']}",
        "",
        "These are the only legacy discrepancies found in the documents scanned by A4. "
        "The old values are kept here as a record; they must not appear in the manuscript, "
        "report, slides, or collaboration docs.",
        "",
    ]
    for idx, item in enumerate(manifest["corrections"], start=1):
        lines += [
            f"{idx}. **`{item['file']}` \u2014 {item['location']}**",
            f"   - Before: {item['before']}",
            f"   - After: {item['after']}",
            f"   - Why: {item['reason']}",
        ]
    lines += ["", "## 4. Rounding behavior that is not an error", ""]
    for note in manifest["rounding_notes"]:
        lines.append(f"- {note['note']}")

    arithmetic_ok = len(arithmetic_checks) - len(arithmetic_failures)
    lvef_ok = len(lvef_checks) - len(lvef_failures)
    required_total = sum(len(r["strings"]) for r in manifest["required_strings"])
    required_present = required_total - len(required_missing)

    lines += [
        "",
        "## 5. Automated checks",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Registry arithmetic: delta in CI, CI ordered, delta vs rounded levels within tolerance "
        f"| {arithmetic_ok}/{len(arithmetic_checks)} passed |",
        f"| LVEF aggregate JSON cross-check (levels, deltas, CIs, counts) "
        f"| {lvef_ok}/{len(lvef_checks)} passed |",
        f"| Stale-string scan across {len(manifest['scan_files'])} documents "
        f"| {len(stale_hits)} hit(s) |",
        f"| Required canonical strings present | {required_present}/{required_total} present |",
        f"| LVEF review_status synced with on-disk JSON version | {len(prov_checks) - len(prov_failures)}/{len(prov_checks)} passed |",
        "",
    ]
    prov_endpoints = [e["id"] for e in source["endpoints"] if is_provisional(e)]
    lines += [
        f"**Endpoints currently marked {REVIEW_BADGE}:** "
        + (", ".join(f"`{x}`" for x in prov_endpoints) if prov_endpoints else "none"),
        "",
    ]
    all_ok = (
        not arithmetic_failures and not lvef_failures and not stale_hits
        and not required_missing and not prov_failures
    )
    lines.append(f"**Overall status: {'PASS' if all_ok else 'FAIL'}.**")
    if stale_hits:
        lines += ["", "Stale hits:", ""]
        for hit in stale_hits:
            lines.append(f"- `{hit['file']}:{hit['line']}` [{hit['pattern_id']}] {hit['text']}")
    if required_missing:
        lines += ["", "Missing required strings:", ""]
        for miss in required_missing:
            lines.append(f"- `{miss['file']}`: `{miss['missing_string']}`")
    if arithmetic_failures:
        lines += ["", "Arithmetic failures:", ""]
        for fail in arithmetic_failures:
            lines.append(f"- {fail['endpoint_id']} / {fail['arm_id']} / {fail['metric']}: {fail}")
    if lvef_failures:
        lines += ["", "LVEF JSON failures:", ""]
        for fail in lvef_failures:
            lines.append(f"- {fail['endpoint_id']} / {fail['arm_id']} / {fail['field']}: {fail}")

    lines += [
        "",
        "## 6. Reproduce",
        "",
        "```sh",
        "python3 -B readability/derive_metrics.py",
        "python3 -B readability/audit_a4.py",
        "python3 -B -m unittest discover -s readability -p 'test_*.py'",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--manifest", type=Path, default=HERE / "audit_manifest.json")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    source = load_source_numbers(args.source)
    with args.manifest.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    arithmetic_checks, arithmetic_failures = check_arithmetic(source)
    lvef_checks, lvef_failures = check_lvef_json(source, args.repo_root)
    stale_hits, required_missing = check_text(args.repo_root, manifest)
    prov_checks, prov_failures = check_provisional_sync(source, args.repo_root)

    ok = (
        not arithmetic_failures and not lvef_failures and not stale_hits
        and not required_missing and not prov_failures
    )
    report = {
        "analysis": "A4",
        "ok": ok,
        "canonical_anchor": manifest["canonical_source"],
        "registry_date": manifest["corrected_on"],
        "provisional_endpoints": [e["id"] for e in source["endpoints"] if is_provisional(e)],
        "summary": {
            "arithmetic_checks": len(arithmetic_checks),
            "arithmetic_failures": len(arithmetic_failures),
            "lvef_json_checks": len(lvef_checks),
            "lvef_json_failures": len(lvef_failures),
            "stale_hits": len(stale_hits),
            "required_strings_total": sum(len(r["strings"]) for r in manifest["required_strings"]),
            "required_strings_missing": len(required_missing),
            "provisional_sync_checks": len(prov_checks),
            "provisional_sync_failures": len(prov_failures),
        },
        "arithmetic_failures": arithmetic_failures,
        "lvef_json_failures": lvef_failures,
        "stale_hits": stale_hits,
        "required_missing": required_missing,
        "provisional_sync_failures": prov_failures,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_dump(args.out_dir / "audit_report.json", report)
    markdown = render_canonical_markdown(
        source,
        manifest,
        arithmetic_checks,
        arithmetic_failures,
        lvef_checks,
        lvef_failures,
        stale_hits,
        required_missing,
        prov_checks,
        prov_failures,
    )
    (args.out_dir / "canonical_numbers.md").write_text(markdown, encoding="utf-8")

    print(
        f"A4 audit: arithmetic {len(arithmetic_checks) - len(arithmetic_failures)}/"
        f"{len(arithmetic_checks)}, LVEF JSON {len(lvef_checks) - len(lvef_failures)}/"
        f"{len(lvef_checks)}, stale hits {len(stale_hits)}, "
        f"missing required strings {len(required_missing)}, provisional sync failures "
        f"{len(prov_failures)} -> {'PASS' if ok else 'FAIL'}"
    )
    if not ok:
        for hit in stale_hits:
            print(f"  stale: {hit['file']}:{hit['line']} [{hit['pattern_id']}] {hit['text']}")
        for miss in required_missing:
            print(f"  missing: {miss['file']} :: {miss['missing_string']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
