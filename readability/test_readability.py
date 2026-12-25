#!/usr/bin/env python3
"""Unit tests for the zero-new-data readability analyses (standard library only).

Run from the repository root:
    python3 -B -m unittest discover -s readability -p 'test_*.py'
"""

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import audit_a4
import derive_metrics
import common


class TestRegistryAndAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = common.load_source_numbers()
        with (common.HERE / "audit_manifest.json").open(encoding="utf-8") as handle:
            cls.manifest = json.load(handle)

    def test_primary_endpoints_are_five(self) -> None:
        primary = common.primary_endpoints(self.source)
        self.assertEqual(len(primary), 5)
        self.assertEqual([e["order"] for e in primary], [1, 2, 3, 4, 5])

    def test_arithmetic_consistency(self) -> None:
        checks, failures = audit_a4.check_arithmetic(self.source)
        self.assertEqual(len(checks), 40)
        self.assertEqual(failures, [], f"arithmetic failures: {failures}")

    def test_lvef_json_matches_registry(self) -> None:
        checks, failures = audit_a4.check_lvef_json(self.source, common.REPO_ROOT)
        self.assertGreater(len(checks), 40)
        self.assertEqual(failures, [], f"LVEF JSON failures: {failures}")

    def test_documents_have_no_stale_strings_or_missing_canonical(self) -> None:
        stale, missing = audit_a4.check_text(common.REPO_ROOT, self.manifest)
        self.assertEqual(stale, [], f"stale strings: {stale}")
        self.assertEqual(missing, [], f"missing required strings: {missing}")

    def test_zero_884_is_not_in_scanned_documents(self) -> None:
        # Guard against a false PASS if scan_files were accidentally emptied.
        self.assertIn("REPORT.md", self.manifest["scan_files"])
        self.assertIn("COLLAB.md", self.manifest["scan_files"])
        report_text = (common.REPO_ROOT / "REPORT.md").read_text(encoding="utf-8")
        self.assertNotIn("0.884", report_text)
        self.assertIn("0.883", report_text)

    def test_lvef_endpoints_carry_provisional_review_status(self) -> None:
        provisional_ids = {
            e["id"] for e in self.source["endpoints"] if common.is_provisional(e)
        }
        self.assertEqual(provisional_ids, {"lvef_le40", "lvef_le50"})
        for e in common.primary_endpoints(self.source):
            if e["id"] != "lvef_le40":
                self.assertNotIn("review_status", e)

    def test_provisional_sync_with_on_disk_json(self) -> None:
        checks, failures = audit_a4.check_provisional_sync(self.source, common.REPO_ROOT)
        self.assertEqual(len(checks), 2)
        self.assertEqual(failures, [])

        unflagged = copy.deepcopy(self.source)
        for e in unflagged["endpoints"]:
            e.pop("review_status", None)
        _checks, mismatches = audit_a4.check_provisional_sync(unflagged, common.REPO_ROOT)
        self.assertEqual({f["endpoint_id"] for f in mismatches}, {"lvef_le40", "lvef_le50"})

    def test_derived_tables_label_lvef_provisional(self) -> None:
        mde_rows = derive_metrics.build_mde_rows(self.source)
        hr_rows = derive_metrics.build_headroom_rows(self.source)
        for row in mde_rows + hr_rows:
            if row["endpoint_id"].startswith("lvef_"):
                self.assertTrue(row["provisional"])
                self.assertEqual(row["review_status"], "on_file_ci_validity_under_review")
            else:
                self.assertFalse(row["provisional"])

        mde_md = derive_metrics.render_mde_markdown(
            self.source, mde_rows, derive_metrics.build_extrapolation(self.source)
        )
        hr_md = derive_metrics.render_headroom_markdown(self.source, hr_rows)
        mde_lvef_lines = [l for l in mde_md.splitlines() if l.startswith("|") and "LVEF" in l]
        self.assertEqual(len(mde_lvef_lines), 16)
        for line in mde_lvef_lines:
            self.assertIn("on-file, CI validity under review", line)
        hr_lvef_lines = [l for l in hr_md.splitlines() if l.startswith("|") and "LVEF" in l]
        self.assertEqual(len(hr_lvef_lines), 16)
        for line in hr_lvef_lines:
            self.assertIn("on-file, CI validity under review", line)
        self.assertNotIn("All 24 paired intervals", mde_md)

    def test_encoder_ap_range_uses_ap_lower_bound_not_auroc(self) -> None:
        edema = next(e for e in self.source["endpoints"] if e["id"] == "pulmonary_edema")
        effusion = next(e for e in self.source["endpoints"] if e["id"] == "pleural_effusion")
        aps = [a["ap"] for e in (edema, effusion) for a in e["arms"]]
        aurocs = [a["auroc"] for e in (edema, effusion) for a in e["arms"]]
        self.assertEqual((min(aps), max(aps)), (0.794, 0.916))
        self.assertEqual(min(aurocs), 0.789)  # 0.789 is effusion AUROC, never AP
        collab = (common.REPO_ROOT / "COLLAB.md").read_text(encoding="utf-8")
        self.assertIn("four encoders 0.794–0.916", collab)
        self.assertIn("AP 在 0.794–0.916", collab)
        self.assertNotIn("0.789–0.916", collab)
        # Stale scan must reject reintroducing the AUROC-based AP range.
        stale_re = [p for p in self.manifest["stale_patterns"]
                    if p["id"] == "encoder_ap_range_auroc_lower_bound"]
        self.assertEqual(len(stale_re), 1)

    def test_hf_auroc_prose_says_crosses_zero_everywhere(self) -> None:
        hr_md = derive_metrics.render_headroom_markdown(
            self.source, derive_metrics.build_headroom_rows(self.source)
        )
        hf_line = next(l for l in hr_md.splitlines() if "HF global embedding is descriptive only" in l)
        self.assertIn("crosses zero", hf_line)
        self.assertNotIn("excluding zero", hf_line)
        note = self.manifest["rounding_notes"][1]["note"]
        self.assertIn("crosses (includes) zero", note)
        self.assertNotIn("because the interval excludes zero", note)
        mde_rows = derive_metrics.build_mde_rows(self.source)
        hf_global = next(r for r in mde_rows if r["endpoint_id"] == "hf_readmission_30d"
                         and r["arm_id"] == "nih_global_added" and r["metric"] == "auroc")
        self.assertFalse(hf_global["ci_excludes_zero"])

    def test_manuscript_tex_carries_provisional_lvef_notice(self) -> None:
        tex = (common.REPO_ROOT / "manuscript.tex").read_text(encoding="utf-8")
        self.assertIn("provisional (on-file, CI validity under review)", tex)
        self.assertIn("must not be submitted directly", tex)
        self.assertNotIn("every 95\\% CI excluded zero.", tex)
        self.assertNotIn("every 95\\% CI excluded zero)", tex)


class TestDerivedMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = common.load_source_numbers()

    def test_mde_formula_on_ward_ap(self) -> None:
        derived = derive_metrics.mde_from_ci([-0.075, 0.056])
        self.assertAlmostEqual(derived["ci_width"], 0.131, places=12)
        self.assertAlmostEqual(derived["se"], 0.131 / (2 * common.Z_ALPHA), places=12)
        expected_mde = (common.Z_ALPHA + common.Z_BETA) * derived["se"]
        self.assertAlmostEqual(derived["mde80"], expected_mde, places=12)
        self.assertAlmostEqual(derived["mde80"], 0.0936, places=3)

    def test_mde_rows_cover_all_arms(self) -> None:
        rows = derive_metrics.build_mde_rows(self.source)
        self.assertEqual(len(rows), 40)
        primary = [r for r in rows if r["tier"] == "primary"]
        self.assertEqual(len(primary), 30)
        for row in rows:
            self.assertGreater(row["mde80"], 0.0)
            self.assertGreaterEqual(row["observed_over_mde80"], 0.0)
            self.assertAlmostEqual(
                row["observed_over_mde80"],
                abs(row["delta"]) / row["mde80"],
                places=12,
            )
            self.assertEqual(row["ci_excludes_zero"], common.ci_excludes_zero(row["ci"]))

    def test_ward_extrapolation_is_monotone(self) -> None:
        extrap = derive_metrics.build_extrapolation(self.source)
        for metric in ("ap", "auroc"):
            targets = extrap["metrics"][metric]["targets"]
            self.assertEqual([t["target_delta"] for t in targets], [0.05, 0.03])
            self.assertGreater(targets[0]["events_required"], 26)
            self.assertGreater(targets[1]["events_required"], targets[0]["events_required"])
            self.assertGreater(
                targets[1]["admissions_required"], targets[0]["admissions_required"]
            )

    def test_headroom_rows(self) -> None:
        rows = derive_metrics.build_headroom_rows(self.source)
        self.assertEqual(len(rows), 40)
        for row in rows:
            expected = row["delta"] / (1.0 - row["baseline"])
            self.assertAlmostEqual(row["headroom_closed"], expected, places=12)
            if row["metric"] == "ap":
                self.assertAlmostEqual(
                    row["ap_lift"], row["arm_value"] / row["prevalence"], places=12
                )
                self.assertAlmostEqual(
                    row["baseline_ap_lift"],
                    row["baseline"] / row["prevalence"],
                    places=12,
                )
            else:
                self.assertIsNone(row["ap_lift"])

    def test_committed_tables_match_recomputation(self) -> None:
        mde_path = common.RESULTS_DIR / "mde_table.json"
        headroom_path = common.RESULTS_DIR / "headroom_table.json"
        self.assertTrue(mde_path.exists(), "run derive_metrics.py first")
        self.assertTrue(headroom_path.exists(), "run derive_metrics.py first")
        mde_payload = json.loads(mde_path.read_text(encoding="utf-8"))
        headroom_payload = json.loads(headroom_path.read_text(encoding="utf-8"))
        self.assertEqual(mde_payload["rows"], derive_metrics.build_mde_rows(self.source))
        self.assertEqual(
            mde_payload["ward_48h_extrapolation"],
            derive_metrics.build_extrapolation(self.source),
        )
        self.assertEqual(
            headroom_payload["rows"], derive_metrics.build_headroom_rows(self.source)
        )

    def test_committed_results_exist(self) -> None:
        for name in (
            "mde_table.md",
            "headroom_table.md",
            "canonical_numbers.md",
            "audit_report.json",
            "figure_readability_ladder.png",
            "figure_readability_ladder.pdf",
            "figure_readability_ladder_plotdata.csv",
        ):
            self.assertTrue((common.RESULTS_DIR / name).exists(), name)
        audit = json.loads((common.RESULTS_DIR / "audit_report.json").read_text(encoding="utf-8"))
        self.assertTrue(audit["ok"])


@unittest.skipUnless(
    importlib.util.find_spec("matplotlib") is not None,
    "matplotlib is optional and only needed for A1 regeneration",
)
class TestFigureA1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = common.load_source_numbers()

    def test_plot_rows_cover_15_arms_times_two_metrics(self) -> None:
        import make_figure_a1

        rows = make_figure_a1.build_plot_rows(self.source)
        self.assertEqual(len(rows), 30)
        keys = {(r["endpoint_id"], r["arm_id"], r["metric"]) for r in rows}
        self.assertEqual(len(keys), 30)
        for row in rows:
            self.assertLessEqual(row["ci_low"], row["delta"])
            self.assertLessEqual(row["delta"], row["ci_high"])
            self.assertEqual(row["provisional"], row["endpoint_id"] == "lvef_le40")
            if row["provisional"]:
                self.assertEqual(row["review_status"], "on-file, CI validity under review")

    def test_style_mapping(self) -> None:
        import make_figure_a1

        self.assertEqual(make_figure_a1.style_key("two_scores", "ward_48h"), "scores")
        self.assertEqual(make_figure_a1.style_key("nih_global_added", "hf_readmission_30d"), "nih")
        self.assertEqual(make_figure_a1.style_key("deit", "pulmonary_edema"), "deit")

    def test_figure_regenerates_to_temp_dir(self) -> None:
        import make_figure_a1

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            make_figure_a1.make_figure(self.source, out)
            self.assertGreater((out / "figure_readability_ladder.png").stat().st_size, 10_000)
            self.assertGreater((out / "figure_readability_ladder.pdf").stat().st_size, 1_000)
            self.assertEqual(
                len((out / "figure_readability_ladder_plotdata.csv").read_text().splitlines()),
                31,
            )


if __name__ == "__main__":
    unittest.main()
