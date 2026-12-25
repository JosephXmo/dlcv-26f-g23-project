"""Unit tests for report packaging contracts, team.tex rules, and presentation sync."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

COURSE_DIR = Path(__file__).resolve().parent
ROOT = COURSE_DIR.parent
for entry in (COURSE_DIR, ROOT / 'readability'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import package  # noqa: E402
import plot_report_figures as prf  # noqa: E402


def _mmss_to_seconds(text: str) -> int:
    minutes, seconds = text.split(':')
    return int(minutes) * 60 + int(seconds)


class PackageContractTests(unittest.TestCase):
    def test_core_excludes_unreproducible_pngs_and_includes_tracked_figure(self):
        self.assertNotIn('outputs/cxr-route1-violin.png', package.CORE)
        self.assertNotIn('outputs/ward-probes-by-risk.png', package.CORE)
        for required in (
            'readability/plot_report_figures.py',
            'readability/source_numbers.json',
            'readability/results/figure_finding_contrast.pdf',
            'course/reproduce.py',
            'course/reproduce_extensions.py',
            'course/additional-data.tex',
        ):
            self.assertIn(required, package.CORE)
            self.assertTrue((ROOT / required).is_file(), f'{required} must exist on disk')

    def test_every_non_generated_core_file_is_ordinary_and_present(self):
        missing = [
            name
            for name in package.CORE
            if name not in package.GENERATED_HINTS
            and not (ROOT / name).is_file()
        ]
        self.assertEqual(missing, [])

    def test_collect_sources_reports_all_missing_in_fake_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                package.collect_sources(root=Path(tmp))
        message = str(ctx.exception)
        self.assertIn(f'Missing {len(package.CORE)} required source file(s)', message)

    def test_pagination_labels_exist_and_parser_reads_aux(self):
        tex = (COURSE_DIR / 'report.tex').read_text(encoding='utf-8')
        self.assertIn(r'\label{sec:individual-contributions}', tex)
        self.assertIn(r'\label{sec:references-start}', tex)
        with tempfile.TemporaryDirectory() as tmp:
            aux = Path(tmp) / 'report.aux'
            aux.write_text(
                '\\newlabel{sec:individual-contributions}{{}{5}{Individual Contributions}{section*.4}{}}\n'
                '\\newlabel{sec:references-start}{{}{6}{}{section*.4}{}}\n',
                encoding='utf-8',
            )
            self.assertEqual(package.body_and_reference_pages(aux), (5, 6))


class TeamValidationTests(unittest.TestCase):
    def test_example_template_is_rejected(self):
        content = (COURSE_DIR / 'team.example.tex').read_text(encoding='utf-8')
        self.assertIsNotNone(package.team_text_problem(content))

    def test_placeholder_phrases_and_brackets_are_rejected(self):
        base = '\\item Name A: work\n\\item Name B: work\n\\item Name C: work\n'
        self.assertIsNone(package.team_text_problem(base))
        for bad_line in (
            '\\item [Member 1 full name]: work',
            '\\item Name C to be confirmed: work',
            '\\item Third name [confirm spelling]: work',
            '\\item Replace with real tasks: work',
            ' % comment\n\\item TBD: work',
        ):
            self.assertIsNotNone(package.team_text_problem(base + bad_line), bad_line)
        self.assertIsNotNone(package.team_text_problem('\\item Only one item: work'))


class ReportLayoutTests(unittest.TestCase):
    def test_no_forced_breaks_in_body_and_single_clearpage_before_references(self):
        tex = (COURSE_DIR / 'report.tex').read_text(encoding='utf-8')
        self.assertNotIn('\\newpage', tex)
        self.assertEqual(tex.count('\\clearpage'), 1)
        self.assertIn('\\clearpage\n\\phantomsection\n\\label{sec:references-start}', tex)

    def test_old_missing_figures_removed_and_new_figure_referenced(self):
        tex = (COURSE_DIR / 'report.tex').read_text(encoding='utf-8')
        self.assertNotIn('cxr-route1-violin.png', tex)
        self.assertNotIn('ward-probes-by-risk.png', tex)
        self.assertNotIn('fig:strata', tex)
        self.assertIn('../readability/results/figure_finding_contrast.pdf', tex)
        self.assertIn('without laboratory inputs', tex)
        self.assertIn(r'\input{additional-data.tex}', tex)


class PresentationSyncTests(unittest.TestCase):
    def setUp(self):
        self.md = (COURSE_DIR / 'PRESENTATION.md').read_text(encoding='utf-8')
        self.slides = (COURSE_DIR / 'slides.tex').read_text(encoding='utf-8')

    def test_three_parts_continuous_total_260_seconds(self):
        pattern = re.compile(
            r'^## Part (\d+) — .*?\| (\d+:\d{2})–(\d+:\d{2}) \((\d+) s\)$',
            re.M,
        )
        parts = pattern.findall(self.md)
        self.assertEqual(len(parts), 3)
        expected_starts = [0, 85, 175]
        expected_ends = [85, 175, 260]
        for idx, (num, start, end, dur) in enumerate(parts):
            self.assertEqual(int(num), idx + 1)
            s_sec, e_sec, d_sec = _mmss_to_seconds(start), _mmss_to_seconds(end), int(dur)
            self.assertEqual(e_sec - s_sec, d_sec)
            self.assertEqual(s_sec, expected_starts[idx])
            self.assertEqual(e_sec, expected_ends[idx])
            if idx > 0:
                prev_end = _mmss_to_seconds(parts[idx - 1][2])
                self.assertEqual(s_sec, prev_end, 'parts must be contiguous with no overlap')

    def test_part_slide_blocks_match_slides_tex_and_no_fixed_names(self):
        md_slides = re.findall(
            r'^### Slide (\d+) \| (\d+:\d{2})–(\d+:\d{2}) \((\d+) s\)$',
            self.md,
            re.M,
        )
        tex_slides = re.findall(
            r'^% Part (\d+) \| Slide (\d+) \| (\d+:\d{2})--(\d+:\d{2}) \((\d+) s\)$',
            self.slides,
            re.M,
        )
        self.assertEqual(len(md_slides), 7)
        self.assertEqual(len(tex_slides), 7)
        for md_row, tex_row in zip(md_slides, tex_slides):
            slide_no, start, end, dur = md_row
            part_no, t_slide, t_start, t_end, t_dur = tex_row
            self.assertEqual((slide_no, start, end, dur), (t_slide, t_start, t_end, t_dur))
            expected_part = '1' if int(slide_no) <= 2 else ('2' if int(slide_no) <= 4 else '3')
            self.assertEqual(part_no, expected_part)
        for i in range(len(md_slides) - 1):
            self.assertEqual(md_slides[i][2], md_slides[i + 1][1])
        self.assertEqual(_mmss_to_seconds(md_slides[0][1]), 0)
        self.assertEqual(_mmss_to_seconds(md_slides[-1][2]), 260)
        self.assertEqual(self.slides.count('\\begin{frame}'), 7)
        self.assertNotIn('slide-additional.tex', self.slides)
        for person in ('Xiang Li', 'Jukie', 'Sibo Qiu'):
            self.assertNotIn(person, self.slides)
            self.assertNotIn(person, self.md)

    def test_claim_table_open_and_part_pace_natural(self):
        self.assertEqual(self.md.count('| To be claimed |'), 3)
        blocks = re.split(r'^## Part \d+ — ', self.md, flags=re.M)[1:]
        self.assertEqual(len(blocks), 3)
        rates = []
        for block in blocks:
            body = block.split('\n## ')[0]
            quotes = [line[2:].strip() for line in body.splitlines() if line.startswith('> ')]
            words = sum(len(q.split()) for q in quotes)
            times = re.search(r'\| (\d+:\d{2})–(\d+:\d{2})', block)
            dur = _mmss_to_seconds(times.group(2)) - _mmss_to_seconds(times.group(1))
            rates.append(words / dur * 60)
        for rate in rates:
            self.assertTrue(110.0 <= rate <= 130.0, f'unnatural speaking pace {rate:.1f} wpm')
        self.assertNotIn('No processed result confirmed here', self.md)
        self.assertIn('55 public Open-i', self.slides)
        for part_label in ('PART 1', 'PART 2', 'PART 3'):
            self.assertIn(part_label, self.slides)


class ReportFigureScriptTests(unittest.TestCase):
    def test_contrast_rows_use_canonical_values(self):
        source = json.loads((ROOT / 'readability/source_numbers.json').read_text(encoding='utf-8'))
        rows = prf.build_contrast_rows(source)
        self.assertEqual(len(rows), 10)
        edema_nih = [r for r in rows if r['endpoint_id'] == 'pulmonary_edema' and r['arm_id'] == 'nih'][0]
        self.assertEqual((edema_nih['value'], edema_nih['delta']), (0.856, 0.328))
        self.assertEqual((edema_nih['ci_low'], edema_nih['ci_high']), (0.255, 0.408))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            written = prf.make_contrast_figure(source, out)
            self.assertTrue(all(p.is_file() and p.stat().st_size > 0 for p in written))
            first_pdf = (out / 'figure_finding_contrast.pdf').read_bytes()
            prf.make_contrast_figure(source, out)
            self.assertEqual(first_pdf, (out / 'figure_finding_contrast.pdf').read_bytes())

    def test_extension_envelope_refuses_synthetic_without_flag(self):
        sys.path.insert(0, str(COURSE_DIR))
        import reproduce_extensions as ext  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'smoke.json'
            payload = {
                'schema_version': ext.SCHEMA_VERSION,
                'subcommand': 'smoke',
                'result_origin': 'synthetic_smoke',
                'results': {'encoder_pairwise': {'per_label': {}}},
            }
            out.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError):
                prf.load_extension_results(out, 'encoder_pairwise')
            results, is_synthetic = prf.load_extension_results(
                out, 'encoder_pairwise', allow_synthetic=True
            )
            self.assertTrue(is_synthetic)
            self.assertEqual(results, {'per_label': {}})

    def test_pairwise_and_strata_extractors_on_synthetic_payload(self):
        import reproduce  # noqa: E402
        import reproduce_extensions as ext  # noqa: E402

        d = reproduce.synthetic_data()
        pw = ext.encoder_pairwise(d, draws=32)
        rows = prf.build_pairwise_rows(pw)
        self.assertEqual(len(rows), 12)
        primary_rows = [r for r in rows if r['in_pre_specified_family']]
        self.assertEqual(len(primary_rows), 4)
        for r in rows:
            self.assertTrue(r['ci_low'] <= r['delta'] <= r['ci_high'])
            if r['in_pre_specified_family']:
                self.assertIsNotNone(r['holm_p_ap'])

        vs = ext.view_strata(d, draws=32, residualize_view=False, cross_view=False)
        srows = prf.build_view_strata_rows(vs)
        self.assertEqual(len(srows), 16)
        for r in srows:
            self.assertTrue(r['auroc_low'] <= r['auroc'] <= r['auroc_high'])


if __name__ == '__main__':
    unittest.main()
