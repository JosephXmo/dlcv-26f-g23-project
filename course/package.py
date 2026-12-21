import argparse
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'course'
OUT = ROOT / 'outputs' / 'course-submission'

CORE = (
    '.gitignore', '.python-version', 'README.md', 'REPORT.md', 'main.py', 'pyproject.toml', 'uv.lock',
    'cxr_warning/__init__.py', 'cxr_warning/__main__.py', 'cxr_warning/cohort.py',
    'cxr_warning/demo.py', 'cxr_warning/features.py', 'cxr_warning/metrics.py',
    'cxr_warning/repro/cxr.py', 'cxr_warning/repro/cxr_logistic.py',
    'cxr_warning/repro/ward_labs.py', 'cxr_warning/train.py',
    'tests/test_repro_cxr.py', 'tests/test_repro_cxr_logistic.py', 'tests/test_repro_ward_labs.py',
    'course/report.tex', 'course/package.py', 'course/team.example.tex',
    'course/reproduce.py', 'course/test_reproduce.py', 'course/extra_data.py',
    'course/additional-data.tex', 'outputs/course-extra-data/summary.json',
    'outputs/cxr-route1-violin.png', 'outputs/ward-probes-by-risk.png',
)


def source_file(relative):
    path = ROOT / relative
    if path.resolve() != path or not path.is_file():
        raise SystemExit(f'Expected an ordinary source file: {relative}')
    return path


def main():
    parser = argparse.ArgumentParser(description='Build the course report and code bundle locally; no presentation materials.')
    parser.add_argument('--final', action='store_true', help='Require the confirmed contribution section and experiment sources.')
    args = parser.parse_args()
    team = 'course/team.tex'
    sources = [(name, source_file(name)) for name in CORE]
    if (ROOT / team).exists():
        sources.append((team, source_file(team)))
    if args.final:
        if not (ROOT / team).is_file():
            parser.error('course/team.tex is required; start from course/team.example.tex')
        content = '\n'.join(line.split('%', 1)[0] for line in source_file(team).read_text(encoding='utf-8').splitlines())
        if not content.strip() or any(mark in content.casefold() for mark in ('replace me', 'verified name', 'tbd', 'pending confirmation')):
            parser.error('course/team.tex must contain real, confirmed contributions for every teammate')
    build = OUT / 'build'
    build.mkdir(parents=True, exist_ok=True)
    subprocess.run(['latexmk', '-silent', '-pdf', '-interaction=nonstopmode', '-halt-on-error',
                    f'-outdir={build}', 'report.tex'], cwd=SOURCE, check=True)
    log = (build / 'report.log').read_text(encoding='utf-8', errors='replace')
    if 'There were undefined references' in log or 'There were undefined citations' in log:
        raise SystemExit('Unresolved references in compiled report')
    pdf = (build / 'report.pdf').read_bytes()
    stage = 'final' if args.final else 'draft'
    report = OUT / f'group23-report-{stage}.pdf'
    archive = OUT / f'group23-report-and-code-{stage}.zip'
    report.write_bytes(pdf)
    manifest = []
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as bundle:
        for name, data in [(report.name, pdf), *[(f'source/{name}', path.read_bytes()) for name, path in sources]]:
            bundle.writestr(name, data)
            manifest.append(f'{hashlib.sha256(data).hexdigest()}  {name}')
        bundle.writestr('SHA256SUMS', '\n'.join(manifest) + '\n')
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None or len(bundle.namelist()) != len(manifest) + 1:
            raise SystemExit('Package verification failed')
    print(report)
    print(archive)


if __name__ == '__main__':
    main()
