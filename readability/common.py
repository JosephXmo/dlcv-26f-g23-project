#!/usr/bin/env python3
"""Shared helpers for the zero-new-data readability analyses (A1-A4).

Only the Python standard library is required here. The numbers come from
``readability/source_numbers.json``, which is a hand-audited registry of
on-file aggregate values; this module never reads patient-level data.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SOURCE_PATH = HERE / "source_numbers.json"
RESULTS_DIR = HERE / "results"

# Two-sided alpha = 0.05 and power = 0.80 (normal approximation).
Z_ALPHA = 1.959963984540054
Z_BETA = 0.8416212335729143


def load_source_numbers(path: Path | None = None) -> dict:
    """Load the canonical on-file aggregate numbers."""
    path = Path(path) if path is not None else SOURCE_PATH
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def primary_endpoints(source: dict) -> list[dict]:
    return [e for e in source["endpoints"] if e["tier"] == "primary"]


def sensitivity_endpoints(source: dict) -> list[dict]:
    return [e for e in source["endpoints"] if e["tier"] == "sensitivity"]


def endpoint_by_id(source: dict, endpoint_id: str) -> dict:
    for endpoint in source["endpoints"]:
        if endpoint["id"] == endpoint_id:
            return endpoint
    raise KeyError(endpoint_id)


def ci_excludes_zero(ci: list[float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


REVIEW_STATUS_UNDER_REVIEW = "on_file_ci_validity_under_review"
REVIEW_BADGE = "on-file, CI validity under review"


def is_provisional(endpoint: dict) -> bool:
    """True when an endpoint's on-file CIs are under methodological review."""
    return endpoint.get("review_status") == REVIEW_STATUS_UNDER_REVIEW


def label_with_flag(endpoint: dict) -> str:
    """Endpoint label with a dagger for provisional rows."""
    return f"{endpoint['label']}\u2020" if is_provisional(endpoint) else endpoint["label"]


def fmt_plain(value: float, decimals: int = 3) -> str:
    """Unsigned fixed-point value with a Unicode minus for negatives."""
    text = f"{value:.{decimals}f}"
    return text.replace("-", "\u2212")


def _adaptive_decimals(value: float, decimals: int) -> int:
    """Show extra precision only when rounding would erase a nonzero bound."""
    if value != 0 and abs(value) < 0.5 * 10 ** (-decimals):
        return max(decimals, 5)
    return decimals


def fmt_signed(value: float, decimals: int = 3, plus: bool = True) -> str:
    """Signed fixed-point value, e.g. ``+0.328`` or ``−0.005``."""
    places = _adaptive_decimals(value, decimals)
    text = f"{value:+.{places}f}"
    text = text.replace("-", "\u2212")
    if not plus and text.startswith("+"):
        text = text[1:]
    return text


def fmt_ci(ci: list[float], decimals: int = 3, signed: bool = True) -> str:
    lo = fmt_signed(ci[0], decimals) if signed else fmt_plain(ci[0], decimals)
    hi = fmt_signed(ci[1], decimals) if signed else fmt_plain(ci[1], decimals)
    return f"[{lo}, {hi}]"


def fmt_pct(value: float, decimals: int = 1) -> str:
    text = f"{100 * value:+.{decimals}f}%"
    return text.replace("-", "\u2212")


def json_dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
