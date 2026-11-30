# Copyright 2026 Husnain Rasool
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Tests for the open-VLM prompt builder and strict parser (scripts/vlm/vlm_common.py)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "vlm"))
from vlm_common import FINDINGS, build_prompt, criteria_text, parse_output  # noqa: E402

SHOWN = {"S1-3", "S2-14"}


def _good(**over):
    d = {f: {"status": "not_met", "probability": 0.1, "slices": []} for f in FINDINGS}
    d.update(over)
    return d


def test_parse_valid_with_fence_and_preamble():
    txt = "Here it is:\n```json\n" + json.dumps(_good(ACL={"status": "met", "probability": 0.9,
                                                            "slices": ["S2-14", "S9-1"]})) + "\n```"
    r = parse_output(txt, SHOWN)
    assert r["ok"], r["error"]
    assert r["cells"]["ACL"]["valid_slices"] == ["S2-14"]
    assert r["cells"]["ACL"]["invalid_slices"] == ["S9-1"]
    assert r["n_cited"] == 2 and r["n_invalid_ids"] == 1


def test_key_normalisation_bakers_apostrophe():
    d = _good()
    d["Bakers"] = d.pop("Baker's")
    assert parse_output(json.dumps(d), SHOWN)["ok"]


def test_missing_finding_fails_no_imputation():
    d = _good()
    d.pop("Fracture")
    r = parse_output(json.dumps(d), SHOWN)
    assert not r["ok"] and r["error"].startswith("missing_findings")


def test_bad_status_and_probability_fail():
    assert parse_output(json.dumps(_good(ACL={"status": "maybe", "probability": 0.5})), SHOWN)["error"].startswith(
        "bad_status")
    assert parse_output(json.dumps(_good(ACL={"status": "met", "probability": 87})), SHOWN)["error"].startswith(
        "bad_probability")


def test_no_json_and_truncated():
    assert parse_output("I cannot answer.", SHOWN)["error"] == "no_json_object"
    assert parse_output(json.dumps(_good())[:-5], SHOWN)["error"] == "no_json_object"


def test_braces_inside_strings():
    d = _good(ACL={"status": "met", "probability": 0.8, "slices": ["S1-3"], "note": "a } brace"})
    assert parse_output(json.dumps(d), SHOWN)["ok"]


def test_prompt_conditions():
    crit = criteria_text(ROOT / "configs" / "rubric_v2.yaml")
    assert all(f"- {f}:" in crit for f in FINDINGS)
    pages = [dict(kind="overview", sid="S1", plane="Sagittal", fluid=1, file="p01.png")]
    sa, pa = build_prompt(crit, "A", "right", "report text", pages)
    assert not any(k == "image" for k, _ in pa) and '"slices": []' in sa
    sc, pc = build_prompt(crit, "C", "left", "report text", pages)
    assert sum(k == "image" for k, _ in pc) == 1 and any("report" in v.lower() for k, v in pc if k == "text")
    sb, pb = build_prompt(crit, "B", "left", None, pages)
    assert not any(k == "text" and v.startswith("Radiology report") for k, v in pb)
