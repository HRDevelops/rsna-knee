# Copyright 2026 Husnain Rasool
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Open-VLM study: the shared prompt and the strict output parser (pure Python; no model, no GPU).

Finding criteria are taken verbatim from configs/rubric_v2.yaml (the report labeller's frozen rubric), so the VLM
prompt is not tuned on gold-58. One prompt for all models and conditions:
  A report only | B images only | C images + report | D donor images + original report | E images + report with a
  prespecified plane removed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

FINDINGS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion",
            "Synovitis", "Baker's", "Contusion", "Fracture"]
RUBRIC_KEYS = ["ACL", "MCL", "MEDIAL_MENISCUS", "LATERAL_MENISCUS", "MEDIAL_OA", "LATERAL_OA", "PF_OA", "EFFUSION",
               "SYNOVITIS", "BAKERS", "CONTUSION", "FRACTURE"]
STATUSES = ("met", "not_met", "unassessable")
SLICE_ID = re.compile(r"^S\d+-\d+$")


def criteria_text(rubric_path: Path) -> str:
    r = yaml.safe_load(Path(rubric_path).read_text(encoding="utf-8"))["label_rubrics"]
    lines = []
    for f, k in zip(FINDINGS, RUBRIC_KEYS):
        pos, neg = r[k]["positive"], r[k]["negative"]
        pos = "; ".join(pos) if isinstance(pos, list) else pos
        neg = "; ".join(neg) if isinstance(neg, list) else neg
        lines.append(f"- {f}: MET if {pos}. NOT MET if {neg}.")
    return "\n".join(lines)


def build_prompt(criteria: str, condition: str, side: str | None, report: str | None, pages: list[dict]) -> tuple:
    """-> (system text, list of user content parts). Parts are ("text", str) or ("image", page dict)."""
    see_images = condition != "A"
    system = (
        "You are an expert musculoskeletal radiologist doing a research image review of one knee MRI study.\n"
        "Decide, for each of 12 findings, whether its criterion is MET, NOT_MET, or UNASSESSABLE from the material "
        "given. Ground truth for this task is an image review by two MSK radiologists with a severity threshold: "
        "anything borderline, mild, grade 1, trace or physiologic counts as NOT MET.\n\n"
        f"Criteria:\n{criteria}\n\n"
        + ("Use the images as the primary evidence. " if see_images else "Only a written report is available. ")
        + ("A radiology report may also be given: treat it as a colleague's draft with a different severity "
           "threshold. A mention is a reason to look; silence is not evidence of absence; words such as 'mild' or "
           "'small' do not set the grade.\n" if see_images else "")
        + "\nAnswer with ONE JSON object only, no other text. Keys: exactly the 12 finding names above. Each value: "
        '{"status": "met" | "not_met" | "unassessable", "probability": <number from 0 to 1: how likely the criterion '
        'IS met, so low when not met>, '
        '"slices": [slice IDs supporting your call]}. '
        + ("Slice IDs are the yellow labels on the images, e.g. \"S2-14\"; cite at most 4 and only labels you were "
           "shown. Use \"unassessable\" only if the needed structure is not visible in any image."
           if see_images else 'Use "slices": [] because no images are given.')
    )
    parts = []
    if side:
        parts.append(("text", f"Knee side: {side.upper()} knee. The fibular head marks the lateral side."))
    if report is not None:
        parts.append(("text", "Radiology report (reporting radiologist's wording):\n" + report.strip()))
    if see_images:
        for i, p in enumerate(pages, 1):
            fs = "fluid-sensitive" if p["fluid"] else "non-fluid-sensitive"
            parts.append(("text", f"Image {i}: {p['kind']} page of series {p['sid']} ({p['plane']}, {fs})."))
            parts.append(("image", p))
    parts.append(("text", "Return the JSON object now."))
    return system, parts


def json_schema() -> dict:
    """Output schema used for constrained decoding (protocol v0.2): exactly the 12 findings, fixed statuses."""
    cell = {"type": "object", "properties": {
        "status": {"type": "string", "enum": list(STATUSES)},
        "probability": {"type": "number", "minimum": 0, "maximum": 1},
        "slices": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
        "required": ["status", "probability", "slices"], "additionalProperties": False}
    return {"type": "object", "properties": {f: cell for f in FINDINGS}, "required": FINDINGS,
            "additionalProperties": False}


def _first_json(text: str) -> str | None:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            elif ch != "\\":
                esc = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _key(k: str) -> str | None:
    norm = re.sub(r"[^a-z]", "", k.lower())
    for f in FINDINGS:
        if re.sub(r"[^a-z]", "", f.lower()) == norm:
            return f
    return None


def parse_output(text: str, shown_ids: set[str]) -> dict:
    """Strict parse. Returns {"ok": bool, "error": str | None, "cells": {finding: {...}}, "n_cited", "n_invalid_ids"}.
    Missing findings, bad statuses or probabilities outside [0, 1] make the whole output fail: nothing is imputed."""
    out = {"ok": False, "error": None, "cells": {}, "n_cited": 0, "n_invalid_ids": 0}
    js = _first_json(text or "")
    if js is None:
        out["error"] = "no_json_object"
        return out
    try:
        obj = json.loads(js)
    except json.JSONDecodeError as e:
        out["error"] = f"json_decode: {e.msg}"
        return out
    if not isinstance(obj, dict):
        out["error"] = "not_an_object"
        return out
    cells = {}
    for k, v in obj.items():
        f = _key(k)
        if f is None or not isinstance(v, dict):
            continue
        st = str(v.get("status", "")).strip().lower().replace(" ", "_").replace("-", "_")
        try:
            p = float(v.get("probability"))
        except (TypeError, ValueError):
            p = None
        sl = v.get("slices", [])
        sl = [str(s).strip() for s in sl] if isinstance(sl, list) else []
        cells[f] = {"status": st, "probability": p, "slices": sl}
    missing = [f for f in FINDINGS if f not in cells]
    if missing:
        out["error"] = f"missing_findings: {missing}"
        return out
    for f, c in cells.items():
        if c["status"] not in STATUSES:
            out["error"] = f"bad_status: {f}={c['status']}"
            return out
        if c["probability"] is None or not (0.0 <= c["probability"] <= 1.0):
            out["error"] = f"bad_probability: {f}={c['probability']}"
            return out
        c["valid_slices"] = [s for s in c["slices"] if s in shown_ids]
        c["invalid_slices"] = [s for s in c["slices"] if s not in shown_ids]
        out["n_cited"] += len(c["slices"])
        out["n_invalid_ids"] += len(c["invalid_slices"])
    out["ok"], out["cells"] = True, cells
    return out
