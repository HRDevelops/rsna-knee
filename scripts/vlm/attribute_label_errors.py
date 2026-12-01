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

"""Phase 1A.1: trace every gold-58 v2 / v3 label error through the historical label pipeline (descriptive audit of
existing artifacts; no rule, weight or prompt is fitted here).

Pipeline (scripts/build_labels_v2_final.py, build_labels_v3_candidate.py):
  stage 1  raw report reading: Qwen2.5-72B (rubric v2) and Llama-3.3-70B, each giving present / probability /
           severity phrase / evidence quote. Raw outputs for all studies are not on disk; the error ledgers keep the
           raw output of every gold-58 cell where that model's raw probability was on the wrong side of 0.5
           (eval_label_agreement.py, DECISION_THRESHOLD). So for a gold cell: in the ledger = raw miss, absent = raw hit.
  stage 2  Platt calibration per model and label, FIT ON ALL 58 GOLD STUDIES, then per-label strategy
           (qwen_only / llama_only / 50:50 blend) chosen by LOO on gold-58 -> labels_v2_final.
  stage 3  v3 = (1 - w) * v2_final + w * Platt(image) per label, image = exp002 fold-mean gold-58 predictions,
           w chosen by LOO on gold-58 within a pre-registered direction -> labels_v3_candidate.
Report state: labeller v1 (Qwen, rubric v1, all studies): present yes -> explicit+, uncertain -> equivocal,
no + evidence quote -> explicit-, no + empty quote -> unmentioned (a proxy; Phase 1A.2 replaces it).

Mechanism codes for a false negative (expert positive, label < 0.5), assigned only from the recorded intermediate
outputs; anything else is 6 (unresolved):
  1 report omission (proxy)        state unmentioned AND every stage-1 model that was used missed with no quote
  2 extraction disagreement        v1 state explicit+ but the used stage-1 model(s) said present = no
  3 suppressed by criterion map    used stage-1 model said present = yes (or uncertain) but probability < 0.5
  4a calibration / strategy        used stage-1 output >= 0.5 (raw hit) but v2_final < 0.5
  4b image blending                v2_final >= 0.5 but v3 < 0.5
  5 report-expert disagreement     state explicit- and stage-1 said no with a negating quote (reporter said absent;
                                   reporter error vs severity disagreement is not resolvable from text)
  6 unresolved                     none of the above, or the evidence conflicts
False positives get the mirrored codes (3 = over-call kept above 0.5 by the stage-1 model, etc.).

    RSNA_ROOT=... python scripts/vlm/attribute_label_errors.py   # prints tables, writes artifacts/vlm/attribution_cells.csv
"""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(os.environ["RSNA_ROOT"])
A = R / "artifacts"
T = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion",
     "Synovitis", "Baker's", "Contusion", "Fracture"]
# Deployed per-label choices, copied from docs/label_blend_v2_final.md and docs/label_blend_v3_candidate.md.
STRATEGY = {"ACL": "blend", "MCL": "blend", "Medial Meniscus": "blend", "Lateral Meniscus": "qwen_only",
            "Medial OA": "blend", "Lateral OA": "blend", "PF OA": "blend", "Effusion": "blend",
            "Synovitis": "llama_only", "Baker's": "llama_only", "Contusion": "blend", "Fracture": "qwen_only"}
W_IMAGE = {"ACL": 0.1, "MCL": 0.3, "Medial Meniscus": 0.6, "Lateral Meniscus": 0.5, "Medial OA": 1.0,
           "Lateral OA": 0.8, "PF OA": 0.5, "Effusion": 1.0, "Synovitis": 0.6, "Baker's": 1.0, "Contusion": 0.9,
           "Fracture": 0.5}
STATES = ["explicit+", "equivocal", "unmentioned", "explicit-"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(c - h, 2), round(c + h, 2))


def main():
    tr = pd.read_csv(R / "data/raw/train.csv").set_index("StudyInstanceUID")
    gold = tr.dropna(subset=T)[T].astype(int)
    v1 = pd.read_parquet(A / "labels/labels_v1.parquet").set_index("study_uid")
    v2 = pd.read_parquet(A / "labels/labels_v2.parquet").set_index("study_uid")
    v2f = pd.read_parquet(A / "labels/labels_v2_final.parquet").set_index("study_uid")
    v3 = pd.read_parquet(A / "labels/labels_v3_candidate.parquet").set_index("study_uid")
    led = pd.concat([pd.read_csv(A / "labels/error_ledger_v2.csv"), pd.read_csv(A / "labels/error_ledger_llama_v2.csv")])
    print("ledger models:", led.model.value_counts().to_dict())
    mq = [m for m in led.model.unique() if "qwen" in m.lower()]
    ml = [m for m in led.model.unique() if "llama" in m.lower()]
    assert len(mq) == 1 and len(ml) == 1, (mq, ml)
    led = led.set_index(["model", "study_uid", "target"])
    img = pd.concat([pd.read_parquet(p) for p in sorted((A / "exp002_dinov2s_slot_v2labels").glob(
        "fold*/gold58_predictions.parquet"))]).groupby("study_uid")[T].mean()

    rows = []
    for u in gold.index:
        for t in T:
            p = v1.at[u, f"{t}__present"]
            q = str(v1.at[u, f"{t}__evidence_quote"] or "").strip()
            state = ("explicit+" if p == "yes" else "equivocal" if p == "uncertain" else
                     "explicit-" if q and q.lower() not in ("none", "nan") else "unmentioned")
            r = dict(study_uid=u, finding=t, gold=int(gold.at[u, t]), state=state,
                     v1_severity=str(v1.at[u, f"{t}__severity_phrase"] or ""),
                     qwen_cal=float(v2.at[u, f"{t}__qwen_calibrated"]), llama_cal=float(v2.at[u, f"{t}__llama_calibrated"]),
                     v2f=float(v2f.at[u, f"{t}__probability"]), v3=float(v3.at[u, f"{t}__probability"]),
                     image=float(img.at[u, t]) if u in img.index else np.nan, strategy=STRATEGY[t], w_image=W_IMAGE[t])
            for tag, m in (("qwen", mq[0]), ("llama", ml[0])):
                key = (m, u, t)
                if key in led.index:
                    e = led.loc[key]
                    e = e.iloc[0] if isinstance(e, pd.DataFrame) else e
                    r[f"{tag}_raw_hit"] = False
                    r[f"{tag}_raw_present"] = e.predicted_present
                    r[f"{tag}_raw_prob"] = float(e.predicted_probability)
                    r[f"{tag}_raw_quote"] = "" if pd.isna(e.evidence_quote) else str(e.evidence_quote)
                    r[f"{tag}_raw_severity"] = "" if pd.isna(e.severity_phrase) else str(e.severity_phrase)
                else:
                    r[f"{tag}_raw_hit"] = True
            rows.append(r)
    df = pd.DataFrame(rows)
    df["v2_pred"] = (df.v2f >= 0.5).astype(int)
    df["v3_pred"] = (df.v3 >= 0.5).astype(int)
    df["v2_FN"] = (df.gold == 1) & (df.v2_pred == 0)
    df["v3_FN"] = (df.gold == 1) & (df.v3_pred == 0)
    df["v2_FP"] = (df.gold == 0) & (df.v2_pred == 1)
    df["v3_FP"] = (df.gold == 0) & (df.v3_pred == 1)

    def used(r):
        return {"qwen_only": ["qwen"], "llama_only": ["llama"], "blend": ["qwen", "llama"]}[r.strategy]

    def code(r, stage_label):
        """Mechanism for an error of the given label ('v2' or 'v3'); mirrored for FP."""
        fn = r.gold == 1
        if stage_label == "v3" and (r.v2_pred == (1 if fn else 0)):   # v2_final was right, blending flipped it
            return "4b image blending"
        us = used(r)
        hits = [r[f"{m}_raw_hit"] for m in us]
        if all(hits):                                                  # raw stage right, calibration flipped it
            return "4a calibration/strategy"
        if any(hits):
            return "6 unresolved (stage-1 models split)"
        pres = [str(r.get(f"{m}_raw_present", "")) for m in us]
        quotes = [str(r.get(f"{m}_raw_quote", "") or "").strip() for m in us]
        if fn:
            if r.state == "unmentioned" and all(p == "no" for p in pres) and not any(quotes):
                return "1 report omission (proxy)"
            if all(p in ("yes", "uncertain") for p in pres):
                return "3 suppressed by criterion/severity map"
            if r.state == "explicit+" and all(p == "no" for p in pres):
                return "2 extraction disagreement"
            if r.state == "explicit-" and all(p == "no" for p in pres) and any(quotes):
                return "5 report-expert disagreement"
            return "6 unresolved"
        # false positive (expert negative, label >= 0.5)
        if all(p == "yes" for p in pres):
            return "3 over-call kept by criterion map / reporter over-call"
        if r.state != "explicit+" and all(p != "yes" for p in pres):
            return "2 extraction or prior (no explicit mention)"
        return "6 unresolved"

    recs = [pd.Series(r) for r in df.to_dict("records")]
    df["v2_mech"] = [code(r, "v2") if (r.v2_FN or r.v2_FP) else "" for r in recs]
    df["v3_mech"] = [code(r, "v3") if (r.v3_FN or r.v3_FP) else "" for r in recs]
    out = A / "vlm/attribution_cells.csv"
    df.to_csv(out, index=False)

    print("\n== Totals (gold-58, 696 cells)")
    print(f"expert positives {int(df.gold.sum())}, v2 FN {int(df.v2_FN.sum())}, v3 FN {int(df.v3_FN.sum())}; "
          f"expert negatives {int((df.gold == 0).sum())}, v2 FP {int(df.v2_FP.sum())}, v3 FP {int(df.v3_FP.sum())}")
    print("\n== By report state (Wilson 95% intervals on FN rate among positives, FP rate among negatives)")
    print("| State | Expert + | v2 FN | v3 FN | v3 FN rate [95% CI] | Expert − | v2 FP | v3 FP | v3 FP rate [95% CI] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in STATES:
        g = df[df.state == s]
        pos, neg = g[g.gold == 1], g[g.gold == 0]
        print(f"| {s} | {len(pos)} | {int(pos.v2_FN.sum())} | {int(pos.v3_FN.sum())} | "
              f"{pos.v3_FN.mean():.2f} {wilson(int(pos.v3_FN.sum()), len(pos))} | {len(neg)} | {int(neg.v2_FP.sum())} | "
              f"{int(neg.v3_FP.sum())} | {neg.v3_FP.mean():.2f} {wilson(int(neg.v3_FP.sum()), len(neg))} |")
    print("\n== Share of v3 false negatives by report state:",
          df[df.v3_FN].state.value_counts().reindex(STATES, fill_value=0).to_dict())
    print("\n== Per finding x state (cells: expert+ / v2 FN / v3 FN | expert- / v2 FP / v3 FP)")
    for t in T:
        g = df[df.finding == t]
        parts = []
        for s in STATES:
            h = g[g.state == s]
            parts.append(f"{s} {int(h.gold.sum())}/{int(h.v2_FN.sum())}/{int(h.v3_FN.sum())} | "
                         f"{int((h.gold == 0).sum())}/{int(h.v2_FP.sum())}/{int(h.v3_FP.sum())}")
        print(f"{t:17s} " + "  ;  ".join(parts))
    for lab in ("v2", "v3"):
        print(f"\n== {lab} false negatives by mechanism:")
        print(df[df[f"{lab}_FN"]][f"{lab}_mech"].value_counts().to_string())
        print(f"== {lab} false positives by mechanism:")
        print(df[df[f"{lab}_FP"]][f"{lab}_mech"].value_counts().to_string())
    print("\n== v3 false negatives: mechanism x finding")
    print(pd.crosstab(df[df.v3_FN].finding, df[df.v3_FN].v3_mech).reindex(T).fillna(0).astype(int).to_string())
    print("\n== v3 false negatives: mechanism x report state")
    print(pd.crosstab(df[df.v3_FN].v3_mech, df[df.v3_FN].state).to_string())
    print(f"\nwrote {out} ({len(df)} cells)")


if __name__ == "__main__":
    main()
