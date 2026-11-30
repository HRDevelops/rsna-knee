# Copyright 2026 Husnain Rasool
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Phase 0B (open-VLM study): exact gold-58 confusion counts for existing labels, with Wilson 95% intervals, and a
split of each label's errors by report state from the original labeller outputs (labels_v1: present = yes / uncertain
/ no, plus the evidence quote). 'no' with an evidence quote = explicit negative; 'no' without a quote = unmentioned
(a proxy: the labeller had no text to cite). No VLM, no model selection.

    RSNA_ROOT=... python scripts/vlm/audit_report_states.py > artifacts/vlm/report_state_audit.txt
"""
import math
import os
from pathlib import Path

import pandas as pd

R = Path(os.environ["RSNA_ROOT"])
T = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion",
     "Synovitis", "Baker's", "Contusion", "Fracture"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


tr = pd.read_csv(R / "data/raw/train.csv").set_index("StudyInstanceUID")
gold = tr.dropna(subset=T)[T].astype(int)
v1 = pd.read_parquet(R / "artifacts/labels/labels_v1.parquet").set_index("study_uid")


def state(u, t):
    p = v1.loc[u, f"{t}__present"]
    if p == "yes":
        return "explicit+"
    if p == "uncertain":
        return "equivocal"
    q = str(v1.loc[u, f"{t}__evidence_quote"] or "").strip()
    return "explicit-" if q and q.lower() not in ("none", "nan") else "unmentioned"


print("== Report states over all 4,407 studies (labeller v1; 'unmentioned' = 'no' with no evidence quote, a proxy)")
for t in T:
    s = pd.Series([state(u, t) for u in v1.index]).value_counts(normalize=True)
    print(f"{t:17s} " + "  ".join(f"{k} {s.get(k, 0):.2f}" for k in ["explicit+", "equivocal", "explicit-", "unmentioned"]))

for name in ["labels_v2_final", "labels_v3_candidate"]:
    L = pd.read_parquet(R / f"artifacts/labels/{name}.parquet").set_index("study_uid")
    u = [x for x in gold.index if x in L.index]
    print(f"\n== {name} binarized at 0.5 vs gold-58 (n = {len(u)}); Wilson 95% intervals")
    n_fnr_gt = 0
    for t in T:
        g = gold.loc[u, t].values
        s = (L.loc[u, f"{t}__probability"].values >= 0.5).astype(int)
        fn, tp = int(((s == 0) & (g == 1)).sum()), int(((s == 1) & (g == 1)).sum())
        fp, tn = int(((s == 1) & (g == 0)).sum()), int(((s == 0) & (g == 0)).sum())
        fnr, fpr = fn / max(fn + tp, 1), fp / max(fp + tn, 1)
        n_fnr_gt += fnr > fpr
        a, b = wilson(fn, fn + tp)
        c, d = wilson(fp, fp + tn)
        print(f"{t:17s} TP {tp:2d} FN {fn:2d} FP {fp:2d} TN {tn:2d} | FNR {fnr:.2f} [{a:.2f}, {b:.2f}] "
              f"FPR {fpr:.2f} [{c:.2f}, {d:.2f}]")
    print(f"findings with FNR > FPR: {n_fnr_gt} of 12")

print("\n== Gold-positive cells by report state (v1): where do the positives the reports miss come from?")
rows = []
for t in T:
    for x in gold.index:
        if x in v1.index:
            rows.append((t, state(x, t), gold.loc[x, t]))
df = pd.DataFrame(rows, columns=["finding", "state", "gold"])
tab = df[df.gold == 1].groupby(["finding", "state"]).size().unstack(fill_value=0)
print(tab.reindex(T).to_string())
pos = df[df.gold == 1].state.value_counts()
print("\nall gold positives by report state:", pos.to_dict(), "| total", int(pos.sum()))
neg = df[df.gold == 0].state.value_counts()
print("all gold negatives by report state:", neg.to_dict())
