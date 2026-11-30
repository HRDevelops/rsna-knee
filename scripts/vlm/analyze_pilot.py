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

"""Open-VLM study, Phase 0F: summarise the feasibility pilot. No gold-58 labels are read.

Engineering: parse success (first pass / after one retry), truncation, tokens, seconds per study, citation validity.
Behaviour (descriptive, 30 studies x 12 findings = 360 cells per condition; not a performance claim):
  * image dependence:   status flips and mean |dp| between C (own images + report) and D (donor images + same report);
  * sagittal removal:   flips between C and E, overall and for ACL;
  * report anchoring:   share of cells where C's status equals A's (report only);
  * report sanity:      among cells the report states explicitly (labeller v1 explicit+ / explicit-), the share the
                        model calls met / not met in A (text reading) and in B (images only).

    python scripts/vlm/analyze_pilot.py --runs <pilot_runs dir> --rsna-root <root> > PHASE0_pilot_summary.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

F = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion",
     "Synovitis", "Baker's", "Contusion", "Fracture"]


def load(runs):
    rows = []
    for p in sorted(Path(runs).glob("*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            base = {k: r[k] for k in ("model", "study_uid", "condition", "parse_ok", "retry", "finish",
                                      "prompt_tokens", "output_tokens", "n_cited", "n_invalid_ids", "n_images")}
            base["error"] = r["error"]
            for f in F:
                c = r["cells"].get(f, {}) if r["parse_ok"] else {}
                rows.append(dict(base, finding=f, status=c.get("status"), prob=c.get("probability")))
    return pd.DataFrame(rows)


def state_table(root):
    v1 = pd.read_parquet(Path(root) / "artifacts/labels/labels_v1.parquet").set_index("study_uid")
    out = {}
    for f in F:
        p = v1[f"{f}__present"]
        q = v1[f"{f}__evidence_quote"].fillna("").astype(str).str.strip()
        out[f] = np.where(p == "yes", "explicit+", np.where(p == "uncertain", "equivocal",
                          np.where(q.isin(["", "None", "nan"]), "unmentioned", "explicit-")))
    return pd.DataFrame(out, index=v1.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--rsna-root", required=True)
    a = ap.parse_args()
    df = load(a.runs)
    st = state_table(a.rsna_root)
    df["report_state"] = [st.at[u, f] if u in st.index else None for u, f in zip(df.study_uid, df.finding)]
    req = df.drop_duplicates(["model", "study_uid", "condition"])

    print("## Engineering (per model x condition; 30 studies each)\n")
    print("| Model | Cond | Parse OK 1st pass | Parse OK final | Truncated | Images | Prompt tok (mean / max) |"
          " Output tok (mean) | Cited IDs valid |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (m, c), g in req.groupby(["model", "condition"]):
        first = ((g.parse_ok) & (~g.retry)).mean()
        cited = g.n_cited.sum()
        valid = 1 - g.n_invalid_ids.sum() / cited if cited else float("nan")
        print(f"| {m} | {c} | {first:.0%} | {g.parse_ok.mean():.0%} | {(g.finish == 'length').sum()} | "
              f"{g.n_images.mean():.1f} | {g.prompt_tokens.mean():.0f} / {g.prompt_tokens.max()} | "
              f"{g.output_tokens.mean():.0f} | {valid:.0%} ({cited} cited) |")
    for p in sorted(Path(a.runs).glob("*_summary.json")):
        s = json.loads(p.read_text())
        pc = "; ".join(f"{c} {v['seconds'] / v['n']:.2f} s/study" for c, v in s["per_condition"].items())
        print(f"\n- **{s['model']}**: init {s['init_seconds']} s; {pc}; peak GPU memory {s['peak_gpu_mem_mib']:.0f} MiB;"
              f" mean utilisation {s['mean_gpu_util']}%; {s['gpu']}")

    ok = df[df.status.notna()]
    print("\n## Status distribution (share of parsed cells)\n")
    print(ok.groupby(["model", "condition"]).status.value_counts(normalize=True).unstack().round(2).to_string())

    def paired(m, c1, c2, finding=None):
        x = ok[(ok.model == m) & (ok.condition == c1)].set_index(["study_uid", "finding"])
        y = ok[(ok.model == m) & (ok.condition == c2)].set_index(["study_uid", "finding"])
        j = x.join(y, lsuffix="_1", rsuffix="_2", how="inner")
        if finding:
            j = j[j.index.get_level_values(1) == finding]
        if j.empty:
            return float("nan"), float("nan"), 0
        flip = ((j.status_1 == "met") != (j.status_2 == "met")).mean()
        return flip, (j.prob_1 - j.prob_2).abs().mean(), len(j)

    print("\n## Image dependence and report anchoring (paired cells)\n")
    print("| Model | C vs D flips (donor images) | C vs D mean abs dp | C vs E flips (no sagittal) | ACL C vs E flips |"
          " C equals A (report only) | B vs C flips (adding the report) |")
    print("|---|---|---|---|---|---|---|")
    for m in sorted(ok.model.unique()):
        cd, cdp, n = paired(m, "C", "D")
        ce, _, _ = paired(m, "C", "E")
        ace, _, _ = paired(m, "C", "E", "ACL")
        ca, _, _ = paired(m, "C", "A")
        bc, _, _ = paired(m, "B", "C")
        print(f"| {m} | {cd:.1%} | {cdp:.3f} | {ce:.1%} | {ace:.1%} | {1 - ca:.1%} | {bc:.1%} |  (n = {n} cells)")

    print("\n## Sanity against explicit report statements (labeller v1 states; not expert labels)\n")
    print("| Model | Cond | explicit+ called met | explicit- called not met | unmentioned called met | n explicit+ / - / unm |")
    print("|---|---|---|---|---|---|")
    for (m, c), g in ok.groupby(["model", "condition"]):
        pos, neg, unm = g[g.report_state == "explicit+"], g[g.report_state == "explicit-"], g[g.report_state == "unmentioned"]
        print(f"| {m} | {c} | {(pos.status == 'met').mean():.0%} | {(neg.status == 'not_met').mean():.0%} | "
              f"{(unm.status == 'met').mean():.0%} | {len(pos)} / {len(neg)} / {len(unm)} |")
    errs = req[~req.parse_ok].groupby(["model", "condition"]).error.agg(lambda s: s.str[:40].value_counts().to_dict())
    if len(errs):
        print("\n## Parse failures after retry\n")
        print(errs.to_string())


if __name__ == "__main__":
    main()
