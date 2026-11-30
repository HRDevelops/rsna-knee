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

"""Open-VLM study, Phase 0E: pick the 30 non-gold pilot studies and one matched donor study each.

No labels and no outcomes are consulted, and gold-58 studies (folds fold == -1) are excluded. Strata: series count
(3-4 / 5 / 6-7 / 8+) x report length (short / medium / long, tertiles) x crude language (English / other), filled in
md5(StudyInstanceUID) order, round-robin over strata until 30. Donor for each pilot study: the non-gold, non-pilot
study with the same set of planes and fluid-sensitive flags, the closest series count, and the smallest md5 rank,
used once only (image-swap control, plan v1 condition D).

    RSNA_ROOT=... python scripts/vlm/select_pilot.py      # -> $RSNA_ROOT/artifacts/vlm/pilot_uids.txt, pilot.csv
"""
import hashlib
import os
import re
from pathlib import Path

import pandas as pd

R = Path(os.environ["RSNA_ROOT"])
OUT = R / "artifacts/vlm"
OUT.mkdir(parents=True, exist_ok=True)
EN = re.compile(r"\b(the|and|with|no|of|is|knee|tear|joint)\b", re.I)

tr = pd.read_csv(R / "data/raw/train.csv")
folds = pd.read_parquet(R / "artifacts/folds.parquet")
gold = set(folds[folds.fold == -1].study_uid)
sdf = pd.read_csv(R / "data/raw/train_series.csv")
sig = (sdf.assign(k=sdf.Anatomical_Plane.str[:3] + sdf.Fluid_Sensitive.astype(str))
       .groupby("StudyInstanceUID").agg(n_series=("k", "size"), planes=("k", lambda s: "+".join(sorted(set(s))))))
df = tr[["StudyInstanceUID", "Report"]].merge(sig, left_on="StudyInstanceUID", right_index=True)
df = df[~df.StudyInstanceUID.isin(gold)].copy()
df["h"] = [hashlib.md5(u.encode()).hexdigest() for u in df.StudyInstanceUID]
df["len"] = df.Report.str.len()
df["len_bin"] = pd.qcut(df.len, 3, labels=["short", "medium", "long"]).astype(str)
df["ser_bin"] = pd.cut(df.n_series, [0, 4, 5, 7, 99], labels=["3-4", "5", "6-7", "8+"]).astype(str)
df["lang"] = ["en" if len(EN.findall(r)) >= 5 else "other" for r in df.Report]
df = df.sort_values("h")

strata = {k: list(g.StudyInstanceUID) for k, g in df.groupby(["ser_bin", "len_bin", "lang"])}
pilot, i = [], 0
while len(pilot) < 30:
    for k in sorted(strata):
        if i < len(strata[k]) and len(pilot) < 30:
            pilot.append(strata[k][i])
    i += 1

used = set(pilot) | gold
rows = []
for u in pilot:
    me = df.set_index("StudyInstanceUID").loc[u]
    c = df[(df.planes == me.planes) & ~df.StudyInstanceUID.isin(used)].copy()
    c["d"] = (c.n_series - me.n_series).abs()
    donor = c.sort_values(["d", "h"]).StudyInstanceUID.iloc[0]
    used.add(donor)
    rows.append(dict(study_uid=u, donor_uid=donor, n_series=me.n_series, planes=me.planes, len_bin=me.len_bin,
                     ser_bin=me.ser_bin, lang=me.lang))
pl = pd.DataFrame(rows)
pl.to_csv(OUT / "pilot.csv", index=False)
(OUT / "pilot_uids.txt").write_text("\n".join(list(pl.study_uid) + list(pl.donor_uid)) + "\n")
print(pl[["ser_bin", "len_bin", "lang"]].value_counts().sort_index().to_string())
print(f"{len(pl)} pilot studies + {pl.donor_uid.nunique()} donors; none in gold-58: "
      f"{not (set(pl.study_uid) | set(pl.donor_uid)) & gold}")
