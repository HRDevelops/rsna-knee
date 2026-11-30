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

"""Open-VLM study, Phase 0E: render one knee MRI study into model-ready PNG pages + a manifest.

Decoding is the exact-geometry decoder `rsna_knee.cache_v2.decode_series_v2` (all native slices, geometric order,
160 mm field at 384 px = 0.4167 mm/px, per-series p1-p99.5 window). Images keep their native display orientation (no
laterality mirror); the knee side is stated in the prompt instead, so the model sees a conventional radiological image.

Pages (same content for every model; each model's own preprocessor then resizes):
  * overview: one page per series, a 4x4 sheet of 16 evenly spaced slices from the central 6-94% of the stack;
  * detail:   for each plane's fluid-sensitive series (else its longest series), two 2x2 pages of the central 8
              slices at higher resolution.
Every tile is captioned with a slice ID "S<series>-<native index>", e.g. S2-14; the manifest maps each ID to the
SeriesInstanceUID and native slice index, so cited slices can be validated. No DICOM text or identifiers are drawn.

    python scripts/vlm/render.py --uids-file artifacts/vlm/pilot_uids.txt --out $RSNA_ROOT/artifacts/vlm/pages
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rsna_knee.cache_v2 import decode_series_v2  # noqa: E402

PLANE_ORDER = {"Sagittal": 0, "Coronal": 1, "Axial": 2}
OVERVIEW_TILE, DETAIL_TILE = 256, 448      # px per tile; overview page 1024 px, detail page 896 px
MAX_PAGES = 24


def _font(size):
    for f in ("DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _tile(arr: np.ndarray, size: int, label: str) -> Image.Image:
    im = Image.fromarray(arr).resize((size, size), Image.BILINEAR).convert("RGB")
    d = ImageDraw.Draw(im)
    f = _font(max(12, size // 14))
    w = d.textlength(label, font=f)
    d.rectangle([0, 0, w + 8, f.size + 6], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 0), font=f)
    return im


def _sheet(tiles: list[Image.Image], cols: int, size: int) -> Image.Image:
    rows = int(np.ceil(len(tiles) / cols))
    page = Image.new("RGB", (cols * size, rows * size), (0, 0, 0))
    for i, t in enumerate(tiles):
        page.paste(t, ((i % cols) * size, (i // cols) * size))
    return page


def pick(n: int, k: int, span=(0.06, 0.94)) -> list[int]:
    """k evenly spaced indices from the central span of an n-slice stack (all slices if n <= k)."""
    if n <= k:
        return list(range(n))
    lo, hi = span[0] * (n - 1), span[1] * (n - 1)
    return sorted({int(round(x)) for x in np.linspace(lo, hi, k)})


def render_study(uid: str, rows: pd.DataFrame, raw: Path, out: Path) -> dict:
    sdir = raw / "train_series" / uid
    rows = rows.assign(po=rows.plane.map(PLANE_ORDER).fillna(9)).sort_values(["po", "fluid"], ascending=[True, False])
    series, pages, errors = [], [], []
    for si, r in enumerate(rows.itertuples(), 1):
        try:
            vol, meta = decode_series_v2(sdir / r.series_uid)
        except Exception as e:  # noqa: BLE001 - one bad series must not kill the study; logged, never hidden
            errors.append(f"S{si} {r.series_uid}: {type(e).__name__}: {e}")
            continue
        ok = np.array(meta["slice_ok"])
        series.append(dict(sid=f"S{si}", series_uid=r.series_uid, plane=r.plane, fluid=int(r.fluid),
                           n_slices=int(meta["n_slices"]), n_ok=int(ok.sum()), thickness=meta.get("SliceThickness"),
                           vol=vol, ok=ok))
    tiles_index = {}

    def add_page(kind, s, idxs, cols, size):
        tiles = []
        for k in idxs:
            tid = f"{s['sid']}-{k}"
            tiles_index[tid] = dict(series_uid=s["series_uid"], native_index=int(k), plane=s["plane"])
            tiles.append(_tile(s["vol"][k], size, tid))
        img = _sheet(tiles, cols, size)
        name = f"p{len(pages) + 1:02d}_{kind}_{s['sid']}.png"
        img.save(out / name, optimize=True)
        pages.append(dict(file=name, kind=kind, sid=s["sid"], plane=s["plane"], fluid=s["fluid"],
                          slice_ids=[f"{s['sid']}-{k}" for k in idxs],
                          sha256=hashlib.sha256((out / name).read_bytes()).hexdigest()))

    out.mkdir(parents=True, exist_ok=True)
    for s in series:                                                   # 1) one overview page per series
        add_page("overview", s, [k for k in pick(s["n_slices"], 16) if s["ok"][k]], 4, OVERVIEW_TILE)
    for plane in PLANE_ORDER:                                          # 2) detail pages per plane
        cand = [s for s in series if s["plane"] == plane]
        if not cand:
            continue
        best = max(cand, key=lambda s: (s["fluid"], s["n_ok"]))
        mid = [k for k in pick(best["n_slices"], 8, span=(0.25, 0.75)) if best["ok"][k]]
        for chunk in (mid[:4], mid[4:8]):
            if chunk:
                add_page("detail", best, chunk, 2, DETAIL_TILE)
    truncated = len(pages) > MAX_PAGES
    if truncated:                                                      # logged, never silent
        for p in pages[MAX_PAGES:]:
            (out / p["file"]).unlink()
        pages = pages[:MAX_PAGES]
    man = dict(study_uid=uid, n_series_listed=len(rows), n_series_rendered=len(series), errors=errors,
               truncated_pages=truncated, pages=pages,
               series=[{k: v for k, v in s.items() if k not in ("vol", "ok")} for s in series],
               tiles=tiles_index)
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uids-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default=None, help="k/n: render every n-th study starting at k")
    a = ap.parse_args()
    raw = Path(os.environ["RSNA_ROOT"]) / "data/raw"
    sdf = pd.read_csv(raw / "train_series.csv").rename(columns={
        "StudyInstanceUID": "study_uid", "SeriesInstanceUID": "series_uid", "Anatomical_Plane": "plane",
        "Fluid_Sensitive": "fluid"})
    uids = a.uids_file.read_text().split()
    if a.shard is not None:
        k, n = map(int, a.shard.split("/"))
        uids = uids[k::n]
    for uid in uids:
        if (a.out / uid / "manifest.json").exists():   # already rendered (resumable)
            continue
        m = render_study(uid, sdf[sdf.study_uid == uid], raw, a.out / uid)
        print(f"{uid[-12:]}: {m['n_series_rendered']}/{m['n_series_listed']} series, {len(m['pages'])} pages, "
              f"{len(m['tiles'])} tiles, errors {len(m['errors'])}, truncated {m['truncated_pages']}", flush=True)


if __name__ == "__main__":
    main()
