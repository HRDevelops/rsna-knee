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

"""Open-VLM study, Phase 0F: feasibility pilot of one local model (vLLM) on the 30 non-gold pilot studies.

Conditions: A report only | B images only | C images + report | D matched donor's images (+ donor's knee side) with
the ORIGINAL report | E images + report with every sagittal page removed (prespecified: the plane carrying the ACL
and the midline structures). Greedy decoding; one bounded retry for unparseable outputs; nothing imputed.
Gold-58 studies are never loaded. Runs in the separate vLLM env (datahub), never the training venv.

    python scripts/vlm/run_pilot.py --model-dir <local model dir> --name medgemma-1.5-4b --out <dir>
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import threading
import time
from pathlib import Path

import pandas as pd

from vlm_common import build_prompt, criteria_text, json_schema, parse_output

ROOT_CODE = Path(__file__).resolve().parents[2]


def gpu_sampler(stop, rec):
    while not stop.is_set():
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.split("\n")[0].split(",")
            rec["mem"].append(float(o[0])); rec["util"].append(float(o[1]))
        except Exception:  # noqa: BLE001
            pass
        stop.wait(2)


def to_messages(system, parts, page_dir: Path):
    content = []
    for kind, v in parts:
        if kind == "text":
            content.append({"type": "text", "text": v})
        else:
            b64 = base64.b64encode((page_dir / v["file"]).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rsna-root", default="/shared/home/husnain.rasool/rsna-knee")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="A,B,C,D,E")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--max-pixels", type=int, default=1024 * 1024, help="Qwen-VL image cap; ignored by others")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-guided", action="store_true", help="protocol v0.1: free-text JSON (no schema constraint)")
    a = ap.parse_args()
    R = Path(a.rsna_root)
    a.out.mkdir(parents=True, exist_ok=True)
    pilot = pd.read_csv(R / "artifacts/vlm/pilot.csv")
    if a.limit:
        pilot = pilot.head(a.limit)
    gold = set(pd.read_parquet(R / "artifacts/folds.parquet").query("fold == -1").study_uid)
    assert not (set(pilot.study_uid) | set(pilot.donor_uid)) & gold, "gold-58 must never enter Phase 0"
    reports = pd.read_csv(R / "data/raw/train.csv", usecols=["StudyInstanceUID", "Report"]).set_index(
        "StudyInstanceUID").Report
    sides = pd.read_csv(R / "artifacts/final_side.csv").set_index("study_uid").final_side
    side = lambda u: {"L": "left", "R": "right"}.get(str(sides.get(u, "")), None)  # noqa: E731
    crit = criteria_text(ROOT_CODE / "configs/rubric_v2.yaml")
    pages_root = R / "artifacts/vlm/pages"
    man = lambda u: json.loads((pages_root / u / "manifest.json").read_text())  # noqa: E731

    reqs = []
    for r in pilot.itertuples():
        own, don = man(r.study_uid), man(r.donor_uid)
        for c in a.conditions.split(","):
            src = don if c == "D" else own
            pages = [p for p in src["pages"] if not (c == "E" and p["plane"] == "Sagittal")]
            rep = None if c == "B" else reports[r.study_uid]
            sd = side(r.donor_uid if c == "D" else r.study_uid)
            system, parts = build_prompt(crit, c, sd, rep, pages)
            shown = {s for p in pages for s in p["slice_ids"]} if c != "A" else set()
            reqs.append(dict(study_uid=r.study_uid, condition=c, image_source=src["study_uid"] if c != "A" else None,
                             n_images=0 if c == "A" else len(pages), shown=shown,
                             messages=to_messages(system, parts, pages_root / src["study_uid"])))

    from vllm import LLM, SamplingParams
    rec, stop = {"mem": [], "util": []}, threading.Event()
    th = threading.Thread(target=gpu_sampler, args=(stop, rec), daemon=True)
    th.start()
    t0 = time.time()
    max_imgs = max(q["n_images"] for q in reqs)
    llm = LLM(model=a.model_dir, max_model_len=a.max_model_len, limit_mm_per_prompt={"image": max(max_imgs, 1)},
              gpu_memory_utilization=0.90, mm_processor_kwargs={"max_pixels": a.max_pixels}
              if "qwen" in a.name.lower() else None, seed=0)
    t_init = time.time() - t0
    guided = None
    if not a.no_guided:                                           # protocol v0.2: schema-constrained JSON
        try:
            from vllm.sampling_params import StructuredOutputsParams
            guided = dict(structured_outputs=StructuredOutputsParams(json=json_schema()))
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            guided = dict(guided_decoding=GuidedDecodingParams(json=json_schema()))
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, **(guided or {}))

    rows, per_cond = [], {}
    for c in a.conditions.split(","):
        batch = [q for q in reqs if q["condition"] == c]
        t = time.time()
        outs = llm.chat([q["messages"] for q in batch], sp, use_tqdm=False)
        dt = time.time() - t
        retry_idx = []
        for q, o in zip(batch, outs):
            txt = o.outputs[0].text
            p = parse_output(txt, q["shown"])
            rows.append(dict(model=a.name, study_uid=q["study_uid"], condition=c, image_source=q["image_source"],
                             n_images=q["n_images"], prompt_tokens=len(o.prompt_token_ids),
                             output_tokens=len(o.outputs[0].token_ids), finish=o.outputs[0].finish_reason,
                             parse_ok=p["ok"], error=p["error"], retry=False, n_cited=p["n_cited"],
                             n_invalid_ids=p["n_invalid_ids"], cells=p["cells"], raw=txt))
            if not p["ok"]:
                retry_idx.append(len(rows) - 1)
        if retry_idx:                                             # one bounded retry, logged
            rb = [batch[[q["study_uid"] for q in batch].index(rows[i]["study_uid"])] for i in retry_idx]
            msgs = [q["messages"][:-1] + [{"role": "user", "content": q["messages"][-1]["content"] + [
                {"type": "text", "text": "Your previous answer was not a valid JSON object with all 12 findings. "
                                         "Return only the JSON object."}]}] for q in rb]
            for i, q, o in zip(retry_idx, rb, llm.chat(msgs, sp, use_tqdm=False)):
                p = parse_output(o.outputs[0].text, q["shown"])
                rows[i].update(retry=True, parse_ok=p["ok"], error=p["error"], cells=p["cells"],
                               n_cited=p["n_cited"], n_invalid_ids=p["n_invalid_ids"], raw_retry=o.outputs[0].text,
                               output_tokens_retry=len(o.outputs[0].token_ids))
        per_cond[c] = dict(n=len(batch), seconds=round(time.time() - t, 1), first_pass_seconds=round(dt, 1),
                           retries=len(retry_idx))
        print(f"{a.name} condition {c}: {len(batch)} studies in {time.time() - t:.0f} s, retries {len(retry_idx)}",
              flush=True)
    stop.set()
    with open(a.out / f"{a.name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=list) + "\n")
    summary = dict(model=a.name, model_dir=a.model_dir, protocol="v0.1 free JSON" if a.no_guided else "v0.2 schema", init_seconds=round(t_init, 1),
                   total_seconds=round(time.time() - t0, 1), per_condition=per_cond,
                   peak_gpu_mem_mib=max(rec["mem"] or [0]), mean_gpu_util=round(sum(rec["util"]) / max(len(rec["util"]), 1), 1),
                   gpu=subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                      capture_output=True, text=True).stdout.strip())
    (a.out / f"{a.name}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
