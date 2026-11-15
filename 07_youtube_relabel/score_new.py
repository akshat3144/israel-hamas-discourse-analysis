# -*- coding: utf-8 -*-
"""
Score the comments in data/to_score.parquet with RoBERTa and Detoxify, resumably.

Same models and settings as 06_revision/roberta_score_corpus.py and
detoxify_score_corpus.py (their scoring functions are imported), but in small shards:
an interrupted run loses at most one shard, and rerunning the same command continues
where it stopped. Several workers can run at once (for example one on the CPU and one
on the GPU): each skips shards that already exist, so give them different plans and
they meet in the middle.

A plan is a comma-separated list of instrument:platform[:rev] steps, done in order;
"rev" walks the shards from the last to the first.

Run:  python 07_youtube_relabel/score_new.py
      python 07_youtube_relabel/score_new.py --device cuda \
          --plan detoxify:youtube,detoxify:reddit:rev,roberta:youtube:rev,roberta:reddit:rev
Out:  06_revision/outputs/roberta_new/, 06_revision/outputs/detoxify_new/
Then: python 07_youtube_relabel/merge_scores.py
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "06_revision"))
import detox_common as dc                       # noqa: E402
import roberta_score_corpus as rb               # noqa: E402

OUT = ROOT / "06_revision" / "outputs"
DEFAULT_PLAN = "roberta:youtube,detoxify:youtube,roberta:reddit,detoxify:reddit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--plan", default=DEFAULT_PLAN)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    ext = pd.read_parquet(ROOT / "data" / "to_score.parquet")
    print(f"device {args.device} | plan {args.plan} | {ext['platform'].value_counts().to_dict()}", flush=True)

    models = {}

    def roberta(texts):
        if "roberta" not in models:
            models["roberta"] = rb.load(args.device)
        return rb.score(*models["roberta"], texts)

    def detoxify(texts):
        if "detoxify" not in models:
            models["detoxify"] = dc.load(args.device)
        m = models["detoxify"]
        s = dc.score(m, texts)
        return pd.DataFrame({f"dx_{c}": s[c] for c in m.class_names})

    for step in args.plan.split(","):
        name, plat, *rev = step.split(":")
        fn = {"roberta": roberta, "detoxify": detoxify}[name]
        part = ext[ext["platform"] == plat].reset_index(drop=True)
        folder = OUT / f"{name}_new"
        folder.mkdir(parents=True, exist_ok=True)
        starts = list(range(0, len(part), args.shard))
        t0, done = time.time(), 0
        for k in (reversed(starts) if rev else starts):
            dest = folder / f"{plat}_{k // args.shard:05d}.parquet"
            if dest.exists():
                continue
            chunk = part.iloc[k:k + args.shard]
            res = fn(chunk["text"].tolist())
            res.insert(0, "index", chunk["index"].to_numpy())
            if dest.exists():                    # another worker finished it meanwhile
                continue
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            res.to_parquet(tmp, index=False)
            tmp.replace(dest)
            done += len(chunk)
            n_done = len(list(folder.glob(f"{plat}_*.parquet")))
            print(f"{name} {plat} {n_done}/{len(starts)} shards  "
                  f"{done / (time.time() - t0):.0f}/s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
