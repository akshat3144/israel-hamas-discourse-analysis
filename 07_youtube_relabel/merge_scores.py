# -*- coding: utf-8 -*-
"""
Assemble RoBERTa and Detoxify scores for the rebuilt YouTube corpus.

A comment's tone and toxicity scores depend only on its text, so the scores from the
first run are reused for comments that were already in the corpus (matched through the
comment id, because the row index changed) and only comments new to the corpus are
scored again (build_youtube_corpus.py writes them to data/to_score.parquet):

  python 06_revision/roberta_score_corpus.py  --text data/to_score.parquet --out 06_revision/outputs/roberta_new
  python 06_revision/detoxify_score_corpus.py --text data/to_score.parquet --out 06_revision/outputs/detoxify_new

Writes, keyed by the new row index, one shard per instrument for the YouTube comments
(study period and pre-war) and one for the pre-war Reddit comments, into the shard
folders every analysis script reads.

Run:  python 07_youtube_relabel/merge_scores.py            (YouTube)
      python 07_youtube_relabel/merge_scores.py --with-reddit  (also pre-war Reddit, once scored)
"""
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "06_revision" / "outputs"


def shards(folder, plat):
    files = glob.glob(str(OUT / folder / f"{plat}_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates("index")


yt = pd.concat([pd.read_parquet(OUT / f, columns=["index", "id"])
                for f in ("youtube_window_clean.parquet", "prewar_youtube.parquet")], ignore_index=True)
old_index = pd.read_parquet(ROOT / "data" / "youtube_merged_with_old_labels.parquet",
                            columns=["id", "old_index"]).dropna(subset=["old_index"])
old_index["old_index"] = old_index["old_index"].astype("int64")
yt = yt.merge(old_index, on="id", how="left")
reddit_pre = pd.read_parquet(OUT / "prewar_reddit.parquet", columns=["index"])

import sys
WITH_REDDIT = "--with-reddit" in sys.argv
for name in ("roberta", "detoxify"):
    old = shards(f"{name}_youtube_v1", "youtube").rename(columns={"index": "old_index"})
    new = shards(f"{name}_new", "youtube")
    reused = yt.dropna(subset=["old_index"]).merge(old, on="old_index").drop(columns=["old_index", "id"])
    fresh = yt[yt["old_index"].isna()][["index"]].merge(new, on="index")
    y = pd.concat([reused, fresh], ignore_index=True)
    assert y["index"].is_unique and len(y) == len(yt), (name, len(y), len(yt))
    for f in glob.glob(str(OUT / name / "youtube_*.parquet")):
        Path(f).unlink()
    y.to_parquet(OUT / name / "youtube_relabel.parquet", index=False)

    if not WITH_REDDIT:
        print(f"{name}: YouTube {len(y):,} ({len(reused):,} reused, {len(fresh):,} new)")
        continue
    r = reddit_pre.merge(shards(f"{name}_new", "reddit"), on="index")
    assert len(r) == len(reddit_pre), (name, len(r), len(reddit_pre))
    r.to_parquet(OUT / name / "reddit_prewar.parquet", index=False)
    print(f"{name}: YouTube {len(y):,} ({len(reused):,} reused, {len(fresh):,} new) | "
          f"Reddit pre-war {len(r):,}")
