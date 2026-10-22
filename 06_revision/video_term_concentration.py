# -*- coding: utf-8 -*-
"""
How concentrated are the YouTube stance classifier's important terms in a few videos?

The paper says part of what a YouTube stance classifier learns is which video a
comment sits under, which cannot transfer to another platform. This checks that
claim for the terms permutation importance ranks highest (ml_stance.py): for each,
the number of comments and videos it appears in, and the share of its comments
that come from its three most frequent videos. Generic terms are spread across
hundreds of videos; video-specific ones are not.

Run:  python 06_revision/video_term_concentration.py   (after ml_stance.py)
Out:  06_revision/outputs/video_term_concentration.json
"""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

ml = json.load(open(OUT / "ml_stance.json", encoding="utf-8"))
terms = [w for w, _ in ml["permutation_importance"]["youtube"]["top_features"]]
terms += ["free", "allah"]          # generic slogan terms, for comparison

y = pd.read_parquet(OUT / "youtube_window_clean.parquet", columns=["video id", "text_std"])
res = {"n_comments": int(len(y)), "n_videos": int(y["video id"].nunique()), "terms": {}}

for w in terms:
    hit = y["text_std"].str.contains(r"\b" + re.escape(w) + r"\b", case=False, regex=True, na=False)
    if not hit.any():
        continue
    per_video = y.loc[hit, "video id"].value_counts()
    res["terms"][w] = {"n_comments": int(hit.sum()), "n_videos": int(per_video.size),
                       "top3_video_share_pct": round(float(per_video.iloc[:3].sum() / hit.sum() * 100), 1)}
    print(f"  {w:16s} comments={hit.sum():6,}  videos={per_video.size:5,}  "
          f"top-3 share={res['terms'][w]['top3_video_share_pct']:5.1f}%")

with open(OUT / "video_term_concentration.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(f"\nSaved -> {OUT / 'video_term_concentration.json'}")
