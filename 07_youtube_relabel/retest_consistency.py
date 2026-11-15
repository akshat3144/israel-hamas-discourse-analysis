# -*- coding: utf-8 -*-
"""
Test-retest consistency of the new YouTube labels.

The same comment text often appears more than once under a video. Two copies that
sit at least 50 rows apart in the label file were labelled in different requests,
with the same video context, so their agreement measures how stable the labeller is.
Mirrors 06_revision/annotation_reliability.py (texts of 20 to 2,000 characters,
whitespace and case normalised, all four labels).

Run:  python 07_youtube_relabel/retest_consistency.py
Out:  06_revision/outputs/youtube_retest.json
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
MIN_GAP = 50

with open(ROOT / "css_yt_labels_dates" / "youtube_relabeled.jsonl", encoding="utf-8") as f:
    lab = pd.DataFrame([json.loads(line) for line in f if line.strip()])
lab["pos"] = range(len(lab))
text = pd.read_parquet(ROOT / "data" / "youtube_merged.parquet", columns=["id", "text"])
lab = lab.merge(text, on="id")
lab["t"] = lab["text"].str.lower().str.split().str.join(" ")
lab = lab[lab["t"].str.len().between(20, 2000)]

pairs = []
for _, s in lab.groupby(["video_id", "t"]):
    if len(s) < 2:
        continue
    s = s.sort_values("pos")
    a = s.iloc[0]
    later = s[s["pos"] - a["pos"] >= MIN_GAP]
    if len(later):
        b = later.iloc[0]
        pairs.append((a["Label"], b["Label"], a["Confidence"], b["Confidence"]))
p = pd.DataFrame(pairs, columns=["a", "b", "ca", "cb"])
hi = p[(p["ca"] == "High") & (p["cb"] == "High")]


def stats(d):
    return {"n_pairs": int(len(d)), "agreement_pct": round(float((d["a"] == d["b"]).mean() * 100), 1),
            "kappa": round(float(cohen_kappa_score(d["a"], d["b"])), 3)}


res = {"all_confidence": stats(p), "high_confidence": stats(hi), "min_rows_apart": MIN_GAP}
(ROOT / "06_revision" / "outputs" / "youtube_retest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
