# -*- coding: utf-8 -*-
"""
Score the new YouTube stance labels against the three-annotator gold standard.

The 135 YouTube validation comments were labelled by three annotators (majority vote
is the gold standard; 06_revision/validation). They were sampled by the labels of the
first run, so here they serve as a fixed set of human-labelled comments on which the
first-run labels and the new labels can be compared like for like.

Reports, for the new labels and for the first run:
  * agreement with the gold standard over all four classes (P, I, N, R);
  * for the labels that enter the analytic corpus (high-confidence P/I/N): the share the
    annotators judged irrelevant, and stance accuracy on the rest;
  * how the comments the annotators judged irrelevant were labelled;
  * the confusion matrix on high-confidence stance labels (used by the error-correction check).

Run:  python 07_youtube_relabel/validate_new_labels.py
Out:  06_revision/outputs/youtube_label_validation.json
      06_revision/outputs/youtube_validation_items.csv   (item, comment id, gold, old and new labels)
"""
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VAL = ROOT / "06_revision" / "validation"
OUT = ROOT / "06_revision" / "outputs"
STANCES = ["P", "I", "N"]


def majority(row):
    vals = [v for v in row if isinstance(v, str)]
    c = Counter(vals).most_common()
    return vals[0] if len(c) > 1 and c[0][1] == c[1][1] else c[0][0]


def norm(s):
    return re.sub(r"\W+", "", str(s)).lower()


# ------------------------------------------------------------------ gold standard
ann = {}
for f in sorted(VAL.glob("annotator_*.xlsx")):
    a = pd.read_excel(f, sheet_name="Annotate", header=3)
    ann[f.stem.split("annotator_", 1)[-1]] = a.set_index("item_id")["human_label"].astype(str).str.strip().str.upper()
A = pd.DataFrame(ann)
gold = A.apply(majority, axis=1).rename("gold")

key = pd.read_csv(VAL / "validation_key.csv")
blind = pd.read_csv(VAL / "validation_blind.csv", keep_default_na=False)
y = key[key["platform"] == "youtube"].merge(blind[["item_id", "text", "context_video_id"]], on="item_id")
y = y.join(gold, on="item_id").rename(columns={"model_label": "old_label", "confidence": "old_confidence"})

# ------------------------------------------------------------------ item -> comment id
# the sampling frame was an earlier export whose rows are shifted by a few positions in
# places, so each item is matched on video and text, nearest position breaking ties
m = pd.read_parquet(ROOT / "data" / "youtube_merged.parquet", columns=["id", "video_id", "text"])
m["pos"] = range(len(m))
m["k"] = m["video_id"] + "|" + m["text"].map(norm)
cands = m.groupby("k")["pos"].apply(list)
ids = m["id"].to_numpy()


def find(r):
    c = cands.get(r["context_video_id"] + "|" + norm(r["text"]))
    return None if c is None else ids[min(c, key=lambda p: abs(p - r["row_index"]))]


y["id"] = y.apply(find, axis=1)
unmatched = int(y["id"].isna().sum())
y = y.dropna(subset=["id"])

with open(ROOT / "css_yt_labels_dates" / "youtube_relabeled.jsonl", encoding="utf-8") as f:
    wanted = set(y["id"])
    new = pd.DataFrame([d for d in map(json.loads, f) if d["id"] in wanted])
y = y.merge(new[["id", "Label", "Confidence"]].rename(columns={"Label": "new_label", "Confidence": "new_confidence"}), on="id")
y[["item_id", "id", "gold", "old_label", "old_confidence", "new_label", "new_confidence"]].to_csv(
    OUT / "youtube_validation_items.csv", index=False)


# ------------------------------------------------------------------ scoring
def report(d, label, conf):
    kept = d[d[label].isin(STANCES) & (d[conf] == "High")]            # what enters the corpus
    kept_rel = kept[kept["gold"].isin(STANCES)]
    rel = d[d["gold"].isin(STANCES)]
    irr = d[d["gold"] == "R"]
    return {
        "n": int(len(d)),
        "agreement_4class": round(float((d[label] == d["gold"]).mean()), 3),
        "stance_accuracy_gold_relevant": round(float((rel[label] == rel["gold"]).mean()), 3),
        "n_gold_relevant": int(len(rel)),
        "kept_n": int(len(kept)),
        "kept_irrelevant_pct": round(float((kept["gold"] == "R").mean() * 100), 1),
        "kept_stance_accuracy": round(float((kept_rel[label] == kept_rel["gold"]).mean()), 3),
        "kept_n_relevant": int(len(kept_rel)),
        "gold_irrelevant_n": int(len(irr)),
        "gold_irrelevant_labelled": irr[label].value_counts().to_dict(),
        "gold_irrelevant_kept_pct": round(float((irr[label].isin(STANCES) & (irr[conf] == "High")).mean() * 100), 1),
        "kept_confusion_gold_rows": pd.crosstab(kept_rel["gold"], kept_rel[label]).reindex(
            index=STANCES, columns=STANCES, fill_value=0).to_dict("index"),
        "kept_accuracy_by_gold": {s: round(float((kept_rel.loc[kept_rel["gold"] == s, label] == s).mean()), 3)
                                  for s in STANCES},
    }


def tiers(d, label, conf):
    """Does the confidence filter earn its place? Stance accuracy by confidence tier."""
    out = {}
    d = d[d[label].isin(STANCES)]
    for name, s in (("high", d[d[conf] == "High"]), ("medium_low", d[d[conf] != "High"])):
        rel = s[s["gold"].isin(STANCES)]
        out[name] = {"n": int(len(s)), "irrelevant_pct": round(float((s["gold"] == "R").mean() * 100), 1),
                     "stance_accuracy": round(float((rel[label] == rel["gold"]).mean()), 3),
                     "n_relevant": int(len(rel))}
    return out


reddit = key[key["platform"] == "reddit"].join(gold, on="item_id")
new_r = y[y["new_label"] == "R"]
res = {"items_matched": int(len(y)), "items_unmatched": unmatched,
       "confidence_filter": {"reddit": tiers(reddit, "model_label", "confidence"),
                             "youtube": tiers(y, "new_label", "new_confidence")},
       "new_irrelevant": {"n": int(len(new_r)), "gold": new_r["gold"].value_counts().to_dict()},
       "gold_relevant_labelled_irrelevant_pct": round(float(
           (y.loc[y["gold"].isin(STANCES), "new_label"] == "R").mean() * 100), 1),
       "gold_neutral_labelled_irrelevant": [int((y.loc[y["gold"] == "N", "new_label"] == "R").sum()),
                                            int((y["gold"] == "N").sum())],
       "gold_distribution": y["gold"].value_counts().to_dict(),
       "new": report(y, "new_label", "new_confidence"),
       "old": report(y.assign(old_confidence=y["old_confidence"].replace({"LowMed": "Medium"})),
                     "old_label", "old_confidence"),
       "new_label_by_confidence": pd.crosstab(y["new_label"], y["new_confidence"]).to_dict()}
(OUT / "youtube_label_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
