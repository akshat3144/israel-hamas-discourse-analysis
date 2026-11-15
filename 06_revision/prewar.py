# -*- coding: utf-8 -*-
"""
Before the war and during it: the two months before 7 October 2023 against the
study period, on each platform.

Both periods use comments dated by their own posting time and the same rule for
entering the corpus (high-confidence P/I/N labels; automated Reddit accounts removed).
For each platform and period: corpus size, stance shares, the share of negative
comments and the stance-tone association (RoBERTa and VADER), and toxicity by stance.
YouTube's pre-war sample is small (comments on a handful of videos), so it is reported
with its size and number of videos and should be read as descriptive.

Run:  python 06_revision/prewar.py   (after 07_youtube_relabel/merge_scores.py)
Out:  06_revision/outputs/prewar.json
"""
import glob
import json
from pathlib import Path

import pandas as pd

from rq1_tone import cramers_v

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
STANCES = ["P", "I", "N"]
T = 0.5
FILES = {("reddit", "pre_war"): "prewar_reddit", ("reddit", "war"): "reddit_window_clean",
         ("youtube", "pre_war"): "prewar_youtube", ("youtube", "war"): "youtube_window_clean"}


def scores(plat):
    tox = pd.concat([pd.read_parquet(x) for x in glob.glob(str(OUT / "detoxify" / f"{plat}_*.parquet"))])
    rb = pd.concat([pd.read_parquet(x) for x in glob.glob(str(OUT / "roberta" / f"{plat}_*.parquet"))])
    return (tox.drop_duplicates("index")[["index", "dx_toxicity"]]
            .merge(rb.drop_duplicates("index")[["index", "rb_score", "rb_label"]], on="index"))


def describe(d):
    part = d["Label"].isin(["P", "I"])
    return {
        "n": int(len(d)),
        "stance_pct": (d["Label"].value_counts(normalize=True).reindex(STANCES) * 100).round(1).to_dict(),
        "pct_negative": round(float((d["rb_label"] == "negative").mean() * 100), 1),
        "pct_negative_by_stance": {s: round(float((d.loc[d.Label == s, "rb_label"] == "negative").mean() * 100), 1)
                                   for s in STANCES},
        "mean_tone_by_stance": {s: round(float(d.loc[d.Label == s, "rb_score"].mean()), 3) for s in STANCES},
        "cramers_v_roberta": round(cramers_v(d["Label"], d["rb_label"]), 3),
        "cramers_v_vader": round(cramers_v(d["Label"], d["vader_label"]), 3),
        "pct_toxic": round(float((d["dx_toxicity"] >= T).mean() * 100), 1),
        "mean_toxicity_by_stance": {s: round(float(d.loc[d.Label == s, "dx_toxicity"].mean()), 3) for s in STANCES},
        "partisan_minus_neutral_toxicity": round(float(d.loc[part, "dx_toxicity"].mean()
                                                       - d.loc[~part, "dx_toxicity"].mean()), 3),
    }


res = {}
for plat in ("reddit", "youtube"):
    sc = scores(plat)
    res[plat] = {}
    for period in ("pre_war", "war"):
        d = pd.read_parquet(OUT / f"{FILES[(plat, period)]}.parquet")
        d = d[d["Label"].isin(STANCES)].drop_duplicates("index").merge(sc, on="index")
        res[plat][period] = describe(d)
        if plat == "youtube":
            res[plat][period]["n_videos"] = int(d["video id"].nunique())
        r = res[plat][period]
        print(f"{plat:8s} {period:8s} n={r['n']:>9,}  stance {r['stance_pct']}  neg {r['pct_negative']}% "
              f"{r['pct_negative_by_stance']}  V={r['cramers_v_roberta']}  toxic {r['pct_toxic']}% "
              f"{r['mean_toxicity_by_stance']}")

def composition(pre, war):
    """How much of the change between periods is due to the change in stance mix:
    pre-war rates within each stance, reweighted to the wartime stance mix."""
    out = {}
    for key, by in (("pct_negative", "pct_negative_by_stance"), ("mean_toxicity", "mean_toxicity_by_stance")):
        def overall(r):
            return sum(r["stance_pct"][s] / 100 * r[by][s] for s in STANCES)
        reweighted = sum(war["stance_pct"][s] / 100 * pre[by][s] for s in STANCES)
        a, b = overall(pre), overall(war)
        out[key] = {"pre_war": round(a, 3), "pre_war_at_war_mix": round(reweighted, 3), "war": round(b, 3),
                    "share_of_change_from_mix": round((reweighted - a) / (b - a), 3)}
    return out


res["reddit"]["composition"] = composition(res["reddit"]["pre_war"], res["reddit"]["war"])
print("reddit composition:", res["reddit"]["composition"])

with open(OUT / "prewar.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
