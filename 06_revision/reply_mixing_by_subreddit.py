# -*- coding: utf-8 -*-
"""
Reply mixing within each subreddit (full Reddit reply network).

For every reply between two users with at least three comments (each given their most
frequent stance), the subreddit is that of the reply. Per subreddit: number of replies
between partisans, the share that cross the divide, and the stance mix of the users.

Run:  python 06_revision/reply_mixing_by_subreddit.py
Out:  06_revision/outputs/reply_mixing_by_subreddit.json
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
STANCES = ["P", "I", "N"]


def is_real_user(name):
    s = str(name)
    if s in {"[deleted]", "[removed]", "AutoModerator"}:
        return False
    return not (s.endswith("ModTeam") or s.endswith("Bot") or s.endswith("-bot"))


r = pd.read_parquet(OUT / "reddit_window_clean.parquet",
                    columns=["index", "author_name", "parent_id", "Label", "subreddit"])
r = r.merge(pd.read_csv(ROOT / "data" / "reddit_labeled.csv", usecols=["index", "comment_id"]), on="index")
ru = r[r["author_name"].map(is_real_user)]
counts = (ru.groupby(["author_name", "Label"]).size().unstack(fill_value=0)
          .reindex(columns=STANCES, fill_value=0))
active = counts.index[counts.sum(axis=1) >= 3]
dom = counts.loc[active].idxmax(axis=1)

cid2author = dict(zip("t1_" + ru["comment_id"].astype(str), ru["author_name"]))
rep = ru[ru["parent_id"].astype(str).str.startswith("t1_")].copy()
rep["parent_author"] = rep["parent_id"].map(cid2author)
rep = rep.dropna(subset=["parent_author"])
rep = rep[rep["parent_author"] != rep["author_name"]]
rep["src"], rep["dst"] = rep["author_name"].map(dom), rep["parent_author"].map(dom)
rep = rep.dropna(subset=["src", "dst"])

res = {}
for sub, d in rep.groupby("subreddit"):
    part = d[d["src"].isin(["P", "I"]) & d["dst"].isin(["P", "I"])]
    users = pd.Index(d["author_name"]).union(pd.Index(d["parent_author"]))
    mix = dom.reindex(users).value_counts(normalize=True).reindex(STANCES).fillna(0)
    # expected crossing if repliers chose whom to answer at random among the partisan
    # targets of the same subreddit: 1 - sum_s P(src=s) P(dst=s)
    ps = part["src"].value_counts(normalize=True)
    pd_ = part["dst"].value_counts(normalize=True)
    expected = 1 - sum(ps.get(s, 0) * pd_.get(s, 0) for s in ["P", "I"])
    res[sub] = {"replies": int(len(d)), "partisan_replies": int(len(part)),
                "cross_share_partisan": round(float((part["src"] != part["dst"]).mean() * 100), 1),
                "cross_share_expected": round(float(expected * 100), 1),
                "user_stance_pct": (mix * 100).round(1).to_dict()}
    print(f"{sub:24s} replies {len(d):>7,}  partisan {len(part):>7,}  cross {res[sub]['cross_share_partisan']:5.1f}%"
          f"  expected {res[sub]['cross_share_expected']:5.1f}%  users {res[sub]['user_stance_pct']}")
allp = rep[rep["src"].isin(["P", "I"]) & rep["dst"].isin(["P", "I"])]
res["all"] = {"partisan_replies": int(len(allp)), "cross_share_partisan": round(float((allp["src"] != allp["dst"]).mean() * 100), 1)}
print("all", res["all"])
(OUT / "reply_mixing_by_subreddit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
