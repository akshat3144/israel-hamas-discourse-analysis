# -*- coding: utf-8 -*-
"""
Thread homophily on both platforms, with a chance baseline.

Same definition as core_stats.py: users with at least three comments get their most
frequent stance; a thread (Reddit post, YouTube video) gets the most frequent stance of
its comments; a user's thread homophily is the share of their threads whose stance
matches their own. The baseline is the share expected if users chose threads without
regard to stance: for users of stance s, the share of all (active user, thread) pairs
whose thread stance is s.

Run:  python 06_revision/thread_homophily.py
Out:  06_revision/outputs/thread_homophily.json
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"
STANCES = ["P", "I", "N"]


def is_real_user(name):
    s = str(name)
    if s in {"[deleted]", "[removed]", "AutoModerator", "None", ""}:
        return False
    return not (s.endswith("ModTeam") or s.endswith("Bot") or s.endswith("-bot"))


def homophily(df, user, thread):
    df = df[df[user].map(is_real_user)]
    counts = (df.groupby([user, "Label"]).size().unstack(fill_value=0)
              .reindex(columns=STANCES, fill_value=0))            # ties go to P, then I, as in core_stats
    totals = counts.sum(axis=1)
    active = totals[totals >= 3].index
    dom = counts.loc[active].idxmax(axis=1)
    tstance = df.groupby(thread)["Label"].agg(lambda x: x.mode().iloc[0])
    pairs = df[df[user].isin(active)].drop_duplicates([user, thread])[[user, thread]]
    pairs["t"] = pairs[thread].map(tstance)
    pairs["u"] = pairs[user].map(dom)
    pairs["match"] = pairs["t"] == pairs["u"]
    per_user = pairs.groupby(user)["match"].mean()
    stance_of = dom.reindex(per_user.index)
    base = pairs["t"].value_counts(normalize=True)
    return {
        "n_active_users": int(len(active)),
        "n_threads": int(pairs[thread].nunique()),
        "mean": round(float(per_user.mean()), 4),
        "pct_above_0.8": round(float((per_user > 0.8).mean() * 100), 2),
        "by_stance": {s: {"n_users": int((stance_of == s).sum()),
                          "observed": round(float(per_user[stance_of == s].mean()), 4),
                          "expected": round(float(base.get(s, 0.0)), 4)} for s in STANCES},
        "thread_stance_share": {s: round(float(base.get(s, 0.0)), 4) for s in STANCES},
    }


res = {
    "reddit": homophily(pd.read_parquet(OUT / "reddit_window_clean.parquet",
                                        columns=["author_name", "post_id", "Label"]), "author_name", "post_id"),
    "youtube": homophily(pd.read_parquet(OUT / "youtube_window_clean.parquet",
                                         columns=["author", "video id", "Label"]), "author", "video id"),
}
(OUT / "thread_homophily.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
