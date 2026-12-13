# -*- coding: utf-8 -*-
"""
User-level reply mixing on Reddit and YouTube (WebSci version, Figure 4).

Same definitions as the Reddit reply network in network_homophily.py:

  * users with >= 3 comments, each assigned their most frequent stance
  * one edge per reply between two such users (self-replies and automated accounts excluded)
  * mixing matrix: row = replier stance, column = stance of the user replied to (row %)
  * expected same-stance rate = share of that stance among all reply targets

Reply edges come from reply_mixing_platforms.py. The Reddit results are checked
against outputs/network_homophily.json (field reddit_matches_network_homophily).

Run:  python 06_revision/user_reply_mixing.py
Out:  06_revision/outputs/user_reply_mixing.json  (drawn by make_figs.py as figs/f04_reply_mixing.png)
"""
import json
from pathlib import Path

import pandas as pd

import reply_mixing_platforms as rmp

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
STANCES = ["P", "I", "N"]


def user_level(c, rep):
    # comment-level reply edges, filtered as in rmp.analyse()
    e = rep[rep["author"].map(rmp.is_real_user) & (rep["author"] != rep["t_author"])].copy()
    e = e[e["Label"].isin(STANCES) & e["t_label"].isin(STANCES)]
    # user stance profiles, as in rmp.analyse() and network_homophily.py
    cu = c[c["author"].map(rmp.is_real_user)]
    counts = cu.groupby(["author", "Label"]).size().unstack(fill_value=0).reindex(columns=STANCES, fill_value=0)
    active = counts[counts.sum(1) >= 3]
    dom = active.idxmax(axis=1)
    ue = e[e["author"].isin(dom.index) & e["t_author"].isin(dom.index)]
    src, dst = ue["author"].map(dom), ue["t_author"].map(dom)
    mix = pd.crosstab(src, dst).reindex(index=STANCES, columns=STANCES, fill_value=0)
    row_pct = mix.div(mix.sum(axis=1), axis=0) * 100
    target_share = dst.value_counts(normalize=True).reindex(STANCES).fillna(0)
    per = {}
    for s in STANCES:
        n = int((src == s).sum())
        per[s] = {"n_replies": n,
                  "n_users": int((dom == s).sum()),
                  "observed": round(float((dst[src == s] == s).mean()), 4) if n else None,
                  "expected": round(float(target_share[s]), 4)}
    return {"n_active_users": int(len(active)), "n_edges": int(len(ue)),
            "newman_r": round(rmp.newman_r(src.to_numpy(), dst.to_numpy()), 4),
            "cross_share_partisan": round(rmp.cross_share(src.to_numpy(), dst.to_numpy()), 4),
            "mixing_counts": {r: {k: int(v) for k, v in mix.loc[r].items()} for r in STANCES},
            "mixing_row_pct": {r: {k: round(float(v), 2) for k, v in row_pct.loc[r].items()} for r in STANCES},
            "per_stance": per}


def main():
    out = {}
    c, rep = rmp.reddit_edges()
    out["reddit"] = user_level(c, rep)
    c, rep, _ = rmp.youtube_edges()
    out["youtube"] = user_level(c, rep)

    # the Reddit results must equal the reply network in network_homophily.json
    ref = json.load(open(OUT / "network_homophily.json", encoding="utf-8"))
    ok = out["reddit"]["n_edges"] == ref["n_edges"] and abs(out["reddit"]["newman_r"] - ref["newman_assortativity"]) < 1e-3
    for r in STANCES:          # ref stores mixing_row_pct as {column: {row: pct}}
        for k in STANCES:
            ok &= abs(out["reddit"]["mixing_row_pct"][r][k] - ref["mixing_row_pct"][k][r]) < 0.01
        ok &= abs(out["reddit"]["per_stance"][r]["expected"] - ref["per_stance"][r]["expected"]) < 1e-3
    out["reddit_matches_network_homophily"] = bool(ok)

    (OUT / "user_reply_mixing.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
