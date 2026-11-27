# -*- coding: utf-8 -*-
"""
Test render: the Reddit reply network between users, coloured by main stance.

Same network as network_homophily.py (users with at least three comments, each given
their most frequent stance; an edge joins two users who replied to each other). The
drawing shows the most active users, laid out with a force-directed layout.

Run:  python 06_revision/make_reply_network_fig.py [n_users]
Out:  06_revision/figs/f12_reply_network.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
STANCES = ["P", "I", "N"]
COLORS = {"P": "#2ecc71", "I": "#3498db", "N": "#95a5a6"}
NAMES = {"P": "Pro-Palestine", "I": "Pro-Israel", "N": "Neutral"}
N_USERS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
SEED = 42


def is_real_user(name):
    s = str(name)
    if s in {"[deleted]", "[removed]", "AutoModerator"}:
        return False
    return not (s.endswith("ModTeam") or s.endswith("Bot") or s.endswith("-bot"))


r = pd.read_parquet(OUT / "reddit_window_clean.parquet",
                    columns=["index", "author_name", "parent_id", "Label", "subreddit"])
cid = pd.read_csv(ROOT / "data" / "reddit_labeled.csv", usecols=["index", "comment_id"])
r = r.merge(cid, on="index", how="left")
ru = r[r["author_name"].map(is_real_user)]

counts = (ru.groupby(["author_name", "Label"]).size().unstack(fill_value=0)
          .reindex(columns=STANCES, fill_value=0))
active = counts.index[counts.sum(axis=1) >= 3]
dom = counts.loc[active].idxmax(axis=1)

cid2author = dict(zip("t1_" + ru["comment_id"].astype(str), ru["author_name"]))
rep = ru[ru["parent_id"].astype(str).str.startswith("t1_")].copy()
rep["parent_author"] = rep["parent_id"].map(cid2author)
rep = rep.dropna(subset=["parent_author"])
rep = rep[(rep["parent_author"] != rep["author_name"])
          & rep["author_name"].isin(dom.index) & rep["parent_author"].isin(dom.index)]
w = rep.groupby(["author_name", "parent_author"]).size().reset_index(name="w")

G = nx.Graph()
for a, b, k in w.itertuples(index=False):
    if G.has_edge(a, b):
        G[a][b]["weight"] += k
    else:
        G.add_edge(a, b, weight=k)
print(f"full network: {G.number_of_nodes():,} users, {G.number_of_edges():,} links")

top = sorted(G.degree(weight="weight"), key=lambda x: -x[1])[:N_USERS]
H0 = G.subgraph([u for u, _ in top])
keep = max(nx.connected_components(H0), key=len)
# rebuild with sorted nodes and edges so the layout does not depend on hash order
H = nx.Graph()
H.add_nodes_from(sorted(keep))
H.add_edges_from(sorted((min(a, b), max(a, b)) for a, b in H0.subgraph(keep).edges()))
same = sum(dom[a] == dom[b] for a, b in H.edges())
print(f"drawn: {H.number_of_nodes():,} users, {H.number_of_edges():,} links, "
      f"{same / H.number_of_edges() * 100:.1f}% of links within a stance")
for s in STANCES:
    nodes = [u for u in H if dom[u] == s]
    print(f"  {NAMES[s]}: {len(nodes)} users")

pos = nx.spring_layout(H, k=0.6 / (H.number_of_nodes() ** 0.5), iterations=200, seed=SEED, weight=None)
fig, ax = plt.subplots(figsize=(3.4, 3.2), dpi=300)
nx.draw_networkx_edges(H, pos, ax=ax, width=0.15, alpha=0.18, edge_color="#7f8c8d")
for s in ["N", "I", "P"]:
    nodes = [u for u in H if dom[u] == s]
    nx.draw_networkx_nodes(H, pos, nodelist=nodes, node_size=4, node_color=COLORS[s],
                           linewidths=0, ax=ax, label=NAMES[s])
# label each region by the subreddit where its users comment most
home = ru[ru["author_name"].isin(set(H.nodes()))].groupby("author_name")["subreddit"].agg(lambda x: x.mode().iloc[0])
groups = {"r/IsraelPalestine": ["IsraelPalestine"], "r/Palestine and\nr/AskMiddleEast": ["Palestine", "AskMiddleEast"],
          "r/Israel": ["Israel"]}
xs = [p[0] for p in pos.values()]
ys = [p[1] for p in pos.values()]
cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
for label, subs in groups.items():
    members = [u for u in H if home.get(u) in subs]
    x = sum(pos[u][0] for u in members) / len(members)
    y = sum(pos[u][1] for u in members) / len(members)
    print(f"  {label.replace(chr(10), ' ')}: {len(members)} users centred at ({x:.2f}, {y:.2f})")
    # place the label beyond the group's centre, away from the centre of the drawing
    dx, dy = x - cx, y - cy
    norm = max((dx ** 2 + dy ** 2) ** 0.5, 1e-9)
    lx, ly = x + 0.42 * dx / norm, y + 0.42 * dy / norm
    ax.annotate(label, xy=(x, y), xytext=(lx, ly), fontsize=6, ha="center", va="center",
                fontweight="bold", arrowprops=dict(arrowstyle="-", color="#333333", lw=0.5),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#555555", lw=0.4, alpha=0.9))
ax.margins(0.12)
ax.legend(frameon=False, fontsize=6.5, markerscale=2.5, loc="lower left")
ax.set_axis_off()
dest = HERE / "figs" / "f12_reply_network.png"
fig.savefig(dest, bbox_inches="tight")
print("wrote", dest)
