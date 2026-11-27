# -*- coding: utf-8 -*-
"""
Daily comment volume with major events of the war (WebSci version, Figure 1).

Daily counts by exact posting time, smoothed as a centred 3-day rolling mean, from the
start of the pre-war baseline (7 Aug 2023) to the end of the study period (7 May 2024).
Event dates follow the CBS News timeline of the war (Ferris and Lyons, updated
8 Oct 2024); only events that coincide with a peak in the data are marked.

Run:  python 06_revision/make_timeline_events.py
Out:  websci_submission/figs/f11_timeline_events.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "06_revision" / "outputs"
DEST = ROOT / "websci_submission" / "figs" / "f11_timeline_events.png"

START, END, WAR = pd.Timestamp("2023-08-07"), pd.Timestamp("2024-05-07"), pd.Timestamp("2023-10-07")
PLAT = {"reddit": ("Reddit", "#3498db", ["prewar_reddit", "reddit_window_clean"]),
        "youtube": ("YouTube", "#e74c3c", ["prewar_youtube", "youtube_window_clean"])}
# (date, label, series the label points at, label position as (days offset, y in thousands))
EVENTS = [
    ("2023-10-07", "Oct 7: Hamas-led attack\non Israel", "reddit", (-55, 8.2)),
    ("2023-10-17", "Oct 17: Al-Ahli\nhospital explosion", "youtube", (-55, 5.0)),
    ("2023-10-28", "Oct 28: Israeli ground\nforces enter Gaza", "reddit", (22, 10.6)),
    ("2024-01-11", "Jan 11: ICJ genocide\ncase hearings", "reddit", (-4, 7.6)),
    ("2024-04-13", "Apr 13: Iran attacks\nIsrael", "reddit", (-34, 6.9)),
]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.alpha": 0.3})

series = {}
for key, (_, _, files) in PLAT.items():
    t = pd.concat([pd.to_datetime(pd.read_parquet(OUT / f"{f}.parquet", columns=["created_time"])["created_time"])
                   for f in files])
    d = t.dt.floor("D").value_counts().sort_index()
    d = d.reindex(pd.date_range(START, END, freq="D"), fill_value=0)
    series[key] = d.rolling(3, center=True).mean() / 1000

fig, ax = plt.subplots(figsize=(7.0, 2.5))
ax.axvspan(START, WAR, color="#95a5a6", alpha=0.15, lw=0)
ax.text(START + pd.Timedelta(days=3), 10.9, "Pre-war baseline", fontsize=7, va="top", color="#555555")
for key, (label, color, _) in PLAT.items():
    ax.plot(series[key].index, series[key].values, color=color, lw=1.1, label=label)

for date, text, key, (dx, y) in EVENTS:
    x = pd.Timestamp(date)
    window = series[key][x - pd.Timedelta(days=1): x + pd.Timedelta(days=4)]
    px = window.idxmax()
    ax.annotate(text, xy=(px, window.max()), xytext=(x + pd.Timedelta(days=dx), y),
                fontsize=6.6, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#333333", lw=0.6))

ax.set_xlim(START, END)
ax.set_ylim(0, 11.2)
ax.set_ylabel("comments per day (thousands)")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.legend(frameon=False, loc="upper right")
DEST.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(DEST)
print("wrote", DEST)
