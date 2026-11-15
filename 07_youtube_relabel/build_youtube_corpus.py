# -*- coding: utf-8 -*-
"""
Build the YouTube analytic corpus from the relabelled comments and their exact dates.

Inputs
  data/youtube_merged.parquet                    all 797,927 scraped comments + video metadata
  css_yt_labels_dates/youtube_relabeled.jsonl    stance label, confidence and reasoning per comment
  css_yt_labels_dates/comment_dates.csv          exact posting time from the YouTube Data API

A comment enters the analytic corpus under the same rule as Reddit: posted between
7 October 2023 and 7 May 2024 (now by its own timestamp, not its video's), labelled
Pro-Palestine, Pro-Israel or Neutral, with high confidence. Comments deleted since the
scrape have no timestamp and are left out. VADER and TextBlob are applied exactly as in
02_emotional_tone_analysis/scripts/sentiment_analysis.py.

The comments posted in the two months before the war (7 August to 6 October 2023) are
written separately for both platforms, for the pre-war comparison.

Run:  python 07_youtube_relabel/build_youtube_corpus.py
Out:  06_revision/outputs/youtube_window.parquet, youtube_window_clean.parquet
      06_revision/outputs/youtube_period_all_labels.parquet   every in-period comment, all labels
      06_revision/outputs/prewar_youtube.parquet, prewar_reddit.parquet
      data/to_score.parquet            text of comments that still need RoBERTa and Detoxify
      07_youtube_relabel/corpus_summary.json
"""
import json
from pathlib import Path

import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "06_revision" / "outputs"
SRC = ROOT / "css_yt_labels_dates"
PRE_START, WAR_START, END = (pd.Timestamp(t) for t in ("2023-08-07", "2023-10-07", "2024-05-08"))
STANCES = ["P", "I", "N"]
vader = SentimentIntensityAnalyzer()


def is_bot(n):
    s = str(n)
    return (s in {"[deleted]", "[removed]", "AutoModerator"}
            or s.endswith("ModTeam") or s.endswith("Bot") or s.endswith("-bot"))


def add_sentiment(d):
    """VADER (+-0.05) and TextBlob (+-0.1) scores and labels, as in the original pipeline."""
    text = d["text"].fillna("").astype(str)
    blank = text.str.strip() == ""
    vc = text.map(lambda t: vader.polarity_scores(t)["compound"]).where(~blank, 0.0)
    tb = text.map(lambda t: TextBlob(t).sentiment)
    d["vader_compound"] = vc
    d["vader_label"] = vc.map(lambda c: "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral")
    d["textblob_polarity"] = tb.map(lambda s: s.polarity).where(~blank, 0.0)
    d["textblob_subjectivity"] = tb.map(lambda s: s.subjectivity).where(~blank, 0.0)
    d["textblob_label"] = d["textblob_polarity"].map(
        lambda p: "positive" if p > 0.1 else "negative" if p < -0.1 else "neutral")
    d["word_count"] = text.str.split().str.len()
    d["text_std"] = text
    return d


# ------------------------------------------------------------------ assemble
m = pd.read_parquet(ROOT / "data" / "youtube_merged.parquet")
m["index"] = range(len(m))                                  # stable row id used by the score shards
with open(SRC / "youtube_relabeled.jsonl", encoding="utf-8") as f:
    lab = pd.DataFrame([json.loads(line) for line in f if line.strip()])
dates = pd.read_csv(SRC / "comment_dates.csv", dtype=str, keep_default_na=False)
assert lab["id"].is_unique and dates["id"].is_unique
assert set(lab["id"]) == set(m["id"]) == set(dates["id"]), "labels or dates do not cover the corpus"

d = m.merge(lab[["id", "Label", "Confidence", "Reasoning"]], on="id", validate="one_to_one")
d = d.merge(dates, on="id", validate="one_to_one")
d["created_time"] = pd.to_datetime(d["published_at"].replace("", None), utc=True,
                                   errors="coerce").dt.tz_localize(None)
d["time_anchor"] = d["created_time"]
d = d.rename(columns={"video_id": "video id"})

in_period = d["created_time"].between(WAR_START, END, inclusive="left")
pre_war = d["created_time"].between(PRE_START, WAR_START, inclusive="left")
keep = d["Label"].isin(STANCES) & (d["Confidence"] == "High")

COLS = ["index", "id", "Label", "text", "likeCount", "created_time", "video_date", "video id",
        "author", "vader_compound", "vader_label", "textblob_polarity", "textblob_subjectivity",
        "textblob_label", "word_count", "time_anchor", "text_std"]

y = add_sentiment(d[in_period & keep].copy())[COLS]
y.to_parquet(REV / "youtube_window.parquet", index=False)
y.to_parquet(REV / "youtube_window_clean.parquet", index=False)   # no automated accounts to remove
d.loc[in_period, ["index", "id", "video id", "Label", "Confidence", "text"]].rename(
    columns={"video id": "video_id"}).to_parquet(REV / "youtube_period_all_labels.parquet", index=False)
yp = add_sentiment(d[pre_war & keep].copy())[COLS]
yp.to_parquet(REV / "prewar_youtube.parquet", index=False)

# ------------------------------------------------------------------ Reddit before the war
r = pd.read_csv(ROOT / "02_emotional_tone_analysis" / "outputs" / "reddit_with_sentiment.csv",
                usecols=["index", "Label", "self_text", "author_name", "created_time",
                         "vader_compound", "vader_label", "textblob_polarity",
                         "textblob_subjectivity", "textblob_label"])
r["created_time"] = pd.to_datetime(r["created_time"], errors="coerce")
rp = r[r["Label"].isin(STANCES) & r["created_time"].between(PRE_START, WAR_START, inclusive="left")
       & ~r["author_name"].map(is_bot)].copy()
rp.to_parquet(REV / "prewar_reddit.parquet", index=False)

# ------------------------------------------------------------------ what still needs scoring
# scores from the first run are keyed by the old row index, so they are matched through
# the comment id (score_merge.py); only comments new to the corpus are scored again
old = pd.read_parquet(ROOT / "data" / "youtube_merged_with_old_labels.parquet",
                      columns=["id", "old_index"]).dropna(subset=["old_index"])
new_ids = ~y["id"].isin(set(old["id"]))
to_score = pd.concat([
    y.loc[new_ids, ["index", "text"]].assign(platform="youtube"),
    yp.loc[~yp["id"].isin(set(old["id"])), ["index", "text"]].assign(platform="youtube"),
    rp[["index", "self_text"]].rename(columns={"self_text": "text"}).assign(platform="reddit"),
], ignore_index=True)[["platform", "index", "text"]]
to_score["text"] = to_score["text"].astype(str)
to_score.to_parquet(ROOT / "data" / "to_score.parquet", index=False, compression="zstd")

# ------------------------------------------------------------------ summary
meta = ROOT / "data" / "youtube_relabels_raw.parquet"       # run metadata of the label file
summary = {
    "comments_collected": int(len(d)), "videos_collected": int(d["video id"].nunique()),
    "deleted_since_scrape": int((d["status"] != "ok").sum()),
    "posted_before_7_oct_2023": int((d["created_time"] < WAR_START).sum()),
    "posted_after_7_may_2024": int((d["created_time"] >= END).sum()),
    "posted_in_study_period": int(in_period.sum()),
    "in_period_label_pct": (d.loc[in_period, "Label"].value_counts(normalize=True) * 100).round(2).to_dict(),
    "in_period_irrelevant": int((in_period & (d["Label"] == "R")).sum()),
    "in_period_stance_not_high_confidence": int((in_period & d["Label"].isin(STANCES) & ~keep).sum()),
    "analytic_corpus": int(len(y)), "analytic_videos": int(y["video id"].nunique()),
    "analytic_by_stance": y["Label"].value_counts().reindex(STANCES).to_dict(),
    "analytic_already_scored": int((~new_ids).sum()), "analytic_new_to_score": int(new_ids.sum()),
    "label_models": (pd.read_parquet(meta, columns=["model"])["model"].value_counts().to_dict()
                     if meta.exists() else "not recorded in the label file"),
    "pre_war_youtube_posted": int(pre_war.sum()), "pre_war_youtube_high_confidence_stance": int(len(yp)),
    "pre_war_youtube_videos": int(yp["video id"].nunique()),
    "pre_war_reddit": int(len(rp)), "pre_war_reddit_by_stance": rp["Label"].value_counts().reindex(STANCES).to_dict(),
    "to_score": to_score["platform"].value_counts().to_dict(),
}
(Path(__file__).resolve().parent / "corpus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
