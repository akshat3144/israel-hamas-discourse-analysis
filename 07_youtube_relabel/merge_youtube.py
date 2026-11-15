# -*- coding: utf-8 -*-
"""
Build one complete YouTube comment table for relabelling.

The raw scrape (yt_raw/youtube_war_comments.csv) already contains the Aug-Sep 2023
backfill, so the backfill file is used only to flag those rows. What was never done
is joining the video metadata, which the relabelling prompt needs: every comment
gets its video's title, description and channel.

Comment times exist only as YouTube's relative strings ("2 years ago"), so they are
kept verbatim and parsed into an age bucket; video_date is the reliable date.

Run:  python 07_youtube_relabel/merge_youtube.py
Out:  data/youtube_merged.parquet                  the file to relabel (no old labels)
      data/youtube_merged_with_old_labels.parquet  reference copy with the old
                                                   high-confidence P/I/N labels
      07_youtube_relabel/merge_summary.json
Both parquet files are gitignored: they contain comment text.
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "00_data_collection_and_labeling" / "yt_raw"
OUT = ROOT / "data" / "youtube_merged.parquet"
OUT_WITH_OLD = ROOT / "data" / "youtube_merged_with_old_labels.parquet"
SUMMARY = Path(__file__).resolve().parent / "merge_summary.json"
WAR_START = pd.Timestamp("2023-10-07")


def age_bucket(rel):
    """'2 years ago (edited)' -> ('year', 2); unparseable -> (None, None)."""
    m = re.match(r"\s*(\d+)\s+(second|minute|hour|day|week|month|year)s?\s+ago", str(rel))
    return (m.group(2), int(m.group(1))) if m else (None, None)


# ------------------------------------------------------------------ comments
c = pd.read_csv(RAW / "youtube_war_comments.csv", dtype=str, keep_default_na=False)
backfill = pd.read_csv(RAW / "youtube_war_comments_aug_sep_2023.csv", dtype=str,
                       keep_default_na=False, usecols=["comment_id"])
assert c["comment_id"].is_unique, "duplicate comment ids in the raw scrape"
assert set(backfill["comment_id"]) <= set(c["comment_id"]), "backfill not inside main file"

c = c.rename(columns={"comment_id": "id", "parent_comment_id": "parent_id",
                      "comment_text": "text", "comment_published_at": "published_relative",
                      "votes": "likeCount"})
c["edited"] = c["published_relative"].str.contains("edited", case=False)
c[["age_unit", "age_value"]] = pd.DataFrame(c["published_relative"].map(age_bucket).tolist(),
                                            index=c.index)
c["likeCount"] = pd.to_numeric(c["likeCount"].str.replace(",", ""), errors="coerce").fillna(0).astype(int)
c["source_file"] = c["id"].isin(set(backfill["comment_id"])).map({True: "aug_sep_2023", False: "main"})
c = c.drop(columns=["comment_updated_at"])

# ------------------------------------------------------------------ metadata
m = pd.read_csv(RAW / "youtube_video_metadata.csv", dtype=str, keep_default_na=False)
assert m["video_id"].is_unique
m = m.rename(columns={"title": "video_title", "description": "video_description",
                      "published_at": "video_published_at"})
d = c.merge(m[["video_id", "video_title", "video_description", "channel_id",
               "channel_title", "video_published_at"]], on="video_id", how="left",
            validate="many_to_one")
assert d["video_title"].notna().all(), "comment without video metadata"
d["video_date"] = pd.to_datetime(d["video_published_at"].str[:10])
d["period"] = (d["video_date"] >= WAR_START).map({True: "war", False: "pre_war"})

# ------------------------------------------------------------------ old labels
old = pd.read_csv(ROOT / "data" / "youtube_labeled.csv", dtype=str, keep_default_na=False,
                  usecols=["id", "index", "Label"]).drop_duplicates("id")
d = d.merge(old.rename(columns={"Label": "old_label", "index": "old_index"}),
            on="id", how="left", validate="one_to_one")

d.to_parquet(OUT_WITH_OLD, index=False)        # reference copy, for comparison only
d = d.drop(columns=["old_index", "old_label"])
d.to_parquet(OUT, index=False)                 # the file to relabel: no old labels

# ------------------------------------------------------------------ summary
pre = d[d["period"] == "pre_war"]
summary = {
    "rows": int(len(d)), "videos": int(d["video_id"].nunique()),
    "by_period": d["period"].value_counts().to_dict(),
    "videos_by_period": d.groupby("period")["video_id"].nunique().to_dict(),
    "by_source_file": d["source_file"].value_counts().to_dict(),
    "video_date_range": [str(d["video_date"].min().date()), str(d["video_date"].max().date())],
    "pre_war_age_buckets": (pre["age_value"].astype("Int64").astype(str) + " "
                            + pre["age_unit"].fillna("?")).value_counts().to_dict(),
    "unparsed_relative_dates": int(d["age_unit"].isna().sum()),
    "empty_text": int((d["text"].str.strip() == "").sum()),
    "empty_description_videos": int((m["video_description"].str.strip() == "").sum()),
    "same_video_author_text_duplicates": int(d.duplicated(["video_id", "author", "text"]).sum()),
}
SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(f"\nwrote {OUT}")
