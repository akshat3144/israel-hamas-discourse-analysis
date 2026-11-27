# -*- coding: utf-8 -*-
"""
Fetch the exact posting time of every YouTube comment from the YouTube Data API.

The scrape kept only YouTube's relative strings ("2 years ago"), which cannot tell
whether a comment was posted before, during or after the study period. The API's
comments.list endpoint returns snippet.publishedAt (original posting time, unchanged
by edits) for up to 50 comment IDs per call, at 1 quota unit per call. The free
quota is 10,000 units a day per Google Cloud project, so the ~16,000 calls needed
take two days. The script saves after every call and stops cleanly when the daily
quota runs out; run the same command again after the quota resets (midnight US
Pacific time) and it continues where it stopped.

Only the comment ID and its posting time are stored (YouTube's API terms limit
keeping other API data). Comments deleted since the scrape come back empty and are
recorded as not_found.

Usage
  python 07_youtube_relabel/fetch_comment_dates.py              # fetch (repeat on day 2)
  python 07_youtube_relabel/fetch_comment_dates.py --summary    # when finished: coverage report

Needs YOUTUBE_API_KEY in .env (see .env.example).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent.parent
load_dotenv(HERE / ".env")
API_KEY = os.getenv("YOUTUBE_API_KEY")
URL = "https://www.googleapis.com/youtube/v3/comments"
IDS_PER_CALL = 50
DATA = HERE / "data" / "youtube_merged.parquet"
OUT = HERE / "css_yt_labels_dates" / "comment_dates.csv"
SUMMARY = HERE / "css_yt_labels_dates" / "comment_dates_summary.json"

PRE_WAR_START, WAR_START, WINDOW_END = "2023-08-07", "2023-10-07", "2024-05-08"


def fetch(ids):
    """{id: publishedAt} for the IDs that still exist. Raises QuotaExceeded."""
    params = {"part": "snippet", "id": ",".join(ids), "key": API_KEY,
              "fields": "items(id,snippet/publishedAt)"}
    for attempt in range(1, 8):
        r = requests.get(URL, params=params, timeout=60)
        if r.status_code == 200:
            return {it["id"]: it["snippet"]["publishedAt"] for it in r.json().get("items", [])}
        reason = ""
        try:
            reason = r.json()["error"]["errors"][0]["reason"]
        except Exception:
            pass
        if r.status_code == 403 and reason in ("quotaExceeded", "dailyLimitExceeded"):
            raise QuotaExceeded()
        if r.status_code in (400, 403):
            raise SystemExit(f"API error {r.status_code} ({reason}): {r.text[:300]}")
        time.sleep(min(60, 2 ** attempt))          # 5xx or transient: back off and retry
    raise SystemExit("API kept failing; check the key and network, then rerun")


class QuotaExceeded(Exception):
    pass


def summary():
    d = pd.read_parquet(DATA, columns=["id", "period"])
    got = pd.read_csv(OUT, dtype=str, keep_default_na=False)
    d = d.merge(got, on="id", how="left")
    t = pd.to_datetime(d["published_at"].replace("", None), utc=True, errors="coerce")
    bucket = pd.Series("not_fetched_yet", index=d.index)
    bucket[d["status"] == "not_found"] = "not_found (deleted)"
    bucket[t < PRE_WAR_START] = "before 7 Aug 2023"
    bucket[(t >= PRE_WAR_START) & (t < WAR_START)] = "pre-war: 7 Aug to 6 Oct 2023"
    bucket[(t >= WAR_START) & (t < WINDOW_END)] = "war: 7 Oct 2023 to 7 May 2024"
    bucket[t >= WINDOW_END] = "after 7 May 2024"
    res = {"comments": int(len(d)),
           "by_posting_period": bucket.value_counts().to_dict(),
           "by_video_period_and_posting_period": pd.crosstab(d["period"], bucket).to_dict()}
    SUMMARY.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="report coverage when finished")
    args = ap.parse_args()
    if args.summary:
        return summary()
    if not API_KEY:
        raise SystemExit("YOUTUBE_API_KEY is missing: copy .env.example to .env and fill it in")

    ids = pd.read_parquet(DATA, columns=["id"])["id"].tolist()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT, dtype=str, usecols=["id"])["id"])
    todo = [i for i in ids if i not in done]
    calls = (len(todo) + IDS_PER_CALL - 1) // IDS_PER_CALL
    print(f"{len(done):,} done, {len(todo):,} to fetch in {calls:,} calls "
          f"(free quota: 10,000 calls per day)", flush=True)

    new_file = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["id", "published_at", "status"])
        for k in range(calls):
            chunk = todo[k * IDS_PER_CALL:(k + 1) * IDS_PER_CALL]
            try:
                found = fetch(chunk)
            except QuotaExceeded:
                print(f"\nDaily quota used up after {k:,} calls this run. Progress is saved; "
                      "run the same command again after midnight US Pacific time.")
                sys.exit(0)
            for cid in chunk:
                w.writerow([cid, found.get(cid, ""), "ok" if cid in found else "not_found"])
            f.flush()
            if (k + 1) % 500 == 0:
                print(f"  {k + 1:,}/{calls:,} calls", flush=True)
    print("All comments fetched. Now run:  python 07_youtube_relabel/fetch_comment_dates.py --summary")


if __name__ == "__main__":
    main()
