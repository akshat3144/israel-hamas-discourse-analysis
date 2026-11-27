# -*- coding: utf-8 -*-
"""
Relabel the YouTube comments with Llama-3.3-70B-Instruct, with video context.

Same model, temperature, batch size, guidelines and labels as the Reddit labelling.
What changed from the first YouTube run:
  * each comment is shown with its video's title, description and channel (the first
    run sent only a video ID);
  * relevance is decided from the comment itself before stance, because video context
    alone made the model give stances to off-topic comments;
  * Likes are read from the right column, and the output limit fits a full batch.

Comments are sent 50 at a time, grouped by video so each video's context is written
once per batch. Results are appended after every batch, so the run can be stopped
and restarted with the same command without losing work.

Usage
  python 07_youtube_relabel/label_youtube_final.py --limit 200     # quick test
  python 07_youtube_relabel/label_youtube_final.py                 # full run

Settings come from .env (see .env.example).
"""
import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI

HERE = Path(__file__).resolve().parent.parent
load_dotenv(HERE / ".env")

API_KEY = os.getenv("NVIDIA_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
MODEL = os.getenv("LLM_MODEL", "meta/llama-3.3-70b-instruct")
TEMPERATURE = float(os.getenv("LABEL_TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.getenv("LABEL_MAX_TOKENS", "4096"))
BATCH_SIZE = int(os.getenv("LABEL_BATCH_SIZE", "50"))
RPM = float(os.getenv("REQUESTS_PER_MINUTE", "35"))
CONCURRENCY = int(os.getenv("CONCURRENCY", "8"))
MAX_RETRIES = int(os.getenv("LABEL_MAX_RETRIES", "8"))
PROMPT_VERSION = "youtube_v2_context_relevance_first"

TITLE_CHARS, DESC_CHARS, COMMENT_CHARS = 300, 500, 500   # as for Reddit post title/body/comment

# Identical to the Reddit labelling script (label_reddit.py), so both platforms are
# labelled against the same definitions.
GUIDELINES = """
    ANNOTATION GUIDELINES FOR ISRAEL-GAZA WAR DISCOURSE

    Objective: Label each datapoint with its corresponding stance towards the Israel-Gaza conflict.

    STANCE LABELS:

    P = Supports Palestine
    - Advocates for Palestinian rights, interests, or perspectives
    - Supports Palestinian statehood, sovereignty, self-determination, independence, and equality
    - Criticizes Israel's actions or policies towards Palestinians
    - Examples:
      * "Hamas wanted to negotiate the week of the 7th. USA/Israel said no."
      * "Not all Palestinians support Hamas. However, being able to express it leads to death in Gaza."
      * "It is more than just Israel. It is the imperialist countries, too, including the United States."

    I = Supports Israel
    - Supportive of Israel's interests, security, and rights
    - Backs Israel's sovereignty, territorial integrity, and protection of citizens
    - Supports Israel's right to defend itself and ensure survival
    - Examples:
      * "It's the ultimate gaslighting to blame Israel for people deciding to be terrorists."
      * "Israel doesn't occupy Gaza, for the past 18 years. They pulled settlers and military out in 2005."
      * "Thank you Israel. Taking the garbage out now so we don't have to in 5 years."

    N = Neutral/Unclear Stance
    - Impartial or ambiguous viewpoint
    - No definitive position favoring either Palestinian or Israeli side
    - Lacks sufficient information or intentionally avoids partisanship
    - Presents balanced views or asks questions without taking sides
    - Examples:
      * "There's a pretty large difference between engineers making nuclear weapons vs. random Israeli civilians."
      * "All I ask is for my legitimate questions to be legitimately answered."

    R = Irrelevant / Not Related
    - Not related to the Israel-Gaza conflict
    - Off-topic, spam, jokes, memes, or unrelated discussions
    - Generic political or social commentary without reference to the conflict
    - Too vague to determine relevance
    - Examples:
        * "This subreddit has gone downhill lately."
        * "I just got a new phone today!"
        * "Politics is always messy everywhere."

    IMPORTANT INSTRUCTIONS:
    - Evaluate based on context, tone, and content
    - Consider nuances and subtleties in language
    - Avoid assumptions or bias
    - Some datapoints may be incomplete (part of ongoing conversation)

    Provide labels in JSON format with fields: "Label" (must be P, I, N, or R), "Confidence", "Reasoning"
    """

RELEVANCE_RULE = """RELEVANCE COMES FIRST:
- Decide whether each comment is relevant (P, I or N) or irrelevant (R) from the
  COMMENT TEXT ITSELF. A comment that does not itself refer to the conflict, its
  people, places, events or the sides involved is R, even though the video is about
  the conflict. Do not assume a comment is about the conflict because its video is.
- Only for comments that are relevant, use the video title and description to
  understand what the comment is reacting to, and decide its stance (P, I or N)."""


def clip(value, n):
    s = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    s = " ".join(s.split())
    return s[:n] if s else "N/A"


def build_prompt(records):
    vids, video_lines = {}, []
    for r in records:
        if r["video_id"] not in vids:
            vids[r["video_id"]] = f"V{len(vids) + 1}"
            video_lines += [f"\n=== Video {vids[r['video_id']]} ===",
                            f"Channel: {clip(r['channel_title'], 100)}",
                            f"Video Title: {clip(r['video_title'], TITLE_CHARS)}",
                            f"Video Description: {clip(r['video_description'], DESC_CHARS)}"]
    lines = [f"""You are an expert annotator analyzing discourse about the Israel-Hamas war on YouTube.

{GUIDELINES}

{RELEVANCE_RULE}

Analyze the following {len(records)} YouTube comments and provide labels for each.

For each item, consider:
- The comment text
- The video it was posted under (title, description and channel)
- Engagement (likes)

Videos:"""] + video_lines + ["\nComments to analyze:"]
    for i, r in enumerate(records):
        lines += [f"\n--- Item {i} (Video {vids[r['video_id']]}) ---",
                  f"Comment: {clip(r['text'], COMMENT_CHARS)}",
                  f"Likes: {r['likeCount']}"]
    lines.append(f"""

Respond with a JSON array containing exactly {len(records)} objects, one for each item analyzed above,
using the item numbers 0 to {len(records) - 1}. Each object should have this structure:
{{
    "index": <the item number>,
    "Label": "<P or I or N or R>",
    "Confidence": "<High/Medium/Low>",
    "Reasoning": "<brief explanation of why this label was chosen>"
}}

IMPORTANT:
- Label must be EXACTLY one of: P, I, N, or R
- P = Supports Palestine
- I = Supports Israel
- N = Neutral/Unclear Stance
- R = Irrelevant / Not Related

Respond ONLY with the JSON array, no additional text.""")
    return "\n".join(lines)


class RateLimiter:
    """Spread request starts evenly so the per-minute limit is never hit."""

    def __init__(self, rpm):
        self.interval = 60.0 / rpm
        self.next_slot = time.monotonic()
        self.lock = asyncio.Lock()

    async def wait(self):
        async with self.lock:
            slot = max(time.monotonic(), self.next_slot)
            self.next_slot = slot + self.interval
        await asyncio.sleep(max(0.0, slot - time.monotonic()))


def parse_json_array(text):
    text = text.strip()
    start, end = text.find("["), text.rfind("]")
    for cand in (text, text[start:end + 1] if start != -1 and end > start else ""):
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                out = json.loads(attempt, strict=False)
                if isinstance(out, list):
                    return out
            except Exception:
                pass
    return None


async def label_batch(client, limiter, records):
    prompt = build_prompt(records)
    n = len(records)
    for attempt in range(1, MAX_RETRIES + 1):
        await limiter.wait()
        try:
            resp = await client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            items = parse_json_array(resp.choices[0].message.content or "")
            if items is None:
                raise ValueError("response is not a JSON array")
            got = {}
            for it in items:
                try:
                    i, label = int(it["index"]), str(it.get("Label", "")).strip().upper()
                except Exception:
                    continue
                if 0 <= i < n and label in {"P", "I", "N", "R"}:
                    got[i] = (label, str(it.get("Confidence", "")).strip(),
                              str(it.get("Reasoning", "")).strip())
            if len(got) != n:
                raise ValueError(f"got {len(got)} valid labels for {n} comments")
            return [{"id": r["id"], "video_id": r["video_id"], "Label": got[i][0],
                     "Confidence": got[i][1], "Reasoning": got[i][2], "model": MODEL,
                     "prompt_version": PROMPT_VERSION} for i, r in enumerate(records)]
        except Exception as e:
            msg = str(e)
            wait = min(60, 2 ** attempt) + random.random()
            if "429" in msg or "rate" in msg.lower():
                wait = max(wait, 30)
            print(f"    retry {attempt}/{MAX_RETRIES} in {wait:.0f}s: {msg[:120]}", flush=True)
            await asyncio.sleep(wait)
    raise RuntimeError("batch failed after all retries")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(HERE / "data" / "youtube_merged.parquet"))
    ap.add_argument("--out", default=str(HERE / "css_yt_labels_dates" / "youtube_relabeled.jsonl"))
    ap.add_argument("--limit", type=int, help="label at most this many comments (for a test)")
    args = ap.parse_args()
    if not API_KEY:
        raise SystemExit("NVIDIA_API_KEY is missing: copy .env.example to .env and fill it in")

    cols = ["id", "video_id", "text", "likeCount", "video_title", "video_description", "channel_title"]
    df = pd.read_parquet(args.input, columns=cols)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    df = df[~df["id"].isin(done)].sort_values("video_id", kind="stable")
    if args.limit:
        df = df.head(args.limit)

    records = df.to_dict("records")
    batches = [records[i:i + BATCH_SIZE] for i in range(0, len(records), BATCH_SIZE)]
    print(f"model {MODEL} | {len(done):,} already done | {len(records):,} to label in "
          f"{len(batches):,} batches | {RPM:g} requests/min", flush=True)
    if not batches:
        return

    client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=300)
    limiter, sem, lock = RateLimiter(RPM), asyncio.Semaphore(CONCURRENCY), asyncio.Lock()
    failed_path = out.with_suffix(".failed.jsonl")
    state = {"ok": 0, "failed": 0, "start": time.time()}

    async def run(batch):
        async with sem:
            try:
                rows = await label_batch(client, limiter, batch)
                async with lock:
                    with open(out, "a", encoding="utf-8") as f:
                        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                    state["ok"] += 1
            except Exception as e:
                async with lock:
                    with open(failed_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"ids": [r["id"] for r in batch], "error": str(e)}) + "\n")
                    state["failed"] += 1
            n = state["ok"] + state["failed"]
            if n % 20 == 0 or n == len(batches):
                rate = n / max(1e-9, time.time() - state["start"]) * 60
                print(f"  {n:,}/{len(batches):,} batches | failed {state['failed']} | "
                      f"~{(len(batches) - n) / max(rate, 1e-9) / 60:.1f} h left", flush=True)

    await asyncio.gather(*(run(b) for b in batches))
    print(f"done: {state['ok']:,} batches written to {out}; {state['failed']} failed. "
          "Rerun the same command until it says 0 to label.")


if __name__ == "__main__":
    asyncio.run(main())
