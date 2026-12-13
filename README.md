# Israel–Hamas Discourse Analysis - A Comparative Study of Reddit and YouTube

A computational social-science study of online political discourse around the
Israel–Hamas conflict, comparing how two platforms with very different
architectures - **Reddit** (threaded, debate-centric) and **YouTube**
(media-centric, reply-light) - shape public conversation. The project covers the
**entire pipeline**: large-scale data collection, LLM-assisted stance labeling,
cleaning, five analysis modules, and a revision pipeline answering three research
questions about emotional tone and toxicity, topics and vocabulary, and
polarization and interaction structure.

> **Scale:** a raw crawl of ~3.08M Reddit comments and 797,927 YouTube comments on
> 2,050 videos. The manuscript analyses **1,256,131** comments: 1,004,629 Reddit and
> **251,502 YouTube** (on 1,815 videos). Reddit is restricted to comments posted from
> 7 October 2023 to 7 May 2024 with automated accounts removed. YouTube was
> relabelled after the scrape and is restricted to high-confidence P/I/N comments
> whose exact posting time (from the YouTube Data API) falls in the same period.
> The first YouTube labelling run is superseded.

---

## Table of Contents

1. [Research Questions](#research-questions)
2. [Key Findings](#key-findings)
3. [What Is Released Here](#what-is-released-here)
4. [Repository Layout](#repository-layout)
5. [The Full Data Pipeline](#the-full-data-pipeline)
   - [Stage 0 · Overview diagram](#stage-0--overview)
   - [Stage 1 · Reddit collection (Arctic Shift)](#stage-1--reddit-collection-arctic-shift)
   - [Stage 2 · Reddit preprocessing](#stage-2--reddit-preprocessing)
   - [Stage 3 · YouTube collection](#stage-3--youtube-collection)
   - [Stage 4 · YouTube preprocessing](#stage-4--youtube-preprocessing)
   - [Stage 5 · LLM stance labeling](#stage-5--llm-stance-labeling)
   - [Stage 6 · Final datasets](#stage-6--final-datasets)
6. [Annotation Guidelines (stance labels)](#annotation-guidelines-stance-labels)
7. [Final Dataset Schemas](#final-dataset-schemas)
8. [Analysis Modules (01–05)](#analysis-modules-0105)
9. [Setup](#setup)
10. [How to Run](#how-to-run)
11. [Methodology Details](#methodology-details)
12. [Configuration (.env)](#configuration-env)
13. [Tech Stack](#tech-stack)
14. [Limitations &amp; Ethics](#limitations--ethics)
15. [Authors, Citation, License](#authors-citation-license)

---

## Research Questions

| RQ            | Question                                                      | Module                         |
| ------------- | ------------------------------------------------------------- | ------------------------------ |
| **RQ1** | How do emotional tone and toxicity differ between platforms and stances, and are they the same phenomenon? | `02_emotional_tone_analysis`, `05_toxicity_analysis` |
| **RQ2** | What distinct topics and lexical choices characterise each platform and stance? | `03_topics_and_narratives`   |
| **RQ3** | Do users cluster into same-stance interaction, and is stance encoded in platform-specific language? | `04_echo_chambers`           |

Sentiment and toxicity were separate questions in an earlier draft; because they
overlap, the manuscript studies them jointly as RQ1. Module `05_toxicity_analysis`
therefore feeds RQ1 rather than a question of its own.

**Stance labels (used throughout):** `P` = Pro-Palestine · `I` = Pro-Israel · `N` = Neutral.
(`R` = Irrelevant is used during labeling and then filtered out - see [Stage 5](#stage-5--llm-stance-labeling).)

---

## Key Findings

From the manuscript, computed by `06_revision/` over the study-period, bot-filtered
corpus. The `01_`-`05_` notebooks explore the full labelled corpus and may differ
in scope; see [Which pipeline produces the paper's numbers](#which-pipeline-produces-the-papers-numbers).

- **Affective tone is politicised on Reddit, only weakly coupled to stance on
  YouTube.** With RoBERTa, the sentiment instrument closest to human labels, both
  Reddit partisan camps are strongly negative and neutrals far less so (Cramer's
  V = 0.210), while on YouTube the stances sit much closer together (V = 0.064,
  3.3 times weaker). The VADER and human-label contrasts, and the month-by-month
  check, are in `06_revision/outputs/` and the manuscript. The paper makes no claim
  that Reddit is more negative overall.
- **Toxicity is not strong negativity.** Scored with Detoxify on all 1.26M
  comments, 17.8% of Reddit and 6.9% of YouTube comments are toxic. Of negative
  comments, 23.9% are toxic on Reddit and 11.5% on YouTube, so most negative
  comments are not toxic on either platform.
- **Vocabulary splits by platform, not just by stance.** Reddit argues in political
  and legal terms, YouTube in devotional and slogan terms, with a large
  Hindi/Urdu and Arabic-script stream absent from the Reddit sample.
- **Co-presence and interaction give opposite answers.** Thread co-membership puts
  homophily at 0.643, a textbook echo chamber. The user-user reply graph for the
  *same users* gives 0.406, below chance and disassortative (Newman r = -0.184
  against a degree-preserving null centred on zero), with 62.4% of partisan
  replies crossing the divide. On YouTube, 54.0% of single replies between
  partisans cross the divide, against 47.6% under a within-video shuffle (z = 32),
  so partisans cross somewhat more than the video's audience predicts.
  `06_revision/thread_homophily.py` gives thread (post or video) homophily with a
  chance baseline on both platforms. On both platforms cross-stance replies are
  more negative but not more toxic than that negativity accounts for.
- **Stance classifiers transfer poorly across platforms.** Macro-F1 is 0.628
  (Reddit to Reddit), 0.611 (YouTube to YouTube), 0.456 (Reddit to YouTube) and
  0.469 (YouTube to Reddit). The mean transfer gap is 0.157 raw and 0.162
  length-matched, so it reflects vocabulary rather than comment length.

### Label quality

Three annotators independently labelled a stratified 270-comment sample blind
(Krippendorff's alpha = 0.796). Against that gold standard the automated labels are
**0.836** accurate on Reddit. The rebuilt YouTube labels (Llama-3.3-70B with each
comment shown alongside its video's channel, title and description) reach **0.800**
on high-confidence kept labels (n = 55), up from 0.618 in the first run, and 9.8%
of kept comments are judged irrelevant, down from 15.6%. High-confidence
test-retest agreement is 79.5% (kappa 0.707). The manuscript reports this in full
(`validate_new_labels.py`, `retest_consistency.py`).

The same 270 comments were also labelled for **sentiment** by two annotators, with a
third adjudicating disagreements (Cohen's kappa = 0.78). Against those labels
RoBERTa is the most accurate sentiment instrument (accuracy 0.68), ahead of VADER
(0.52) and TextBlob (0.32), which is why RoBERTa is the paper's primary tone
measure.

---

## What Is Released Here

Everything needed to check or rerun the analysis, but **not the comment corpora
themselves**.

| Released | What it is |
| --- | --- |
| `06_revision/outputs/*.json` | the computed results behind every figure, table and number in the manuscript |
| `06_revision/validation/` | the 270-item human validation set: blind sheets, the three annotators' stance responses, the key, and the sentiment labels (`sentiment_labels*.csv`) |
| `06_revision/figs/` | every figure in the paper |
| `00_data_collection_and_labeling/` | collection scripts, the LLM labelling pipeline, and the annotation guidelines |
| `00_.../outputs/youtube_video_index.csv` | index of the YouTube videos |
| `01_`–`07_` | all analysis code and notebooks |

**Not released: the Reddit and YouTube comment corpora, and video titles and
descriptions.** Both platforms' terms of service restrict republishing user
content, and the YouTube API Services Developer Policies restrict sharing and
retention of video metadata, in neither case with an exception for research.

This is a deliberate choice rather than an omission. The collection code in
`00_data_collection_and_labeling/` rebuilds both corpora from their original
sources, `youtube_video_index.csv` carries the ids needed to re-fetch the video
titles and descriptions, and every intermediate result is published above, so
the reported numbers can be checked without the raw text.

---

## Repository Layout

```
israel_hamas_discourse_analysis/
│
├── 00_data_collection_and_labeling/        ← raw collection, cleaning, LLM labeling
│   ├── ANNOTATION_GUIDELINES.md            stance label definitions (P/I/N/R)
│   ├── reddit_raw_data/
│   │   ├── posts/      r_<subreddit>_posts.jsonl      (5 subreddits, Arctic Shift)
│   │   └── comments/   r_<subreddit>_comments.jsonl   (5 subreddits, Arctic Shift)
│   ├── notebooks/                          Kaggle-developed preprocessing notebooks
│   │   ├── 00_reddit_posts_preprocessing.ipynb
│   │   ├── 01_reddit_comments_preprocessing.ipynb
│   │   ├── 02_reddit_merge_datasets.ipynb
│   │   ├── 03_reddit_data_preprocessing.ipynb
│   │   ├── 04_youtube_data_preprocessing.ipynb
│   │   ├── 05_reddit_json_preprocessing.ipynb
│   │   └── 06_youtube_json_preprocessing.ipynb
│   ├── scripts/
│   │   ├── prepare_reddit_batches.py        split CSV → 50-row labeling batches
│   │   ├── prepare_youtube_batches.py
│   │   ├── label_reddit.py                  async LLM stance labeling (Llama 3.3 70B)
│   │   ├── label_youtube.py                 first YouTube run (superseded by 07_youtube_relabel/label_youtube_final.py)
│   │   └── youtube-comment-scraper/         YouTube collection toolkit (API + scrape)
│   │       ├── yt_scrape_optimized.py       primary: API search + HTML/AJAX comment scrape
│   │       ├── ytb_comment_scraper.py       earlier web-scraper variant
│   │       ├── resume_comments.py           resume scraping from existing metadata
│   │       ├── backfill_aug_sep_2023.py     extend window back to Aug–Sep 2023
│   │       ├── fetch_transcripts.py         captions via youtube-transcript-api
│   │       ├── fix_comments_date_csv.py     original relative-date conversion (superseded by API dates)
│   │       └── runner.py
│   └── outputs/                             intermediate + labeled artifacts (gitignored)
│
├── 01_data_preparation/                     Cleaning & EDA
│   ├── data_preprocessing.ipynb            type conversion → final data/ (documentation)
│   ├── exploratory_analysis.ipynb          EDA: quality, stance, length, engagement, time
│   ├── scripts/eda_analysis.py
│   └── main.py
│
├── 02_emotional_tone_analysis/              RQ1 - Sentiment
│   ├── sentiment_analysis.ipynb            VADER + TextBlob, stats tests, exports sentiment CSVs
│   ├── scripts/{sentiment_analysis,statistical_tests}.py
│   └── outputs/                            reddit_with_sentiment.csv, youtube_with_sentiment.csv
│
├── 03_topics_and_narratives/                RQ2 - Topics
│   ├── topic_analysis.ipynb                LDA + NMF, word frequency, TF-IDF, word clouds
│   ├── scripts/{topic_modeling,generate_wordclouds}.py
│   └── outputs/
│
├── 04_echo_chambers/                        RQ3 - Polarization
│   ├── network_analysis.ipynb              OLS, readability, homophily, network, ML stance model
│   ├── scripts/{advanced_analysis,structural_temporal_analysis,network_analysis,ml_stance_classification}.py
│   └── outputs/
│
├── 05_toxicity_analysis/                    RQ1 - Toxicity
│   ├── toxicity_assessment.ipynb           Google Perspective API toxicity scoring
│   ├── scripts/toxicity_assessment.py
│   └── outputs/
│
├── 07_youtube_relabel/                      rebuilt YouTube corpus
│   ├── merge_youtube.py                    merge the three scrape files → data/youtube_merged.parquet
│   ├── fetch_comment_dates.py              exact comment timestamps from the YouTube Data API
│   ├── label_youtube_final.py              final YouTube stance labelling (video context, relevance first)
│   ├── corpus_summary.json, merge_summary.json   corpus counts reported in the paper
│   ├── build_youtube_corpus.py             analytic corpus (in-period, high-confidence P/I/N)
│   ├── score_new.py                        resumable sharded RoBERTa/Detoxify scoring (CPU + GPU workers)
│   ├── merge_scores.py                     reuse earlier scores via comment id; write relabel/prewar score files
│   ├── validate_new_labels.py              accuracy against the 3-annotator gold
│   └── retest_consistency.py               test-retest agreement
│
├── css_yt_labels_dates/                     youtube_relabeled.jsonl, comment_dates.csv (local only, not released)
│
├── data/                                    FINAL labeled datasets (gitignored)
│   ├── reddit_labeled.csv                   1,110,153 rows
│   ├── youtube_merged.parquet               797,927 merged raw YouTube comments
│   └── youtube_labeled.csv                  first-run labels (superseded)
│
├── docs/                                    earlier draft reports (gitignored)
├── requirements.txt
├── .env                                     secrets (gitignored)
└── README.md
```

> **Note on paths:** the `00_*` preprocessing notebooks were developed on **Kaggle**
> and contain `/kaggle/input` / `/kaggle/working` paths. They document *how the data
> was built* and are not required to re-run locally - the final datasets already live
> in `data/`. The **analysis** notebooks (01–05) have been rewritten to resolve all
> paths relative to the repo root and run anywhere.

---

## The Full Data Pipeline

### Stage 0 · Overview

```mermaid
flowchart TD
    subgraph REDDIT
      A1[Arctic Shift web tool<br/>5 subreddits] --> A2[posts/*.jsonl + comments/*.jsonl]
      A2 --> A3[NB00/01: combine + drop high-null cols<br/>~3.08M comments]
      A3 --> A4[NB02: merge comments↔posts<br/>inner join on link_id↔post_id]
      A4 --> A5[NB03: select + rename 15 cols → reddit.csv]
    end
    subgraph YOUTUBE
      B1[YouTube Data API v3 search<br/>Oct 2023–May 2024] --> B2[HTML/AJAX comment scrape<br/>requests + regex]
      B2 --> B3[three scrape files<br/>+ video metadata]
      B3 --> B4[merge_youtube.py: 797,927 comments, 2,050 videos<br/>+ API publishedAt dates]
    end
    A5 --> L[prepare_reddit_batches.py → 50-row batches]
    L --> M[label_reddit.py<br/>Llama-3.3-70B-Instruct via dcompute<br/>Label + Confidence + Reasoning]
    B4 --> M2[YouTube relabel: Llama-3.3-70B with video context<br/>youtube_relabeled.jsonl]
    M --> F[NB05: drop Label=R<br/>keep High-confidence only]
    M2 --> F2[build_youtube_corpus.py: in-period,<br/>high-confidence P/I/N]
    F --> D1[(data/reddit_labeled.csv<br/>1,110,153)]
    F2 --> D2[(YouTube analytic corpus<br/>251,502)]
    D1 --> AN[Analysis modules 01–05]
    D2 --> AN
```

---

### Stage 1 · Reddit collection (Arctic Shift)

Reddit data was collected with the **[Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift)** tool **via its web interface** (`arctic-shift.photon-reddit.com`), which serves historical Reddit dumps. We exported **posts and comments** for five conflict-relevant subreddits over roughly **August 2023 → May 2024**:

- `r/AskMiddleEast`
- `r/IsraelPalestine`
- `r/Israel`
- `r/IsraelPalestineWar_23`
- `r/Palestine`

Each export is a newline-delimited JSON (`.jsonl`) file per subreddit, stored under
`00_data_collection_and_labeling/reddit_raw_data/{posts,comments}/`. The records use
the standard Reddit/Pushshift schema (posts: `id, title, selftext, created_utc, score, upvote_ratio, num_comments, author, subreddit, permalink, …`; comments: `id, body, created_utc, score, author, link_id, parent_id, controversiality, subreddit, …`).

Raw volume: **~3.08M comments** across the five subreddits (plus the corresponding posts).

### Stage 2 · Reddit preprocessing

Performed by the `00_*/notebooks/` notebooks (developed on Kaggle):

| Notebook                                   | What it does                                                                                                                                                                                                                              |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `00_reddit_posts_preprocessing.ipynb`    | Combine the 5 post JSONLs; drop columns with**> 5% nulls**; export `reddit_posts.csv`.                                                                                                                                            |
| `01_reddit_comments_preprocessing.ipynb` | Chunked load (120k rows/chunk) of the 5 comment JSONLs (**3,083,006** comments); drop columns with **> 6% nulls**; export `reddit_comments.csv`.                                                                            |
| `02_reddit_merge_datasets.ipynb`         | Prefix columns `comment_*` / `post_*`; **inner-join** comments to posts on `comment_link_id` (strip `t3_`) ↔ `post_id`; export `reddit.csv`.                                                                           |
| `03_reddit_data_preprocessing.ipynb`     | Select & rename**15 analysis columns** (e.g. `comment_body → self_text`, `comment_created_utc → created_time`, `post_created_utc → post_created_time`); export `reddit_cleaned.csv`.                                     |
| `05_reddit_json_preprocessing.ipynb`     | Post-labeling: EDA on `reddit_labeled_full.jsonl`, then **filter** (drop `Label=="R"`, keep only **high-confidence** rows), drop the `Confidence`/`__row_index` helper columns, and produce the final Reddit dataset. |

### Stage 3 · YouTube collection

YouTube data was collected with a custom toolkit in
`00_data_collection_and_labeling/scripts/youtube-comment-scraper/`:

- **Video discovery** - `yt_scrape_optimized.py` queries the **YouTube Data API v3**
  (`search.list`, ordered by view count) with ~16 core + ~12 backfill conflict-related
  queries, restricted to **2023-10-07 → 2024-05-07**, yielding ~2.6k unique videos.
  Video metadata (title, channel, publish date) comes from `videos.list` (batched 50/req).
- **Comment scraping** - comments are scraped directly from YouTube's HTML + AJAX
  continuation endpoints using `requests` + regex (parsing both legacy `commentRenderer`
  and newer `commentEntityPayload` structures). This avoids the API comment quota.
- **Supporting scripts** - `resume_comments.py` (resume without re-querying),
  `backfill_aug_sep_2023.py` (extend the window earlier), `fetch_transcripts.py`
  (captions via `youtube-transcript-api`), `fix_comments_date_csv.py` (the original
  relative-date conversion, superseded by the API dates below).
- **Merge and exact dates** - `07_youtube_relabel/merge_youtube.py` merges the three
  scrape files into `data/youtube_merged.parquet`. Exact comment timestamps
  (`publishedAt`) were then fetched from the YouTube Data API by
  `07_youtube_relabel/fetch_comment_dates.py` into `css_yt_labels_dates/comment_dates.csv`.

Raw volume: **797,927 comments on 2,050 videos**. 18,317 comments deleted since the
scrape are excluded. By posting date, 602,807 were posted in the study period
(7 October 2023 to 7 May 2024), 175,188 after it and 1,615 before it.

### Stage 4 · YouTube preprocessing

| Notebook                                | What it does                                                                                                                                                                                                                                           |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `04_youtube_data_preprocessing.ipynb` | Historical first run: ingest the scraped comments and rename to analysis columns (`comment_text → text`, `votes → likeCount`, `comment_id → id`). Superseded by `merge_youtube.py`.                                                                      |
| `06_youtube_json_preprocessing.ipynb` | Historical first run: filter the first labelling pass (drop `Label=="R"`, keep high-confidence). Superseded by `07_youtube_relabel/build_youtube_corpus.py`.                                                                                              |

### Stage 5 · LLM stance labeling

Both platforms were labeled by the **same automated annotator** so the stance scheme
is consistent across Reddit and YouTube.

- **Model:** `meta-llama/Llama-3.3-70B-Instruct`, served through **dcompute** (an
  OpenAI-compatible endpoint; `AsyncOpenAI` client pointed at `DCOMPUTE_BASE_URL`).
- **Prompt:** an expert-annotator system prompt embedding the full
  [annotation guidelines](#annotation-guidelines-stance-labels) (label definitions +
  examples). Each item is shown with its context (Reddit: subreddit, post title/body,
  comment, score, controversiality). The rebuilt YouTube labelling shows each comment
  with its video's channel, title and description, and judges relevance from the
  comment first.
- **Output schema (per item):** JSON `{ "index", "Label" (P/I/N/R), "Confidence" (High/Medium/Low), "Reasoning" }`. Invalid labels are normalized to `N`.
- **Throughput & robustness:** input CSVs are split into **50-row batches**
  (`prepare_*_batches.py` + a `manifest.json`); labeling runs **asynchronously**
  (concurrency = 5) in **waves** with per-wave JSONL checkpoints and a
  `*_progress_full.json` file, so runs **resume after interruption**. Defaults:
  `temperature=0.1`, `max_retries=10` (exponential backoff capped at 30s),
  `batch_size=50`, `max_output_tokens` up to 16000 (all overridable via `.env`).
- **Output:** `reddit_labeled_full.jsonl` = original columns + `index`, `Label`,
  `Confidence`, `Reasoning`. YouTube labels are produced by
  `07_youtube_relabel/label_youtube_final.py` into
  `css_yt_labels_dates/youtube_relabeled.jsonl` (same model, guidelines, temperature 0.1
  and batches of 50; each comment is shown with its video's channel, title and
  description, and relevance is judged from the comment first). The first YouTube run
  (`00_data_collection_and_labeling/scripts/label_youtube.py`, video ID only,
  `youtube_labeled_full.jsonl`) is superseded.

### Stage 6 · Final datasets

The Reddit labels are filtered (Stage 2 notebook) by **(1) dropping `Label == "R"`
(Irrelevant)** and **(2) keeping only high-confidence labels**, then dropping the
`Confidence`/`__row_index` helper columns. The YouTube corpus is built by
`07_youtube_relabel/build_youtube_corpus.py`, which keeps comments **posted in the
study period** with a **high-confidence P/I/N** label. The result is the canonical
analysis data:

| Stage                                    | Reddit                | YouTube           |
| ---------------------------------------- | --------------------- | ----------------- |
| Raw comments collected                   | ~3,083,006            | 797,927 (2,050 videos) |
| Posted in the study period               | (restricted in `06_revision/`) | 602,807 |
| **Analytic corpus (in-period, high-confidence P/I/N)** | **1,004,629** (study period, bot-filtered) | **251,502** (1,815 videos) |
| - Pro-Palestine (P)                     | 455,709 (45.36%)      | 115,608 (45.97%)  |
| - Pro-Israel (I)                        | 362,340 (36.07%)      | 101,021 (40.17%)  |
| - Neutral (N)                           | 186,580 (18.57%)      | 34,873 (13.87%)   |

Total analysed: **1,256,131**. Among all in-period YouTube comments the label shares
are R 42.56%, P 23.28%, I 21.84% and N 12.32%.

**Pre-war baseline (7 August to 6 October 2023).** 41,730 Reddit comments, and 729
YouTube comments on 17 videos (descriptive only). `06_revision/prewar.py` writes
`outputs/prewar.json`.

`data/reddit_labeled.csv` (1,110,153 non-R, high-confidence rows, before the study-period
and bot filters) is the input to the `01_`-`05_` notebooks. (`data/` is gitignored.)

---

## Annotation Guidelines (stance labels)

Full text in [`00_data_collection_and_labeling/ANNOTATION_GUIDELINES.md`](00_data_collection_and_labeling/ANNOTATION_GUIDELINES.md).

| Label       | Meaning            | Definition (abridged)                                                                                              |
| ----------- | ------------------ | ------------------------------------------------------------------------------------------------------------------ |
| **P** | Supports Palestine | Advocates for Palestinian rights, statehood, sovereignty, self-determination; criticizes Israeli actions/policies. |
| **I** | Supports Israel    | Supports Israel's security, sovereignty, territorial integrity, right to self-defense.                             |
| **N** | Neutral / Unclear  | Impartial, ambiguous, balanced, or question-only; no definitive side.                                              |
| **R** | Irrelevant         | Off-topic / spam / unrelated to the conflict.**Filtered out** of the final datasets.                         |

"Stance" = the expressed or implied position toward the Israel–Gaza war. `R` is
filtered first; the analysis datasets contain only `P`, `I`, `N`.

---

## Final Dataset Schemas

### `data/reddit_labeled.csv` (1,110,153 rows × 18 cols)

| Column                | Description                                    |
| --------------------- | ---------------------------------------------- |
| `index`             | Row index from labeling                        |
| `Label`             | Stance: P / I / N                              |
| `Reasoning`         | LLM justification for the label                |
| `self_text`         | Comment body (primary text field)              |
| `comment_id`        | Reddit comment id                              |
| `score`             | Comment score (net upvotes)                    |
| `author_name`       | Comment author                                 |
| `controversiality`  | 0/1 controversiality flag                      |
| `created_time`      | Comment timestamp                              |
| `subreddit`         | Source subreddit                               |
| `post_id`           | Parent post id (thread)                        |
| `parent_id`         | Direct parent (`t1_` comment / `t3_` post) |
| `permalink`         | Reddit permalink                               |
| `post_title`        | Title of the parent post                       |
| `post_score`        | Score of the parent post                       |
| `post_upvote_ratio` | Upvote ratio of the parent post                |
| `post_created_time` | Parent post timestamp                          |
| `num_comments`      | Comment count on the parent post               |

### `data/youtube_labeled.csv` (first run, superseded; 378,267 rows × 10 cols)

The schema below is that of the first labelling run. The current analytic corpus
(251,502 comments) is built by `07_youtube_relabel/build_youtube_corpus.py` from
`data/youtube_merged.parquet`, the relabelled stances and the API comment dates, and
its `created_time` is the exact posting time.

| Column           | Description                       |
| ---------------- | --------------------------------- |
| `index`        | Row index from labeling           |
| `Label`        | Stance: P / I / N                 |
| `Reasoning`    | LLM justification for the label   |
| `id`           | YouTube comment id                |
| `video id`     | YouTube video id                  |
| `author`       | Comment author handle             |
| `text`         | Comment body (primary text field) |
| `likeCount`    | Like count                        |
| `created_time` | In the first run, a scrape-date artifact. In the rebuilt corpus this is the exact posting time (`publishedAt`) |
| `video_date`   | Video publish date (Oct 2023 - May 2024) |

> **Temporal note.** The study window is **7 October 2023 to 7 May 2024**. Both
> platforms use the real comment timestamp (`created_time`) for timelines. For
> YouTube this is the exact `publishedAt` time fetched from the YouTube Data API
> (`css_yt_labels_dates/comment_dates.csv`). Of the 797,927 scraped comments, 602,807
> were posted in the study period, 175,188 after it and 1,615 before it; the
> analytic corpus keeps only the in-period comments. The 7 August to 6 October 2023
> pre-war baseline is built by `06_revision/prewar.py`.

---

## Which pipeline produces the paper's numbers

The repository holds two analysis layers, and they answer slightly different
questions.

| Layer | Corpus | Purpose |
|---|---|---|
| `01_`-`05_` notebooks | the earlier labelled corpus (1,110,153 Reddit + the first-run 378,267 YouTube, now superseded) | exploratory analysis, visualisation, method development |
| **`06_revision/`** (with `07_youtube_relabel/`) | study period (7 Oct 2023 to 7 May 2024), automated accounts removed (1,004,629 Reddit + 251,502 YouTube = 1,256,131) | **every figure and statistic reported in the paper** |

`06_revision/` applies two filters the notebooks do not: it restricts both
platforms to the common 7 October 2023 to 7 May 2024 window, and it removes
automated accounts corpus-wide. The YouTube side uses the relabelled corpus. Counts therefore differ between the two layers by
design. **Where they differ, `06_revision/` is authoritative.**

It also contains the validation and robustness work: the human annotation package
and scoring, the annotation reliability measures, the relevance filter, the
label-noise sensitivity simulation, and the controlled video-context experiment
(on the first-run YouTube labels).

### Reproducing the tone and toxicity results

The paper scores **every comment** with two transformer models, which needs a GPU
(about 15-20 minutes each on an A30/A5000; roughly a day on a laptop CPU):

```bash
python 06_revision/detoxify_score_corpus.py --fp16   # toxicity: Detoxify 'unbiased'
python 06_revision/roberta_score_corpus.py --fp16    # tone: twitter-roberta sentiment
```

Both also accept `--text` to score a text-only extract on a rented GPU. The
per-comment scores are written to `06_revision/outputs/{detoxify,roberta}/` and are
not released (they are keyed to comments that cannot be redistributed).

For the rebuilt YouTube corpus, scores are reused rather than recomputed where
possible:

| Script (in `07_youtube_relabel/`) | Produces |
|---|---|
| `merge_youtube.py` | `data/youtube_merged.parquet` from the three scrape files |
| `fetch_comment_dates.py` | exact posting time of every comment from the YouTube Data API (`css_yt_labels_dates/comment_dates.csv`) |
| `label_youtube_final.py` | the final YouTube stance labels (`css_yt_labels_dates/youtube_relabeled.jsonl`); keys and settings in `.env` (see `.env.example`) |
| `build_youtube_corpus.py` | the analytic YouTube corpus (251,502 comments on 1,815 videos) |
| `score_new.py` | resumable sharded RoBERTa/Detoxify scoring of new comments; CPU and GPU workers can run in parallel |
| `merge_scores.py` | reuses earlier scores via comment id; writes `roberta/youtube_relabel.parquet`, `detoxify/youtube_relabel.parquet` and `*/reddit_prewar.parquet` |
| `validate_new_labels.py` | `outputs/youtube_label_validation.json` (accuracy 0.800, n = 55, against the 3-annotator gold) |
| `retest_consistency.py` | `outputs/youtube_retest.json` (high-confidence test-retest 79.5%, kappa 0.707) |

Then:

| Script | Produces |
|---|---|
| `detoxify_vs_perspective.py` | agreement between Detoxify and Perspective on the 600 comments both scored |
| `toxicity_full.py` | platform, stance and joint sentiment x toxicity results |
| `rq1_tone.py --sent roberta` (and `vader`) | RQ1 tone results and the robustness checks (off-topic removal, error correction by disattenuation) |
| `thread_homophily.py` | thread (post/video) homophily with a chance baseline on both platforms (`outputs/thread_homophily.json`) |
| `prewar.py` | pre-war baseline, 7 Aug to 6 Oct 2023 (`outputs/prewar.json`) |
| `sentiment_agreement_full.py` | agreement among the three sentiment instruments |
| `sentiment_validation.py` | human sentiment validation (`--round1` re-scores the superseded first round) |
| `reply_mixing_platforms.py` | comment-level reply mixing on Reddit and YouTube |
| `user_reply_mixing.py` | user-level reply mixing on Reddit and YouTube (`outputs/user_reply_mixing.json`) |
| `monthly_stability.py` | month-by-month stability of the RQ1 contrasts |
| `robustness_subsets.py` | RQ1 results on English-only comments, on comments with and without mentions of religious or ethnic groups |
| `video_term_concentration.py` | how concentrated the YouTube classifier's key terms are in a few videos |
| `make_figs.py` | the figures drawn from the JSON results, including reply mixing on both platforms (`figs/f04_reply_mixing.png`); run it before `make_figs_revision.py` |
| `make_figs_revision.py` | the revised Figures 2, 3 and 6 |
| `make_timeline_events.py` | daily comment volume on both platforms with major events of the war (`figs/f11_timeline_events.png`) |
| `make_reply_network_fig.py` | the Reddit reply network of the most active users, coloured by stance (`figs/f12_reply_network.png`) |

## Analysis Modules (01–05)

All analysis notebooks are **self-contained, run top-to-bottom, resolve paths relative
to the repo root**, and combine computation, statistical tests, and visualizations.
Heavy steps run on the full data where cheap; the ML ensemble trains on a capped
stratified sample, and word clouds / readability use large stratified samples (noted
in-notebook) so each notebook finishes in a reasonable time.

### `01_data_preparation/`

- **`data_preprocessing.ipynb`** - documents the final type-conversion/cleaning step
  (numeric like-counts, datetime parsing, nullable ints). Idempotent and robust to both
  raw (Unix-epoch) and already-clean inputs.
- **`exploratory_analysis.ipynb`** - EDA: dataset shape/quality/missingness, stance
  distribution per platform, comment-length analysis (words, by stance), engagement
  (log-scaled, outlier-capped scores/likes), daily temporal volume, top subreddits/videos.

### `02_emotional_tone_analysis/` - RQ1

- **`sentiment_analysis.ipynb`** - scores every comment with **VADER** (compound, social-media tuned) and **TextBlob** (polarity + subjectivity); compares sentiment by platform and stance (tables, heatmaps, box plots, polarity-vs-subjectivity); runs **statistical tests** - chi-square + **Cramér's V** (stance × sentiment), **Kruskal-Wallis** (compound across stances), **Mann-Whitney U** (platform contrast); reports **effect sizes** (rank-biserial, epsilon-squared); adds a **transformer model** (`cardiffnlp/twitter-roberta-base-sentiment-latest`) on a stratified sample and measures **inter-method agreement with Cohen's kappa** (VADER / TextBlob / RoBERTa); plots monthly sentiment trends. **Exports** `reddit_with_sentiment.csv` / `youtube_with_sentiment.csv` for downstream modules.

### `03_topics_and_narratives/` - RQ2

- **`topic_analysis.ipynb`** - domain-stopword-aware **word frequency** (overall + by stance), **LDA** and **NMF** topic models, **TF-IDF** distinctive terms per stance, and **word clouds** by stance and by sentiment. Topic quality is quantified with **c_v coherence** (gensim) — including a **coherence-vs-K sweep to justify the number of topics** — and an embedding-based **BERTopic** model (sentence-transformers + UMAP + HDBSCAN) is run on a sample as a modern alternative. Loads module-02 sentiment output (fallback: recompute VADER from `data/`).

### `04_echo_chambers/` - RQ3

- **`network_analysis.ipynb`** - engagement **OLS** (`score ~ sentiment + stance`, with from-scratch coef/SE/p-value inference), controversiality amplification, **Flesch readability** (dependency-free) by platform/stance, **vectorized user stance profiling** (dominant stance + consistency over ~100k authors via group-bys), **homophily-based echo-chamber detection**, a **user-interaction network** (bipartite projection of top users), and a **scalable stance-classification ensemble** (Logistic Regression + calibrated LinearSVC + Random Forest, soft voting) tested within- and cross-platform with per-stance predictive keywords and **Stratified 5-fold cross-validated macro-F1 (mean ± 95% CI)**. Kruskal-Wallis tests report **epsilon-squared** effect sizes.

### `05_toxicity_analysis/` - RQ1 (toxicity component)

- **`toxicity_assessment.ipynb`** - the original exploratory toxicity analysis. The paper's toxicity results come instead from Detoxify on the full corpus (`06_revision/`), with this notebook's Perspective sample kept as a cross-check. It scores a stratified sample with **Google Perspective API** across TOXICITY, SEVERE_TOXICITY, IDENTITY_ATTACK, INSULT, THREAT, PROFANITY; compares by platform and stance; **Mann-Whitney U** (platform) + **Kruskal-Wallis** (stance) tests with **rank-biserial / epsilon-squared** effect sizes. Requires a Perspective API key (see [Configuration](#configuration-env)); without one the notebook stops gracefully with setup instructions.

---

## Setup

```bash
# 1. (recommended) create / activate a virtual environment, then:
pip install -r requirements.txt

# 2. place the final labeled data (gitignored) in data/
#    data/reddit_labeled.csv
#    data/youtube_merged.parquet  (built by 07_youtube_relabel/merge_youtube.py)

# 3. (only for module 05) add a Perspective API key - see Configuration below
```

The repo was validated with **Python 3.12** and current scientific-Python
(pandas 3.0, numpy 2.x, scikit-learn 1.8, seaborn 0.13, matplotlib 3.10).

---

## How to Run

The notebooks are the primary interface and run **top to bottom**. Run them in
module order:

1. `01_data_preparation/exploratory_analysis.ipynb`
2. `02_emotional_tone_analysis/sentiment_analysis.ipynb` - **run before 03–05**
3. `03_topics_and_narratives/topic_analysis.ipynb`
4. `04_echo_chambers/network_analysis.ipynb`
5. `05_toxicity_analysis/toxicity_assessment.ipynb`

**Data flow:** notebook 02 writes `reddit_with_sentiment.csv` / `youtube_with_sentiment.csv`
into `02_emotional_tone_analysis/outputs/`. Notebooks 03–05 load those if present and
otherwise **fall back** to `data/*_labeled.csv` and recompute VADER on the fly - so each
notebook also runs standalone (just slower if 02 hasn't been run).

The `00_*` collection/labeling artifacts and `data_preprocessing.ipynb` document how
the data was produced and do **not** need to be re-run; the final data already lives in
`data/`. The per-folder `scripts/` and `main.py` files are the original batch
equivalents kept for reference.

---

## Methodology Details

- **Sentiment** - VADER (intensity-aware) + TextBlob (polarity/subjectivity) in the
  notebooks; the paper additionally scores every comment with a **transformer**
  (`twitter-roberta-base-sentiment-latest`), which is its primary tone measure because
  it agrees best with the human sentiment labels. Standard VADER thresholds
  (compound ≥ 0.05 positive, ≤ −0.05 negative). With ~1.3M observations,
  **effect sizes** (Cramér's V for chi-square, rank-biserial for Mann-Whitney, epsilon-squared
  for Kruskal-Wallis) accompany every p-value so significance isn't mistaken for importance.
  Inter-method **agreement is reported with Cohen's kappa**.
- **Topics** - LDA (online, batched) and NMF (TF-IDF, `nndsvda` init); shared domain terms
  (israel, gaza, hamas, …) are added to the stopword list so *differentiating* vocabulary
  surfaces. Topic quality is measured with **c_v coherence**, the **number of topics is chosen
  by a coherence-vs-K sweep** rather than fixed, and **BERTopic** (embeddings + UMAP + HDBSCAN)
  is compared as a neural alternative. Multiple models guard against single-algorithm artefacts.
- **Polarization** - user dominant-stance + consistency; a **homophily index** (share of a
  user's distinct threads whose majority stance matches their own); a bipartite
  user–thread network projected to user–user; OLS with proper inference; Flesch readability.
- **Stance ML** - TF-IDF (1–2 grams, 5k features) → soft-voting ensemble (LR + calibrated
  LinearSVC + RandomForest). Trained on a **capped stratified 60k sample** (so the SVM is
  tractable), evaluated within-platform and cross-platform with macro-F1, confusion matrices,
  and **Stratified 5-fold cross-validated macro-F1 (mean ± 95% CI)**.
- **Toxicity** - the paper scores every comment with **Detoxify** (`unbiased`), an openly
  released model that anyone can re-run; the Google Perspective API, which is being
  retired, scored a 600-comment stratified sample in the notebooks and serves as a
  cross-check. Effect sizes accompany every test.

---

## Configuration (.env)

`.env` lives in the repo root (gitignored). Variables used by the pipeline:

```text
# LLM stance labeling (dcompute, OpenAI-compatible)
DCOMPUTE_BASE_URL=...           # OpenAI-compatible endpoint
DCOMPUTE_API_KEY=...
DCOMPUTE_MODEL=meta-llama/Llama-3.3-70B-Instruct

# Labeling tuning (all optional, with defaults)
LABEL_MAX_RETRIES=10
LABEL_TEMPERATURE=0.1
LABEL_MAX_OUTPUT_TOKENS=16000
LABEL_MAX_WORKERS=5
LABEL_BATCH_SIZE=50

# Labeling file paths (input / output / progress / batch dirs)
REDDIT_INPUT_FILE=...   REDDIT_OUTPUT_FILE=...   REDDIT_PROGRESS_FILE=...   REDDIT_BATCHES_DIR=...
YOUTUBE_INPUT_FILE=...  YOUTUBE_OUTPUT_FILE=...  YOUTUBE_PROGRESS_FILE=...

# toxicity (add this to run module 05)
PERSPECTIVE_API_KEY=your_key_here
```

Get a Perspective API key: [https://developers.perspectiveapi.com/s/docs-get-started](https://developers.perspectiveapi.com/s/docs-get-started).

### Reproducing data collection (advanced)

```bash
# Reddit: export the 5 subreddits' posts+comments via the Arctic Shift web tool,
#         place the .jsonl files under 00_.../reddit_raw_data/, then run NB 00→03.

# YouTube: collect with the scraper toolkit
python 00_data_collection_and_labeling/scripts/youtube-comment-scraper/yt_scrape_optimized.py

# Labeling (after building reddit.csv / youtube.csv)
python 00_data_collection_and_labeling/scripts/prepare_reddit_batches.py  --input data/reddit.csv  --out-dir data/reddit_batches  --batch-size 50
python 00_data_collection_and_labeling/scripts/label_reddit.py            # uses DCOMPUTE_* + REDDIT_BATCHES_DIR
python 00_data_collection_and_labeling/scripts/prepare_youtube_batches.py --input data/youtube.csv --out-dir data/youtube_batches --batch-size 50
python 00_data_collection_and_labeling/scripts/label_youtube.py
# then run NB 05 to filter Reddit (drop R, keep high-confidence) into data/reddit_labeled.csv.
# The YouTube labels from this run are superseded: use 07_youtube_relabel/merge_youtube.py,
# the relabelling in css_yt_labels_dates/, and build_youtube_corpus.py instead.
```

---

## Tech Stack

- **Data:** pandas, numpy
- **NLP / sentiment:** vaderSentiment, TextBlob, **transformers** (`twitter-roberta` sentiment), scikit-learn (CountVectorizer/TfidfVectorizer, LDA, NMF), wordcloud
- **Topics:** scikit-learn (LDA/NMF), **gensim** (c_v coherence), **BERTopic** (sentence-transformers + UMAP + HDBSCAN)
- **Stats:** scipy (chi-square, Kruskal-Wallis, Mann-Whitney), numpy OLS, effect sizes (Cramér's V, rank-biserial, epsilon-squared), Cohen's kappa
- **ML:** scikit-learn (LogisticRegression, LinearSVC + CalibratedClassifierCV, RandomForest, VotingClassifier, Stratified K-fold CV)
- **Networks:** networkx
- **Toxicity:** detoxify + torch (primary); google-api-python-client (Perspective API, cross-check)
- **Collection / labeling:** requests, google-api-python-client (YouTube Data API v3), youtube-transcript-api, openai (AsyncOpenAI → dcompute), Arctic Shift (Reddit, web)
- **Viz:** matplotlib, seaborn

> `statsmodels` and `textstat` appear in `requirements.txt` for the original `scripts/`;
> the rewritten **notebook 04 is dependency-free** (its OLS and Flesch readability are
> implemented directly), so it runs even if those two packages are absent.

---

## Limitations & Ethics

- **Automated labeling.** Stances were assigned by an LLM (Llama-3.3-70B). Only non-`R`,
  high-confidence labels are kept, and their accuracy is measured against human
  annotators rather than assumed (see [Label quality](#label-quality)); `Reasoning` is
  retained for auditability. YouTube accuracy is 0.800 on kept high-confidence labels
  (n = 55, a small sample), against 0.836 on Reddit.
- **Sampling & coverage.** YouTube comments were scraped (not via the official comment
  API) with a fixed query set, and 18,317 comments deleted since the scrape are
  excluded; Reddit covers five subreddits. Neither is a
  complete census of the discourse.
- **Platform asymmetry.** Reddit threads nest arbitrarily deep; YouTube threads are two
  levels deep, so YouTube replies to replies are recovered from `@`-mentions, and the
  user-level reply network is Reddit's alone. Cross-platform comparisons control for
  this where possible but are not perfectly matched.
- **Identifiers & bots.** YouTube `created_time` is the exact posting time from the
  YouTube Data API (see the temporal note above). On Reddit, automated accounts
  (`AutoModerator`, `*-ModTeam`) and the `[deleted]` author (which collapses many distinct
  removed accounts into one) are **excluded from user-level analysis** (profiling, homophily,
  network) so they don't dominate the echo-chamber results. About 0.9% of Reddit comment
  bodies are `[removed]`/`[deleted]` placeholders; topic modeling already drops them (length
  filter) and they are a negligible share of the sentiment/toxicity aggregates.
- **Sensitive topic.** This studies real discourse about an active conflict. Findings
  describe *online text patterns*, not ground truth about the conflict, and should not be
  read as endorsement of any stance.
- **Automated tone and toxicity instruments.** Toxicity comes from trained classifiers
  (Detoxify, cross-checked with Perspective) with their own known biases and no human
  toxicity labels behind them. The human sentiment labels show that automated
  instruments under-read negativity in YouTube's short, informal comments, so
  platform-level differences in tone, and possibly in toxicity, should be read as
  instrument results.

---

## Authors, Citation, License

**Authors:** Akshat Gupta, Raghav Sarna, Arsh Arora, Uku Kangur,
Sakthi Balan Muthiah, Rajesh Sharma.

License: see [`LICENSE`](LICENSE).

> If you use this work, please cite the manuscript *Clustered by Thread, Arguing
> Across the Divide: Echo Chambers and the Choice of Measure in Israel-Hamas
> Discourse on Reddit and YouTube* and credit the data sources (Reddit via Arctic
> Shift; YouTube videos identified through the YouTube Data API v3).
