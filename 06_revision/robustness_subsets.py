# -*- coding: utf-8 -*-
"""
Do the tone and toxicity comparisons hold in three subsets that remove a known
weakness of the measurements?

  english_only   Detoxify and the sentiment tools are trained on English. Comments
                 in another language are identified (non-Latin script, or more
                 function words of another language than of English) and dropped.
  identity       Toxicity classifiers can score a mere mention of a religious or
                 ethnic group as an identity attack. The comparisons are repeated
                 separately for comments that do and do not mention Jews, Muslims,
                 Arabs or Christians.
  time_matched   YouTube comment times are relative strings bucketed at scrape time
                 (24 February 2026). Only the "2 years ago" bucket is certainly
                 inside the study period, so it is compared with the Reddit
                 comments posted over the same span (7 October 2023 to 24 February
                 2024).

Each subset reports the stance-tone association (Cramer's V, RoBERTa and VADER),
platform toxicity, the share of negative comments that are toxic, and the
tone-controlled regression of toxicity on stance used in toxicity_full.py.

Run:  python 06_revision/robustness_subsets.py   (after detoxify and roberta scoring)
Out:  06_revision/outputs/robustness_subsets.json
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from scipy import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
STANCES = ["P", "I", "N"]
T = 0.5
SCRAPE_TWO_YEARS = "2024-02-25"     # reconstructed date of the "2 years ago" bucket
ONE_YEAR = "2025-02-24"             # reconstructed date of the "1 year ago" bucket
UTC = lambda s: pd.Timestamp(s, tz="UTC")
res = {}


# ------------------------------------------------------------------ helpers
def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(ct)[0]
    return float(np.sqrt(chi2 / ct.to_numpy().sum() / (min(ct.shape) - 1)))


def ols(y, cols, names):
    """OLS with HC1 robust standard errors (as in toxicity_full.py)."""
    X = np.column_stack([np.ones(len(y))] + cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    meat = (X * e[:, None] ** 2).T @ X
    se = np.sqrt(np.diag(bread @ meat @ bread) * n / (n - k))
    return {nm: {"b": round(float(beta[i]), 5),
                 "ci95": [round(float(beta[i] - 1.96 * se[i]), 5),
                          round(float(beta[i] + 1.96 * se[i]), 5)]}
            for i, nm in enumerate(["intercept"] + names)}


def summarise(d):
    """The RQ1 quantities for one platform's subset."""
    tox = d["toxicity"] >= T
    neg = d["rb_label"] == "negative"
    reg = ols(d["toxicity"].to_numpy(float),
              [d["rb_score"].to_numpy(float),
               (d["Label"] == "I").to_numpy(float), (d["Label"] == "N").to_numpy(float)],
              ["rb_score", "I_vs_P", "N_vs_P"])
    return {
        "n": int(len(d)),
        "cramers_v_roberta": round(cramers_v(d["Label"], d["rb_label"]), 3),
        "cramers_v_vader": round(cramers_v(d["Label"], d["vader_label"]), 3),
        "mean_toxicity": round(float(d["toxicity"].mean()), 3),
        "pct_toxic": round(float(tox.mean() * 100), 1),
        "mean_identity_attack": round(float(d["identity_attack"].mean()), 3),
        "toxicity_by_stance": {s: round(float(d.loc[d["Label"] == s, "toxicity"].mean()), 3)
                               for s in STANCES},
        "identity_attack_by_stance": {s: round(float(d.loc[d["Label"] == s, "identity_attack"].mean()), 3)
                                      for s in STANCES},
        "pct_negative_that_are_toxic": round(float((tox & neg).sum() / neg.sum() * 100), 1),
        "ols_I_vs_P": reg["I_vs_P"]["b"],
        "ols_N_vs_P": reg["N_vs_P"]["b"],
        "ols_N_vs_P_ci95": reg["N_vs_P"]["ci95"],
    }


def compare(sub):
    out = {p: summarise(d) for p, d in sub.items()}
    out["v_ratio_roberta"] = round(out["reddit"]["cramers_v_roberta"]
                                   / out["youtube"]["cramers_v_roberta"], 1)
    out["v_ratio_vader"] = round(out["reddit"]["cramers_v_vader"]
                                 / out["youtube"]["cramers_v_vader"], 1)
    return out


# ------------------------------------------------------------------ language
NONLATIN = re.compile(
    "[Ͱ-ϿЀ-ӿ԰-֏֐-׿؀-ۿ܀-ݏ"
    "ݐ-ݿހ-޿ऀ-෿฀-๿Ⴀ-ჿᄀ-ᇿ"
    "぀-ヿ㐀-䶿一-鿿가-힯ﭐ-﷿ﹰ-﻿]")
TOKEN = re.compile(r"[a-zà-ÿ]+")
EN = set(stopwords.words("english"))
LATIN_LANGS = ["spanish", "french", "german", "italian", "portuguese", "dutch",
               "indonesian", "turkish", "swedish", "danish", "norwegian", "finnish",
               "hungarian", "romanian", "catalan", "albanian", "azerbaijani", "basque",
               "slovene", "uzbek"]
# romanised Hindi and Urdu function words; English homographs (main, the, to) excluded
HINDI = {"hai", "hain", "hu", "hoon", "nahi", "nahin", "nhi", "kya", "kyu", "kyun", "kyon",
         "aur", "bhi", "mein", "mai", "mujhe", "ka", "ki", "ke", "ko", "se", "ye", "yeh",
         "wo", "woh", "tha", "thi", "hum", "tum", "aap", "apna", "apne", "apni", "kar",
         "karo", "karna", "karte", "karta", "raha", "rahe", "rahi", "hoga", "hogi", "sab",
         "koi", "kuch", "jab", "bahut", "bohot", "bhai", "ji", "gaya", "gayi", "diya",
         "liya", "sirf", "abhi", "agar", "lekin", "magar", "saath", "wala", "wale", "wali",
         "hota", "hoti", "hote", "kaise", "kaun", "kahan", "yahan", "wahan", "unka", "unki",
         "unke", "iska", "iski", "iske", "mera", "meri", "mere", "tera", "teri", "tere",
         "hamara", "hamare", "jaise", "bilkul", "kitna", "toh"} - EN

LANG_OF = {}                          # token -> languages it is a stopword of
for lang in LATIN_LANGS:
    for w in set(stopwords.words(lang)) - EN:
        LANG_OF.setdefault(w, []).append(lang)
for w in HINDI:
    LANG_OF.setdefault(w, []).append("hindi_urdu")


def language(text):
    """'english', 'non_latin_script' or the Latin-script language that wins the
    stopword vote. Comments without letters count as English."""
    if NONLATIN.search(text):
        return "non_latin_script"
    toks = TOKEN.findall(text.lower())
    en = sum(t in EN for t in toks)
    votes = {}
    for t in toks:
        for lang in LANG_OF.get(t, ()):
            votes[lang] = votes.get(lang, 0) + 1
    if votes:
        lang, k = max(votes.items(), key=lambda kv: kv[1])
        if k >= 2 and k > en:
            return lang
    return "english"


IDENTITY = re.compile(r"\b(jews?|jewish|judaism|muslims?|islam|islamic|arabs?|"
                      r"christians?|christianity)\b", re.I)

# ------------------------------------------------------------------ load
data = {}
for plat, f, tcol in [("reddit", "reddit_window_clean", "self_text"),
                      ("youtube", "youtube_window_clean", "text")]:
    w = pd.read_parquet(OUT / f"{f}.parquet",
                        columns=["index", "Label", "vader_label", "created_time", tcol])
    w = w.rename(columns={tcol: "text"}).drop_duplicates("index")
    dx = pd.concat([pd.read_parquet(x) for x in sorted((OUT / "detoxify").glob(f"{plat}_*.parquet"))],
                   ignore_index=True).drop_duplicates("index")
    dx.columns = [c.replace("dx_", "") for c in dx.columns]
    rb = pd.concat([pd.read_parquet(x) for x in sorted((OUT / "roberta").glob(f"{plat}_*.parquet"))],
                   ignore_index=True).drop_duplicates("index")[["index", "rb_score", "rb_label"]]
    d = w.merge(dx[["index", "toxicity", "identity_attack"]], on="index").merge(rb, on="index")
    d["text"] = d["text"].astype(str)
    d["lang"] = d["text"].map(language)
    d["identity"] = d["text"].str.contains(IDENTITY)
    d["created"] = pd.to_datetime(d["created_time"], errors="coerce", utc=True)
    data[plat] = d
    print(f"{plat}: {len(d):,} comments")

res["full"] = compare(data)

# ------------------------------------------------------------------ 1. English only
res["language_share_pct"] = {
    p: {k: round(v * 100, 2) for k, v in d["lang"].value_counts(normalize=True).items()}
    for p, d in data.items()}
res["non_english_pct"] = {p: round(float((d["lang"] != "english").mean() * 100), 1)
                          for p, d in data.items()}
res["english_only"] = compare({p: d[d["lang"] == "english"] for p, d in data.items()})

# ------------------------------------------------------------------ 2. identity mentions
res["identity_mention_pct"] = {p: round(float(d["identity"].mean() * 100), 1)
                               for p, d in data.items()}
res["identity_mention"] = compare({p: d[d["identity"]] for p, d in data.items()})
res["identity_no_mention"] = compare({p: d[~d["identity"]] for p, d in data.items()})

# ------------------------------------------------------------------ 3. time matched
y_bucket = data["youtube"]["created"].dt.strftime("%Y-%m-%d")
res["youtube_date_buckets_pct"] = {
    "certainly_inside_period": round(float((y_bucket == SCRAPE_TWO_YEARS).mean() * 100), 1),
    "late_feb_2024_to_feb_2025": round(float((y_bucket == ONE_YEAR).mean() * 100), 1),
    "certainly_after_feb_2025": round(float((data["youtube"]["created"] > UTC(ONE_YEAR)).mean() * 100), 1),
}
res["time_matched"] = compare({
    "reddit": data["reddit"][data["reddit"]["created"] < UTC(SCRAPE_TWO_YEARS)],
    "youtube": data["youtube"][y_bucket == SCRAPE_TWO_YEARS],
})

# ------------------------------------------------------------------ report
for name in ["full", "english_only", "identity_mention", "identity_no_mention", "time_matched"]:
    r = res[name]
    print(f"\n== {name}")
    for p in ("reddit", "youtube"):
        s = r[p]
        print(f"  {p:8s} n={s['n']:>9,}  V={s['cramers_v_roberta']:.3f} (VADER {s['cramers_v_vader']:.3f})"
              f"  tox={s['mean_toxicity']:.3f} ({s['pct_toxic']}% toxic)  idatt={s['mean_identity_attack']:.3f}"
              f"  neg->tox={s['pct_negative_that_are_toxic']}%  I-P={s['ols_I_vs_P']:+.4f}"
              f"  N-P={s['ols_N_vs_P']:+.4f}")
    print(f"  V ratio {r['v_ratio_roberta']} (VADER {r['v_ratio_vader']})")
print("\nnon-English %:", res["non_english_pct"])
print("identity mention %:", res["identity_mention_pct"])
print("YouTube date buckets %:", res["youtube_date_buckets_pct"])

with open(OUT / "robustness_subsets.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(f"\nSaved -> {OUT / 'robustness_subsets.json'}")
