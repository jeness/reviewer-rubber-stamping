"""Review Effort: Inline Comment Analysis (Section 3.2).

Reconstructs the comment-count / word-count decline reported in the paper
(D1: 1.01 comments/review -> D10: 0.79; D1: 18.6 words -> D10: 13.5; Spearman
rho=-0.556 between DeltaAR and Delta-comments). These numbers were
independently verified against code+data in an earlier review round
(review-stage/AUTO_REVIEW.md, 2026-05-23) but the script that produced them
was not carried into this repository. This is a from-scratch reconstruction,
NOT a recovered original: it combines two pieces of logic that already exist
elsewhere in this folder --

  - the decile-binning cohort/method from 02_reviewer_adaptation.py
    (heavy reviewers, >=20 reviews, quantile-based decile binning) --
    RESULT 2 below mirrors that exactly, for comments/words instead of AR.
  - the repeat-reviewer early/late split cohort from 02_reviewer_adaptation.py
    (>=10 reviews, split at the temporal midpoint) -- RESULT 1 below mirrors
    that exactly, for comments/words instead of AR.
  - the comment/word merge logic from 07_changepoint_detection.py
    (pr_review_comments_v2.parquet, grouped by pull_request_review_id).

Run this locally against the downloaded AIDev data and confirm the printed
numbers match the paper/poster before treating them as verified again.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, spearmanr

DATA_DIR = "../../data"
MIN_REVIEWS = 10   # repeat-reviewer cohort (early/late split)
MIN_HEAVY = 20      # heavy-reviewer cohort (decile binning)

print("=" * 70)
print("REVIEW EFFORT: INLINE COMMENT ANALYSIS")
print("=" * 70)

# === Load + merge, same base pipeline as 02 / 07 ===
reviews = pd.read_parquet(f"{DATA_DIR}/pr_reviews.parquet")
pr = pd.read_parquet(f"{DATA_DIR}/pull_request.parquet")
review_comments = pd.read_parquet(f"{DATA_DIR}/pr_review_comments_v2.parquet")

hr = reviews[reviews["user_type"] == "User"].copy()
hr = hr.merge(
    pr[["id", "agent", "created_at"]].rename(columns={"id": "pr_id", "created_at": "pr_created"}),
    on="pr_id", how="left",
)
hr["submitted_at"] = pd.to_datetime(hr["submitted_at"])
hr = hr.sort_values(["user", "submitted_at"])
hr["review_seq"] = hr.groupby("user").cumcount() + 1
hr["is_approval"] = (hr["state"] == "APPROVED").astype(int)

# Merge inline comment counts / word counts (same logic as 07_changepoint_detection.py)
review_comments["body"] = review_comments["body"].fillna("")
review_comments["word_count"] = review_comments["body"].str.split().str.len()
cc = review_comments.groupby("pull_request_review_id").agg(
    n_comments=("id", "count"),
    total_words=("word_count", "sum"),
).reset_index()
hr = hr.merge(cc, left_on="id", right_on="pull_request_review_id", how="left")
hr["n_comments"] = hr["n_comments"].fillna(0)
hr["total_words"] = hr["total_words"].fillna(0)

reviewer_counts = hr.groupby("user").size()

# === RESULT 1: Paired Early/Late Comment Effort (repeat reviewers, >=10) ===
print("\n" + "=" * 70)
print(f"RESULT 1: Early vs Late Comment Effort (repeat reviewers, >={MIN_REVIEWS})")
print("=" * 70)

repeat_reviewers = reviewer_counts[reviewer_counts >= MIN_REVIEWS].index
repeat_data = hr[hr["user"].isin(repeat_reviewers)].copy()

rows = []
for user, group in repeat_data.groupby("user"):
    n = len(group)
    mid = n // 2
    early, late = group.iloc[:mid], group.iloc[mid:]
    rows.append({
        "user": user,
        "ar_early": early["is_approval"].mean(),
        "ar_late": late["is_approval"].mean(),
        "comments_early": early["n_comments"].mean(),
        "comments_late": late["n_comments"].mean(),
        "words_early": early["total_words"].mean(),
        "words_late": late["total_words"].mean(),
    })
shift_df = pd.DataFrame(rows)
shift_df["delta_ar"] = shift_df["ar_late"] - shift_df["ar_early"]
shift_df["delta_comments"] = shift_df["comments_late"] - shift_df["comments_early"]
shift_df["delta_words"] = shift_df["words_late"] - shift_df["words_early"]

print(f"Repeat reviewers: {len(shift_df)}")
print(f"Mean comments/review: early={shift_df['comments_early'].mean():.3f}, "
      f"late={shift_df['comments_late'].mean():.3f}")
print(f"Mean words/review: early={shift_df['words_early'].mean():.2f}, "
      f"late={shift_df['words_late'].mean():.2f}")

stat_c, p_c = wilcoxon(shift_df["delta_comments"].dropna())
stat_w, p_w = wilcoxon(shift_df["delta_words"].dropna())
print(f"Wilcoxon (comments): stat={stat_c:.0f}, p={p_c:.4f}")
print(f"Wilcoxon (words): stat={stat_w:.0f}, p={p_w:.4f}")

rho, p_rho = spearmanr(shift_df["delta_ar"], shift_df["delta_comments"])
print(f"Spearman rho(DeltaAR, Delta-comments) = {rho:.3f} (p={p_rho:.2e})")

# === RESULT 2: Comment Effort by Experience Decile (heavy reviewers, >=20) ===
print("\n" + "=" * 70)
print(f"RESULT 2: Comment Effort by Experience Decile (heavy reviewers, >={MIN_HEAVY})")
print("=" * 70)

heavy_reviewers = reviewer_counts[reviewer_counts >= MIN_HEAVY].index
heavy_data = hr[hr["user"].isin(heavy_reviewers)].copy()
heavy_data["seq_norm"] = heavy_data.groupby("user")["review_seq"].transform(
    lambda x: (x - x.min()) / (x.max() - x.min() + 1e-10)
)
heavy_data["decile"] = pd.qcut(heavy_data["seq_norm"], 10, labels=False, duplicates="drop")

decile_comments = heavy_data.groupby("decile")["n_comments"].mean()
decile_words = heavy_data.groupby("decile")["total_words"].mean()

print("Decile  Comments/review  Words/review")
for d in decile_comments.index:
    print(f"  {d}       {decile_comments[d]:.3f}            {decile_words[d]:.1f}")

d1_c, d10_c = decile_comments.iloc[0], decile_comments.iloc[-1]
d1_w, d10_w = decile_words.iloc[0], decile_words.iloc[-1]
print(f"\nComments D1->D10: {d1_c:.2f} -> {d10_c:.2f} "
      f"({(d10_c - d1_c) / d1_c * 100:+.0f}%)")
print(f"Words D1->D10: {d1_w:.1f} -> {d10_w:.1f} "
      f"({(d10_w - d1_w) / d1_w * 100:+.0f}%)")
