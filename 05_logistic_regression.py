"""Experience vs. calendar time logistic regression (Section 4.1).

Fits per-reviewer logistic regression predicting approval from:
  - within-reviewer experience index
  - calendar date (days since January 1)

Reports: 343 reviewers converge (57 excluded due to no outcome variation).
"""
import pandas as pd
import numpy as np
import warnings
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

DATA_DIR = "../../data"

reviews = pd.read_parquet(f"{DATA_DIR}/pr_reviews.parquet")
pr = pd.read_parquet(f"{DATA_DIR}/pull_request.parquet")

human_reviews = reviews[reviews["user_type"] == "User"].copy()
human_reviews = human_reviews.merge(
    pr[["id", "agent", "created_at"]].rename(
        columns={"id": "pr_id", "created_at": "pr_created"}
    ),
    on="pr_id",
    how="left",
)
human_reviews["submitted_at"] = pd.to_datetime(human_reviews["submitted_at"])
human_reviews = human_reviews.sort_values(["user", "submitted_at"])
human_reviews["review_seq"] = human_reviews.groupby("user").cumcount() + 1
human_reviews["is_approval"] = (human_reviews["state"] == "APPROVED").astype(int)

reviewer_counts = human_reviews.groupby("user").size()
repeat_reviewers = reviewer_counts[reviewer_counts >= 10].index
repeat_data = human_reviews[human_reviews["user"].isin(repeat_reviewers)].copy()

# Calendar date feature: days since Jan 1, 2025
ref_date = pd.Timestamp("2025-01-01", tz="UTC")
repeat_data["days_since_jan1"] = (repeat_data["submitted_at"] - ref_date).dt.days

# Fit per-reviewer logistic regression
experience_coefs = []
calendar_coefs = []
excluded_no_variation = 0
excluded_always_approve = 0
excluded_never_approve = 0

for user, group in repeat_data.groupby("user"):
    y = group["is_approval"].values
    if len(np.unique(y)) < 2:
        if y[0] == 1:
            excluded_always_approve += 1
        else:
            excluded_never_approve += 1
        excluded_no_variation += 1
        continue

    X = np.column_stack([
        group["review_seq"].values,
        group["days_since_jan1"].values,
    ])
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)

    model = LogisticRegression(max_iter=1000, solver="lbfgs")
    model.fit(X, y)
    experience_coefs.append(model.coef_[0][0])
    calendar_coefs.append(model.coef_[0][1])

print(f"Total repeat reviewers: {len(repeat_reviewers)}")
print(f"Converging (outcome variation): {len(experience_coefs)}")
print(f"Excluded (no variation): {excluded_no_variation}")
print(f"  - Never approved: {excluded_never_approve}")
print(f"  - Always approved: {excluded_always_approve}")
print()
print("Experience index coefficient:")
print(f"  Mean: {np.mean(experience_coefs):+.3f}")
print(f"  % positive: {np.mean(np.array(experience_coefs) > 0)*100:.0f}%")
print()
print("Calendar date coefficient:")
print(f"  Mean: {np.mean(calendar_coefs):+.4f}")
print(f"  % positive: {np.mean(np.array(calendar_coefs) > 0)*100:.0f}%")
