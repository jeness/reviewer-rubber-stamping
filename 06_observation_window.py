"""Observation window and reviewer span statistics (Section 2.1, Limitations).

Reports:
- Full dataset time range
- Per-reviewer observation spans (max 207 days)
- Heavy reviewer (>=50 reviews) spans
"""
import pandas as pd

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

reviewer_counts = human_reviews.groupby("user").size()
repeat_reviewers = reviewer_counts[reviewer_counts >= 10].index
repeat_data = human_reviews[human_reviews["user"].isin(repeat_reviewers)]

# Full dataset range
date_range = human_reviews["submitted_at"].agg(["min", "max"])
total_days = (date_range["max"] - date_range["min"]).days
print("=== Full dataset ===")
print(f"First review: {date_range['min'].date()}")
print(f"Last review: {date_range['max'].date()}")
print(f"Total span: {total_days} days ({total_days/30:.1f} months)")

# Per-reviewer spans (400 repeat reviewers)
repeat_spans = repeat_data.groupby("user")["submitted_at"].apply(
    lambda x: (x.max() - x.min()).days
)
print(f"\n=== Repeat reviewers (n=400) ===")
print(f"Max span: {repeat_spans.max()} days")
print(f"Median span: {repeat_spans.median():.0f} days")
print(f"Mean span: {repeat_spans.mean():.0f} days")

# Heavy reviewers (>=50)
heavy_reviewers = reviewer_counts[reviewer_counts >= 50].index
heavy_data = human_reviews[human_reviews["user"].isin(heavy_reviewers)]
heavy_spans = heavy_data.groupby("user")["submitted_at"].apply(
    lambda x: (x.max() - x.min()).days
)
print(f"\n=== Heavy reviewers (n=52, >=50 reviews) ===")
print(f"Span range: {heavy_spans.min()}–{heavy_spans.max()} days")
print(f"Median span: {heavy_spans.median():.0f} days")
