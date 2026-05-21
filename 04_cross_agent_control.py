"""Proxy cross-agent control (Section 3.3).

Identifies 108 reviewers from the full pool who reviewed PRs from >=2 agents.
Computes per-(reviewer, agent) pair shifts with >=5 reviews per pair.
"""
import pandas as pd
import numpy as np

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
human_reviews["is_approval"] = (human_reviews["state"] == "APPROVED").astype(int)

# Multi-agent reviewers from the full pool (not just repeat reviewers)
all_reviewer_agents = human_reviews.groupby("user")["agent"].nunique()
multi_agent_reviewers = all_reviewer_agents[all_reviewer_agents >= 2].index
print(f"Multi-agent reviewers (>=2 agents): {len(multi_agent_reviewers)}")

multi_data = human_reviews[human_reviews["user"].isin(multi_agent_reviewers)]

proxy_results = []
for (user, agent), group in multi_data.groupby(["user", "agent"]):
    if len(group) < 5:
        continue
    group = group.sort_values("submitted_at")
    mid = len(group) // 2
    early = group.iloc[:mid]["is_approval"].mean()
    late = group.iloc[mid:]["is_approval"].mean()
    proxy_results.append({"user": user, "agent": agent, "delta": late - early})

proxy_df = pd.DataFrame(proxy_results)
print(f"(reviewer, agent) pairs with >=5 reviews: {len(proxy_df)}")
print()
print("Mean approval-rate shift per agent:")
for agent in sorted(proxy_df["agent"].unique()):
    ag = proxy_df[proxy_df["agent"] == agent]
    if len(ag) >= 3:
        print(f"  {agent:<12}: {ag['delta'].mean()*100:+.1f} pp (n={len(ag)})")
