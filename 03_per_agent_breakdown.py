"""Per-agent approval rate shift (Table 2).

Computes early-to-late approval rate shift for each agent system.
Uses >=5 reviews per agent threshold among the 400 repeat reviewers.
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

reviewer_counts = human_reviews.groupby("user").size()
repeat_reviewers = reviewer_counts[reviewer_counts >= 10].index
repeat_data = human_reviews[human_reviews["user"].isin(repeat_reviewers)].copy()

print("Table 2: Early-to-late approval rate shift per agent")
print(f"{'Agent':<12} {'n':>5} {'AR_early (%)':>12} {'ΔAR (pp)':>10}")
print("-" * 45)

for agent_name in ["Copilot", "Devin", "OpenAI_Codex", "Cursor"]:
    agent_data = repeat_data[repeat_data["agent"] == agent_name]
    agent_reviewer_counts = agent_data.groupby("user").size()
    agent_repeat = agent_reviewer_counts[agent_reviewer_counts >= 5].index
    agent_repeat_data = agent_data[agent_data["user"].isin(agent_repeat)]

    results = []
    for user, group in agent_repeat_data.groupby("user"):
        n = len(group)
        mid = n // 2
        early = group.iloc[:mid]["is_approval"].mean()
        late = group.iloc[mid:]["is_approval"].mean()
        results.append({"early": early, "late": late, "delta": late - early})

    rdf = pd.DataFrame(results)
    print(
        f"{agent_name:<12} {len(agent_repeat):>5} "
        f"{rdf['early'].mean()*100:>11.1f} "
        f"{rdf['delta'].mean()*100:>+9.1f}"
    )
