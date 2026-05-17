"""Reviewer Adaptation / Rubber-Stamping Analysis.

Reproduces all results in the paper:
- Population-level early/late approval rate shift
- Experience decile analysis
- Per-agent breakdown
- Proxy cross-agent control
- Review latency analysis
"""
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

RANDOM_STATE = 42
MIN_REVIEWS = 10

# Load data
reviews = pd.read_parquet("data/pr_reviews.parquet")
pr = pd.read_parquet("data/pull_request.parquet")

# Filter to human reviewers
human_reviews = reviews[reviews["user_type"] == "User"].copy()
human_reviews = human_reviews.merge(
    pr[["id", "agent", "created_at"]].rename(columns={"id": "pr_id", "created_at": "pr_created"}),
    on="pr_id", how="left"
)
human_reviews["submitted_at"] = pd.to_datetime(human_reviews["submitted_at"])
human_reviews["pr_created"] = pd.to_datetime(human_reviews["pr_created"])
human_reviews = human_reviews.sort_values(["user", "submitted_at"])
human_reviews["review_seq"] = human_reviews.groupby("user").cumcount() + 1
human_reviews["is_approval"] = (human_reviews["state"] == "APPROVED").astype(int)
human_reviews["is_cr"] = (human_reviews["state"] == "CHANGES_REQUESTED").astype(int)

# Repeat reviewers
reviewer_counts = human_reviews.groupby("user").size()
repeat_reviewers = reviewer_counts[reviewer_counts >= MIN_REVIEWS].index
repeat_data = human_reviews[human_reviews["user"].isin(repeat_reviewers)].copy()

print(f"Repeat reviewers (>={MIN_REVIEWS}): {len(repeat_reviewers)}")
print(f"Reviews from repeat reviewers: {len(repeat_data)}")

# === RESULT 1: Early/Late Split ===
print("\n" + "=" * 60)
print("RESULT 1: Early vs Late Approval Rate")
print("=" * 60)

results = []
for user, group in repeat_data.groupby("user"):
    n = len(group)
    mid = n // 2
    early = group.iloc[:mid]["is_approval"].mean()
    late = group.iloc[mid:]["is_approval"].mean()
    results.append({"user": user, "early": early, "late": late, "delta": late - early, "n": n})

shift_df = pd.DataFrame(results)
print(f"Mean early AR: {shift_df['early'].mean():.3f}")
print(f"Mean late AR: {shift_df['late'].mean():.3f}")
print(f"Mean delta: {shift_df['delta'].mean():+.4f}")
print(f"More approving: {(shift_df['delta'] > 0).sum()} ({(shift_df['delta'] > 0).mean()*100:.0f}%)")
print(f"Less approving: {(shift_df['delta'] < 0).sum()} ({(shift_df['delta'] < 0).mean()*100:.0f}%)")

stat, p = wilcoxon(shift_df["delta"].dropna().values)
print(f"Wilcoxon: stat={stat:.0f}, p={p:.2e}")

# === RESULT 2: Experience Decile ===
print("\n" + "=" * 60)
print("RESULT 2: Approval Rate by Experience Decile")
print("=" * 60)

heavy_reviewers = reviewer_counts[reviewer_counts >= 20].index
heavy_data = human_reviews[human_reviews["user"].isin(heavy_reviewers)].copy()
heavy_data["seq_norm"] = heavy_data.groupby("user")["review_seq"].transform(
    lambda x: (x - x.min()) / (x.max() - x.min() + 1e-10)
)
heavy_data["decile"] = pd.qcut(heavy_data["seq_norm"], 10, labels=False, duplicates="drop")

decile_rates = heavy_data.groupby("decile")["is_approval"].mean()
print("Decile  Approval%")
for d, rate in decile_rates.items():
    print(f"  {d}       {rate:.3f}")
print(f"\nShift (D0→D9): {decile_rates.iloc[-1] - decile_rates.iloc[0]:+.3f}")

# === RESULT 3: Per-Agent ===
print("\n" + "=" * 60)
print("RESULT 3: Per-Agent Breakdown")
print("=" * 60)

for agent in ["OpenAI_Codex", "Copilot", "Devin", "Cursor"]:
    agent_data = repeat_data[repeat_data["agent"] == agent]
    agent_reviewers = agent_data.groupby("user").filter(lambda x: len(x) >= 5)
    if len(agent_reviewers) < 30:
        continue
    agent_results = []
    for user, group in agent_reviewers.groupby("user"):
        n = len(group)
        mid = n // 2
        early = group.iloc[:mid]["is_approval"].mean()
        late = group.iloc[mid:]["is_approval"].mean()
        agent_results.append({"delta": late - early})
    agent_shift = pd.DataFrame(agent_results)
    print(f"{agent}: mean delta={agent_shift['delta'].mean():+.3f}, n_reviewers={len(agent_shift)}")

# === RESULT 4: Proxy Cross-Agent Control ===
print("\n" + "=" * 60)
print("RESULT 4: Proxy Control (Same Reviewer Across Agents)")
print("=" * 60)

reviewer_agents = repeat_data.groupby("user")["agent"].nunique()
multi_agent_reviewers = reviewer_agents[reviewer_agents >= 2].index
multi_data = repeat_data[repeat_data["user"].isin(multi_agent_reviewers)]
print(f"Multi-agent reviewers: {len(multi_agent_reviewers)}")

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
for agent in ["OpenAI_Codex", "Copilot", "Devin", "Cursor"]:
    ag = proxy_df[proxy_df["agent"] == agent]
    if len(ag) >= 5:
        print(f"  {agent}: mean delta={ag['delta'].mean():+.3f} (n={len(ag)})")

# === RESULT 5: Review Latency ===
print("\n" + "=" * 60)
print("RESULT 5: Review Latency")
print("=" * 60)

repeat_data["latency_h"] = (
    repeat_data["submitted_at"] - repeat_data["pr_created"]
).dt.total_seconds() / 3600
repeat_data["latency_h"] = repeat_data["latency_h"].clip(0, 720)

median_seq = repeat_data.groupby("user")["review_seq"].transform("median")
early_lat = repeat_data[repeat_data["review_seq"] <= median_seq]["latency_h"].median()
late_lat = repeat_data[repeat_data["review_seq"] > median_seq]["latency_h"].median()
print(f"Early reviews median latency: {early_lat:.1f}h")
print(f"Late reviews median latency: {late_lat:.1f}h")
