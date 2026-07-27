"""Calendar-Based Human PR Control (Section 3.5, Figure 2).

Compares monthly approval rate for agent PRs vs. human-authored PRs from the
same repositories and (overlapping) reviewer pool. Ported from the sibling
ICONIP-revision figure script (`fig_calendar()` in
../../paper-d2-iconip/scripts/05_figures.py), adapted to this repo's script
conventions and extended with the population-level counts reported in the
paper text (human PR / review / reviewer totals, agent-human reviewer
overlap).

Requires two additional AIDev files beyond the core pipeline:
    human_pull_request.parquet
    human_pr_reviews_crawled.jsonl
Both are downloaded by 01_download_data.py alongside the agent-side tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom

DATA_DIR = "../../data"
FIG_OUT = "../figures/approval_rate_trend.pdf"

print("=" * 70)
print("CALENDAR-BASED HUMAN PR CONTROL")
print("=" * 70)

# === Load agent-side data (same tables as 02/06/07) ===
reviews = pd.read_parquet(f"{DATA_DIR}/pr_reviews.parquet")
pr = pd.read_parquet(f"{DATA_DIR}/pull_request.parquet")

agent = reviews[reviews["user_type"] == "User"].copy()
agent = agent.merge(
    pr[["id", "created_at"]].rename(columns={"id": "pr_id"}),
    on="pr_id", how="left",
)
agent["submitted_at"] = pd.to_datetime(agent["submitted_at"])
agent["month"] = agent["submitted_at"].dt.to_period("M").astype(str)
agent["appr"] = (agent["state"] == "APPROVED").astype(int)

# === Load human-side data (crawled human-authored PRs, same repos) ===
hpr = pd.read_parquet(f"{DATA_DIR}/human_pull_request.parquet")
hr_reviews = pd.read_json(f"{DATA_DIR}/human_pr_reviews_crawled.jsonl", lines=True)

human_reviews = hr_reviews[hr_reviews["user_type"] == "User"].copy() \
    if "user_type" in hr_reviews.columns else hr_reviews.copy()
human_reviews["submitted_at"] = pd.to_datetime(human_reviews["submitted_at"])
human_reviews["month"] = human_reviews["submitted_at"].dt.to_period("M").astype(str)
human_reviews["appr"] = (human_reviews["state"] == "APPROVED").astype(int)

# === RESULT 1: Population-Level Counts ===
print("\n" + "=" * 70)
print("RESULT 1: Population-Level Counts")
print("=" * 70)

n_human_prs = hpr["id"].nunique() if "id" in hpr.columns else len(hpr)
n_human_reviews = len(human_reviews)
human_reviewer_col = "user" if "user" in human_reviews.columns else "login"
n_human_reviewers = human_reviews[human_reviewer_col].nunique()

agent_reviewer_col = "user" if "user" in agent.columns else "login"
agent_reviewers = set(agent[agent_reviewer_col].unique())
human_reviewers_set = set(human_reviews[human_reviewer_col].unique())
overlap_reviewers = agent_reviewers & human_reviewers_set

print(f"Human-authored PRs: {n_human_prs}")
print(f"Human PR reviews: {n_human_reviews}")
print(f"Unique human-PR reviewers: {n_human_reviewers}")
print(f"Reviewers in both agent- and human-PR pools: {len(overlap_reviewers)}")

# === RESULT 2: Monthly Approval Rate, Agent vs. Human ===
print("\n" + "=" * 70)
print("RESULT 2: Monthly Approval Rate (Overlapping Months)")
print("=" * 70)

agent_monthly = agent.groupby("month").agg(n=("appr", "count"), ar=("appr", "mean")).reset_index()
human_monthly = human_reviews.groupby("month").agg(n=("appr", "count"), ar=("appr", "mean")).reset_index()

common_months = sorted(set(agent_monthly["month"]) & set(human_monthly["month"]))
am = agent_monthly[agent_monthly["month"].isin(common_months)].reset_index(drop=True)
hm = human_monthly[human_monthly["month"].isin(common_months)].reset_index(drop=True)

for _, r in am.iterrows():
    hr_row = hm[hm["month"] == r["month"]]
    hr_ar = hr_row["ar"].values[0] * 100 if len(hr_row) else float("nan")
    hr_n = hr_row["n"].values[0] if len(hr_row) else 0
    print(f"  {r['month']}: agent AR={r['ar']*100:.1f}% (n={r['n']:.0f})  "
          f"human AR={hr_ar:.1f}% (n={hr_n:.0f})")

if len(am) and len(hm):
    first_month = common_months[0]
    last_month = common_months[-1]
    a_first = am.iloc[0]["ar"] * 100
    h_first = hm.iloc[0]["ar"] * 100
    a_last = am.iloc[-1]["ar"] * 100
    h_last = hm.iloc[-1]["ar"] * 100
    print(f"\n{first_month}: agent {a_first:.1f}% vs human {h_first:.1f}% "
          f"(delta={a_first - h_first:+.1f}pp)")
    print(f"{last_month}: agent {a_last:.1f}% vs human {h_last:.1f}% "
          f"(delta={a_last - h_last:+.1f}pp)")

# === FIGURE: Two-panel calendar plot (approval rate + review volume) ===
print("\n" + "=" * 70)
print("Rendering figure")
print("=" * 70)


def _ci(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    lo, hi = binom.interval(0.95, n, k / n)
    return (lo / n, hi / n)


am_ci = [_ci(int(r["ar"] * r["n"]), int(r["n"])) for _, r in am.iterrows()]
hm_ci = [_ci(int(r["ar"] * r["n"]), int(r["n"])) for _, r in hm.iterrows()]

fig, (ax, ax2) = plt.subplots(
    2, 1, figsize=(6.0, 3.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True,
)
ax.plot(am["month"], am["ar"] * 100, marker="o", color="#1f78b4", label="Agent PRs")
ax.plot(hm["month"], hm["ar"] * 100, marker="s", color="#a6324c", label="Human PRs")
ax.fill_between(am["month"], [c[0] * 100 for c in am_ci], [c[1] * 100 for c in am_ci],
                 alpha=0.2, color="#1f78b4")
ax.fill_between(hm["month"], [c[0] * 100 for c in hm_ci], [c[1] * 100 for c in hm_ci],
                 alpha=0.2, color="#a6324c")
ax.set_ylabel("Approval Rate (%)")
ax.set_title("Monthly Approval Rate: Agent PRs vs Human PRs\n"
              "(Same reviewer pool, same repositories)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

width = 0.4
x = np.arange(len(common_months))
ax2.bar(x - width / 2, am["n"], width=width, label="Agent", color="#1f78b4", alpha=0.7)
ax2.bar(x + width / 2, hm["n"], width=width, label="Human", color="#a6324c", alpha=0.7)
short_labels = [m[2:] if m.startswith("20") else m for m in common_months]
ax2.set_xticks(x)
ax2.set_xticklabels(short_labels)
ax2.set_ylabel("Reviews (K)")
ax2.legend(fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig(FIG_OUT)
plt.close(fig)
print(f"Saved figure to {FIG_OUT}")
