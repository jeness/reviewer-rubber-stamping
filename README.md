# Habituation at the Gate: Rising Approval and Declining Scrutiny in Human Review of AI Agent Code

Analysis code for *"Habituation at the Gate: Rising Approval and Declining
Scrutiny in Human Review of AI Agent Code"* (KDD '26 Agentic SE Workshop).

Paper: https://openreview.net/forum?id=2ZvHEHw4IZ

## Repository structure

```text
01-06_*.py     Core replication pipeline (see table below)
07_*.py        Supplementary exploratory analysis (change-point detection)
08_*.py        Calendar-based human PR control (§3.5, Figure 2)
09_*.py        Inline comment-effort analysis (§3.2)
requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt

python 01_download_data.py       # downloads AIDev tables to ../../data/ (~200MB+)
python 02_reviewer_adaptation.py # sanity check: should print 400 repeat reviewers, 11,429 reviews
```

No credentials or API keys are required — every table used by these scripts,
including the human-PR comparison data for `08_calendar_control.py`, ships as
a regular file in the `hao-li/AIDev` HuggingFace dataset.

## Core idea

Code review is the human gate between an AI coding agent's pull request and
deployed software. That gate is only meaningful if reviewers keep up
consistent scrutiny as they accumulate experience with agent-generated code.

The **rubber-stamping hypothesis**: after repeatedly approving agent PRs with
few defects, a reviewer may gradually reduce inspection effort and start
approving reflexively, rather than rationally raising their approval
threshold based on genuinely improving code quality.

Central question:

```text
Do individual reviewers become systematically more approving of AI agent
pull requests as they accumulate reviewing experience?
```

The analysis strategy is a **within-reviewer longitudinal comparison**: each
repeat reviewer is their own control. Reviews are sorted chronologically per
reviewer and split into an early and a late episode (or pooled into
experience deciles); the shift in approval rate, review latency, and inline
comment effort is then measured for the same person over time, so the result
cannot be explained by a change in *which* reviewers are active.

## Main components

- **Longitudinal design** — per-reviewer early/late split and
  within-reviewer experience-decile pooling (`02_reviewer_adaptation.py`)
- **Per-agent breakdown** — does the shift hold separately for Copilot,
  Devin, Codex, and Cursor? (`03_per_agent_breakdown.py`)
- **Proxy cross-agent control** — reviewers who cover ≥2 agents, to check
  whether the shift is reviewer-general rather than driven by one agent's
  code quality improving (`04_cross_agent_control.py`)
- **Experience-vs-calendar sensitivity check** — per-reviewer logistic
  regression separating within-reviewer experience from calendar time
  (`05_logistic_regression.py`)
- **Calendar-based human-PR control** — the same reviewer pool and
  repositories, but reviewing human-authored PRs, to check whether reviewers
  are simply becoming more lenient overall (`08_calendar_control.py`)
- **Review-effort proxy** — inline comment count and word count as a proxy
  for inspection depth, correlated against the approval-rate shift
  (`09_comment_effort.py`)

## Reproducing results

```bash
python 01_download_data.py
```

### Population-level trend (§3.1, Table 1, Figure 1)

```bash
python 02_reviewer_adaptation.py
```

### Per-agent and cross-agent robustness (§3.3, §3.4, Table 2)

```bash
python 03_per_agent_breakdown.py
python 04_cross_agent_control.py
```

### Sensitivity checks (§4.1)

```bash
python 05_logistic_regression.py
python 06_observation_window.py
```

### Calendar-based human-PR control (§3.5, Figure 2)

```bash
python 08_calendar_control.py    # writes ../figures/approval_rate_trend.pdf
```

### Review-effort / inline comment analysis (§3.2)

```bash
python 09_comment_effort.py
```

| Script | Description | Paper Section |
|--------|-------------|---------------|
| `01_download_data.py` | Download AIDev parquet files from HuggingFace | — |
| `02_reviewer_adaptation.py` | Main analysis: early/late split, deciles, latency | §3.1, Table 1, Figure 1 |
| `03_per_agent_breakdown.py` | Per-agent approval rate shift | §3.3, Table 2 |
| `04_cross_agent_control.py` | Proxy cross-agent control (108 multi-agent reviewers) | §3.4 |
| `05_logistic_regression.py` | Experience vs. calendar time regression | §4.1 |
| `06_observation_window.py` | Observation window and reviewer span statistics | §2.1, §4.5 |
| `07_changepoint_detection.py` | Supplementary: PELT change-point detection | — (exploratory, not in paper) |
| `08_calendar_control.py` | Calendar-based human PR control, writes `../figures/approval_rate_trend.pdf` | §3.5, Figure 2 |
| `09_comment_effort.py` | Inline comment count / word count decline, early-late + decile | §3.2 |

## Key workshop results

Across 400 repeat reviewers and 11,429 reviews over a 207-day window,
reviewers become measurably more approving — and less thorough — as they
gain experience with AI agent pull requests.

| Metric | Result |
| --- | --- |
| Cohort | 400 repeat reviewers (≥10 reviews each), 11,429 reviews |
| Population-level approval shift (paired early/late) | 30.1% → 36.8% (+6.7pp), Wilcoxon *p* < 10⁻⁶ |
| Experience-decile approval shift (D1 → D10) | 27.9% → 42.4% (+14.5pp) |
| Individual-level direction | 52% more approving, 28% less, 20% unchanged |
| Inline comments per review | 1.01 → 0.79 (−22%) |
| Comment word count per review | 18.6 → 13.5 words (−28%) |
| Correlation, ΔAR vs. Δcomments | Spearman ρ = −0.556, *p* < 10⁻⁴ |
| Review latency | 3.9h → 13.5h median (+3.5×) |
| Strongest per-agent shift | Copilot +9.1pp (n=241) |
| Calendar human-PR control | agent AR overtakes human AR by ~10pp by June 2025 |

The joint pattern — rising approval, declining comment effort, and
increasing queue time — is most consistent with reflexive habituation under
growing workload rather than rational trust calibration alone.

## Scope and limitations

This analysis targets a specific, bounded claim: within-reviewer behavioral
change on AI-agent pull requests in the AIDev corpus. It does not claim to:

- establish causality — agent code may have genuinely improved over the
  observation window, which would make rising approval rational rather than
  habituative; there is no direct measure of agent code quality over time
- generalize beyond repositories with >100 GitHub stars — enterprise or
  private repositories may differ
- generalize beyond a 207-day observation window
- support reliable per-agent conclusions for Codex (n=51) or Cursor (n=18) —
  both are underpowered for agent-specific claims
- treat the calendar-based human-PR control as a fully controlled,
  within-reviewer paired test — it is a population-level comparison, and
  human PR review volume drops sharply after June 2025 (n=207 in July),
  adding noise to the late-period estimate
- rule out that the latency increase reflects changes in PR submission
  timing rather than reviewer behavior

These limitations are stated explicitly in the paper (§4.5) and are not
resolved by this repository; they bound how the results should be read.

## Artifact contents

This repository includes:

- the full replication pipeline (`01`–`06`, `08`–`09`) covering every
  quantitative claim in the paper
- a supplementary exploratory analysis (`07`, change-point detection; not
  part of the paper's result set)
- data-download tooling against the public `hao-li/AIDev` HuggingFace
  dataset — no GitHub API crawl or credentials required
- the script that regenerates Figure 2 (`08_calendar_control.py`, writes
  `../figures/approval_rate_trend.pdf`)

It does not include: the AIDev dataset itself (downloaded on demand,
~200MB+), or pre-computed result files — every number is produced fresh from
the downloaded data.

## Key Parameters

- Repeat reviewer threshold: ≥10 reviews total
- Heavy reviewer threshold: ≥50 reviews total
- Per-agent threshold (Table 2): ≥5 reviews for that specific agent
- Cross-agent control: reviewers with ≥2 agents (from full pool of 2,494)
- Cross-agent pair threshold: ≥5 reviews per (reviewer, agent) pair
- Logistic regression: excludes 57 reviewers with no outcome variation

## Citation

```bibtex
@inproceedings{yu2026habituation,
  title={Habituation at the Gate: Rising Approval and Declining Scrutiny in Human Review of AI Agent Code},
  author={Haoran Yu and Lifei Liu and Xiaochong Jiang and Yuwen Jia and Su Wang and Pin Qian and Yihang Chen},
  booktitle={ACM KDD 2026 Agentic SE Workshop},
  year={2026},
  url={https://openreview.net/forum?id=2ZvHEHw4IZ}
}
```

## License

MIT — see [LICENSE](LICENSE).
