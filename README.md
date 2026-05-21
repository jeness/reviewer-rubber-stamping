# Replication: Human Reviewers Approve More but Rush Less

## Requirements

```bash
pip install -r requirements.txt
```

## Data

Download AIDev data to `../../data/` (or adjust `DATA_DIR` in each script):

```bash
python 01_download_data.py       # Download AIDev data (~200MB)
```

## Scripts

| Script | Description | Paper Section |
|--------|-------------|---------------|
| `01_download_data.py` | Download AIDev parquet files from HuggingFace | — |
| `02_reviewer_adaptation.py` | Main analysis: early/late split, deciles, latency | §3.1, Table 1, Figure 1 |
| `03_per_agent_breakdown.py` | Per-agent approval rate shift | §3.2, Table 2 |
| `04_cross_agent_control.py` | Proxy cross-agent control (108 multi-agent reviewers) | §3.3 |
| `05_logistic_regression.py` | Experience vs. calendar time regression | §4.1 |
| `06_observation_window.py` | Observation window and reviewer span statistics | §2.1, §4.5 |

## Running

```bash
python 01_download_data.py
python 02_reviewer_adaptation.py
python 03_per_agent_breakdown.py
python 04_cross_agent_control.py
python 05_logistic_regression.py
python 06_observation_window.py
```

## Key Parameters

- Repeat reviewer threshold: ≥10 reviews total
- Heavy reviewer threshold: ≥50 reviews total
- Per-agent threshold (Table 2): ≥5 reviews for that specific agent
- Cross-agent control: reviewers with ≥2 agents (from full pool of 2,494)
- Cross-agent pair threshold: ≥5 reviews per (reviewer, agent) pair
- Logistic regression: excludes 57 reviewers with no outcome variation
