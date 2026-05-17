# Replication: Do Reviewers Develop Rubber-Stamping Habits for AI Agent PRs?

## Requirements

```bash
pip install -r requirements.txt
```

## Running

```bash
python 01_download_data.py       # Download AIDev data (~200MB)
python 02_reviewer_adaptation.py # Reproduce all paper results
```

## Key Parameters

- Minimum reviews per reviewer: 10 (repeat reviewer threshold)
- Heavy reviewer threshold: 20 (for decile analysis)
- Multi-agent reviewer threshold: 2+ agents reviewed

## Expected Output

All numbers reported in the paper (Table 1, Table 2, proxy control results).
