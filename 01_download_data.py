"""Download required AIDev tables.

DEST matches the DATA_DIR="../../data" convention used by every other script
in this folder (run this from inside scripts/).
"""
import os
from huggingface_hub import hf_hub_download

REPO = "hao-li/AIDev"
DEST = "../../data"
os.makedirs(DEST, exist_ok=True)

# pull_request.parquet / pr_reviews.parquet: core pipeline (01-07).
# pr_review_comments_v2.parquet: needed by 07_changepoint_detection.py.
# human_pull_request.parquet / human_pr_reviews_crawled.jsonl: needed by
# 08_calendar_control.py (Section 3.5, Figure 2) — no live GitHub crawl
# required, both ship as regular files in the same HuggingFace dataset.
FILES = [
    "pull_request.parquet",
    "pr_reviews.parquet",
    "pr_review_comments_v2.parquet",
    "human_pull_request.parquet",
    "human_pr_reviews_crawled.jsonl",
]

for f in FILES:
    print(f"Downloading {f}...")
    hf_hub_download(repo_id=REPO, filename=f, repo_type="dataset", local_dir=DEST)

print("Done.")
