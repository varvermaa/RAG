from pathlib import Path

import boto3
from dotenv import load_dotenv

load_dotenv()  # AWS_PROFILE lives in .env

BUCKET = "recipe-rag-data-686333686193"
REGION = "us-east-2"
ROOT = Path(__file__).resolve().parents[1]

# data lives in S3, not git. local path -> S3 key
KEYS = {
    "data/indian_recipes.csv": "raw/indian_recipes.csv",
    "data/embeddings.npy": "embeddings/embeddings.npy",
    "data/recipes.json": "embeddings/recipes.json",
    "data/vocab.npy": "embeddings/vocab.npy",
    "data/vocab.json": "embeddings/vocab.json",
    "data/ingredient_names.json": "embeddings/ingredient_names.json",
    "data/ingredient_names.npy": "embeddings/ingredient_names.npy",
    "data/golden_set.json": "eval/golden_set.json",
    "data/golden_set_v2.json": "eval/golden_set_v2.json",
    "data/golden_filters.json": "eval/golden_filters.json",
    "tests/stable_questions.json": "eval/stable_questions.json",
    "log.jsonl": "logs/log.jsonl",
    "log_old.jsonl": "logs/log_old.jsonl",
}

_client = None


def _s3():
    # created on first use, so importing this module needs no AWS credentials
    global _client
    if _client is None:
        _client = boto3.client("s3", region_name=REGION)
    return _client


def _key(path):
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    if rel not in KEYS:
        raise KeyError(f"{rel} has no S3 key: add it to KEYS in storage.py")
    return rel, KEYS[rel]


def fetch(path):
    # download from S3 only when the local copy is missing
    rel, key = _key(path)
    local = ROOT / rel
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading s3://{BUCKET}/{key}")
        _s3().download_file(BUCKET, key, str(local))
    return str(local)


def push(path):
    # bucket versioning keeps the old copy
    rel, key = _key(path)
    print(f"uploading s3://{BUCKET}/{key}")
    _s3().upload_file(str(ROOT / rel), BUCKET, key)
