import boto3
from dotenv import load_dotenv

from config import ROOT, SETTINGS

load_dotenv()  # AWS_PROFILE lives in .env

BUCKET = SETTINGS["s3"]["bucket"]
FILES = SETTINGS["files"]  # name -> local path and S3 key. data lives in S3, not git

_client = None


def _s3():
    # created on first use, so importing this module needs no AWS credentials
    global _client
    if _client is None:
        _client = boto3.client("s3", region_name=SETTINGS["s3"]["region"])
    return _client


def local_path(name):
    return ROOT / FILES[name]["local"]


def fetch(name):
    # download from S3 only when the local copy is missing
    path = local_path(name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading s3://{BUCKET}/{FILES[name]['s3']}")
        _s3().download_file(BUCKET, FILES[name]["s3"], str(path))
    return str(path)


def push(name):
    # bucket versioning keeps the old copy
    print(f"uploading s3://{BUCKET}/{FILES[name]['s3']}")
    _s3().upload_file(str(local_path(name)), BUCKET, FILES[name]["s3"])
