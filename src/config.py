import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(name):
    with open(Path(__file__).with_name(name), encoding="utf-8") as f:
        return json.load(f)


CONFIG = read_json("retrieval_config.json")  # beta, RRF constant and K of every retrieval step
SETTINGS = read_json("settings.json")  # models, files, S3, evaluation and tuning
MODELS = SETTINGS["models"]
