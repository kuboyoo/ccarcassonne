import gzip
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def load_traces(name: str) -> list[dict]:
    with gzip.open(DATA / name, "rt") as f:
        return [json.loads(line) for line in f]
