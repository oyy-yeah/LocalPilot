"""压测历史：每次 bench/sweep 结果落盘，可回看速度趋势。"""
from __future__ import annotations

import json
import time
from pathlib import Path

HISTORY_FILE = Path("logs/history.jsonl")


def record(kind: str, data: dict) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **data}
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load(limit: int = 50) -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    lines = HISTORY_FILE.read_text(encoding="utf-8").strip().splitlines()
    entries = []
    for line in lines[-limit:]:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries
