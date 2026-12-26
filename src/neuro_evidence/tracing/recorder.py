"""실행 하나를 JSONL 파일 하나에 단계별로 남긴다."""
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


class Recorder:
    def __init__(self, runs_dir: Path, **header):
        self.run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
        runs_dir.mkdir(parents=True, exist_ok=True)
        self.path = runs_dir / f"{self.run_id}.jsonl"
        self._start = time.monotonic()
        self.log("start", **header)

    def log(self, event: str, **data) -> None:
        row = {"run_id": self.run_id, "event": event,
               "elapsed_s": round(time.monotonic() - self._start, 3), **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
