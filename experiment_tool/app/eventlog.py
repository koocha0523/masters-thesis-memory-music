"""記録（生データ）を1行1件（JSON Lines）で書く。

規則5：生データは書いたあと書き換えない。ファイルは追記（"a"）でしか開かない。
サーバーを起動するたびに、参加者ごとに新しいファイルを作る（参加者ID_起動時刻.jsonl）。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def now_iso() -> str:
    """いまの時刻（日本時間ではなく世界標準時。ミリ秒まで）。"""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EventLog:
    """参加者ごと・サーバーの起動ごとに1ファイルへ追記する。"""

    def __init__(self, log_dir: Path, run_id: str, header: dict[str, Any]) -> None:
        self.log_dir = log_dir
        self.run_id = run_id
        self.header = header  # セッションの最初に書く、実験の設定
        self._lock = threading.Lock()
        self._started: set[str] = set()
        log_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, participant_id: str) -> Path:
        return self.log_dir / f"{participant_id}_{self.run_id}.jsonl"

    def _append(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def write(self, participant_id: str, context: dict[str, Any], event: str, **payload: Any) -> None:
        """出来事を1件書く。

        Args:
            participant_id: 参加者ID。
            context: どの記録にも入れる情報（条件、メモリのID、カフェの順番、いまの画面など）。
            event: 出来事の種類。
            payload: 出来事ごとの中身。
        """
        path = self._path(participant_id)
        with self._lock:
            if participant_id not in self._started:
                self._append(path, {
                    "ts": now_iso(), "participant_id": participant_id, "run_id": self.run_id,
                    "event": "session_start", **context, "settings": self.header,
                })
                self._started.add(participant_id)
            self._append(path, {
                "ts": now_iso(), "participant_id": participant_id, "run_id": self.run_id,
                "event": event, **context, **payload,
            })
