"""参加者の受け付け：割り付け表の次の行を、その人に割り振る（2026-11-18）。

本番は全員が同じURL（トップのページ）から入る。参加者はIDを入力しない。
同意の画面で「同意して始める」を押した人に（同意してから割り振る）、割り付け表の、まだ割り振っていない行を上から順に割り振り、専用の合言葉を作る。
合言葉はブラウザ（クッキー）に覚えさせるので、同じブラウザで同じURLを開き直せば、続きから再開できる。

筆者が1人ずつ専用のURLを出す形（tools/URLを発行する.py）も、これまでどおり使える。どちらも同じ関数で状態を作る。
"""

from __future__ import annotations

import asyncio
import csv
import json
import secrets
from pathlib import Path
from typing import Any

from .session import now_s

_LOCK = asyncio.Lock()  # 2人が同時に「同意して始める」を押しても、同じ行を割り振らないように


def make_state(state_dir: Path, row: dict[str, str], is_test: bool, entry: str,
               experiment: str | None = None) -> dict[str, Any]:
    """状態のファイルを作る（同じIDの人がすでにいれば失敗する）。entry は入り方（"shared" か "issued"）。"""
    token = secrets.token_urlsafe(24)  # 192ビットの無作為な文字列
    st = {"participant_id": row["participant_id"], "token": token, "block": row.get("block"),
          "condition": row["condition"], "memory_id": row.get("memory_id") or None,
          "cafe_order": list(row["cafe_order"]), "is_test": is_test, "issued_at": now_s(), "entry": entry,
          "admitted": False, "screen": None, "tasks": {}, "answers": {}}
    # 実験2（2026-12-01）：メモリは伏せた番号（memory_blind）だけを持つ。memory_id はサーバーが対応表から引く（状態に残さない）
    if row.get("memory_blind"):
        if row.get("memory_id"):
            raise ValueError("割り付け表の1行に memory_id と memory_blind の両方が書かれています")
        st["memory_blind"] = row["memory_blind"]
    if row.get("community"):  # どのコミュニティの案内から来たか（割り付け表の行の印）
        st["community"] = row["community"]
    if experiment and experiment != "実験1":
        st["experiment"] = experiment
    if row.get("ai_version"):  # AIへの指示の版（2026-11-18〜。書かなければ「本番」）
        st["ai_version"] = row["ai_version"]
    path = state_dir / f"{row['participant_id']}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    return st


def read_table(assignment_file: Path) -> list[dict[str, str]]:
    """割り付け表（「#」で始まる行は説明書き）。"""
    with assignment_file.open(encoding="utf-8") as f:
        return list(csv.DictReader(ln for ln in f if not ln.startswith("#")))


async def issue_next(state_dir: Path, assignment_file: Path, is_test: bool,
                     community: str | None = None, experiment: str | None = None) -> dict[str, Any] | None:
    """割り付け表の、まだ割り振っていない最初の行で状態を作る。表を使い切っていれば None。

    2026-12-01：割り付け表に community の列があれば、案内のURLの印（?c=）と同じ
    コミュニティの行から割り振る（カフェの順番を、コミュニティごとに半々にするため）。印がない・知らない印なら "0" の行。
    """
    async with _LOCK:
        used = {p.stem for p in state_dir.glob("*.json")}
        rows = read_table(assignment_file)
        if rows and "community" in rows[0]:
            known = {r["community"] for r in rows}
            want = community if community in known else "0"
            rows = [r for r in rows if r["community"] == want]
        for row in rows:
            if row["participant_id"] not in used:
                return make_state(state_dir, row, is_test, "shared", experiment)
        return None
