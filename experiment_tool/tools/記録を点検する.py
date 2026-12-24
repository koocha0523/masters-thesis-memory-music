"""記録（生データ）に「必ず入れるもの」がそろっているかを、件数と合否だけで表示する。

このプログラムは中身（発言、メモリ、答えの文）を表示しない。
表示するのは、参加者ID、出来事の件数、項目ごとの合否だけ。生データは読むだけで、書き換えない。

使い方:
    uv run python tools/記録を点検する.py                 # 設定.toml の raw_log_dir を調べる
    uv run python tools/記録を点検する.py --フォルダ パス
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import load_config  # noqa: E402
from app.session import SCREENS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

SETTINGS_KEYS = ["model", "model_digest", "ollama_version", "generation", "prompt_version", "prompt_template",
                 "catalog", "think", "num_ctx"]
COMMON_KEYS = ["participant_id", "condition", "memory_id", "cafe_order", "ts"]


def load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_participant(recs: list[dict[str, Any]]) -> list[tuple[str, int, bool]]:
    """項目ごとに（名前、件数、合否）を返す。"""
    ev = Counter(r["event"] for r in recs)
    by = defaultdict(list)
    for r in recs:
        by[r["event"]].append(r)
    starts = by["session_start"]
    entered = {r.get("screen") for r in by["screen_enter"]}
    exited = {r.get("screen") for r in by["screen_exit"]}
    replies = by["ai_reply"]
    answered = {r.get("part") for r in by["answers"]}
    finished = "end" in entered
    # 共通のURLから入った人は、割り振る前の画面で同意するので consent の画面には入らない（2026-12-01 点検の道具を直した）
    expected = set(SCREENS) - ({"consent"} if any(r.get("before_assignment") for r in by["consent"]) else set())
    out = [
        ("実験の設定（session_start）", len(starts),
         bool(starts) and all(all(k in s.get("settings", {}) for k in SETTINGS_KEYS) for s in starts)),
        ("参加者ID・条件・メモリのID・カフェの順番（全記録）", len(recs),
         all(all(k in r for k in COMMON_KEYS) for r in recs)),
        ("各画面に入った時刻", len(by["screen_enter"]), (not finished) or expected <= entered),
        ("各画面を出た時刻", len(by["screen_exit"]), (not finished) or expected - {"end"} <= exited),
        ("参加者の発言", ev["chat_user"], True),
        ("AIの画面に出た答え", len(replies), all("shown_text" in r and "cards" in r for r in replies)),
        ("AIの道具の呼び出し（検索の言葉と返った曲）", sum(len(r.get("tool_calls", [])) for r in replies),
         all(all("query" in c and "returned_ids" in c for c in r.get("tool_calls", [])) for r in replies)),
        ("点検で止めた回（答えの記録の blocked_count）", sum(r.get("blocked_count", 0) for r in replies),
         all("blocked_count" in r and "attempts" in r for r in replies)),
        # 曲が0曲の答えは、AIが「検索しない（なし）」と決めたときだけ合（2026-11-15。検索の言葉が空になる不具合があった）
        ("曲を1曲も出さなかった答え", sum(1 for r in replies if not r.get("cards")),
         all(r.get("cards") or str(r.get("plan_raw", "")).strip() == "なし" for r in replies)),
        ("待った時間と作った時間", len(replies), all("wait_s" in r and "gen_s" in r for r in replies)),
        ("提案した5曲と並べた順", len(replies),
         all("display_position" in r and "ai_order" in r for r in replies)),
        ("試聴（曲ID、開始・停止、秒数）", ev["listen"],
         all(all(k in r for k in ("song_id", "action", "position_s", "listened_s")) for r in by["listen"])),
        ("選んだ／外した曲と出どころ", ev["pick"],
         all(all(k in r for k in ("song_id", "action", "first_seen", "seen_in_ai", "display_position")) for r in by["pick"])),
        ("課題の終わりの選曲", ev["final_selection"], (not finished) or ev["final_selection"] >= 3),
        ("質問の答え（自信2問・じょうご3問・事後・事前）", len(by["answers"]),
         (not finished) or {"conf1", "conf2", "pre", "funnel1", "funnel2", "funnel3", "post"} <= answered),
        ("データ取り消しの申し出", ev["withdrawal_request"], True),
    ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="記録に必ず入れるものがそろっているかを調べる")
    ap.add_argument("--フォルダ", type=Path)
    args = ap.parse_args()
    folder = args.フォルダ or load_config().raw_log_dir
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        logger.info("記録のファイルがありません: %s", folder)
        return
    per: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in files:
        per[p.name.split("_")[0]].extend(load(p))
    all_ok = True
    for pid, recs in sorted(per.items()):
        recs.sort(key=lambda r: r["ts"])
        last = [r.get("screen") for r in recs if r["event"] == "screen_enter"][-1:] or ["（入場前）"]
        logger.info("\n== %s（記録 %d件、いまの画面 %s）", pid, len(recs), last[0])
        for name, n, ok in check_participant(recs):
            all_ok &= ok
            logger.info("  %s  %-4d %s", "合" if ok else "否", n, name)
    logger.info("\n全体: %s", "すべて合" if all_ok else "否があります")


if __name__ == "__main__":
    main()
