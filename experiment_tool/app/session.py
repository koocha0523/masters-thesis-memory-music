"""参加者の状態（どの画面にいるか、選んだ曲、会話）の保存と、同時に受けられる人数の管理。

状態はサーバー側のファイルに保存する（参加者ごとに1つの JSON）。同じURLを開き直せば、続きから再開できる。
状態のファイルは途中で書き換わるので、生データ（05_生データ）とは別の場所に置く。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 画面の順番（入口の待機は状態の外。admitted=False のあいだ。待ったあとに入れた人だけ、同意の前に "ready"＝順番が来た画面）
# 課題1・課題2の前には「始める」を押す画面を置く（時計はそこで押したときから動く）
# 課題2のあとは、じょうご型の2問 → ChatGPT のメモリの1問 → 種明かし
# 2026-11-18：じょうご型を3問に（funnel3 を足した）。メモリの1問は生成AI全体に広げた
# 2026-11-17 Figma の UI案 v1（Material 3）に合わせた：
#   - 練習の「始める」の画面は、練習の画面の上の案内（TU-0）にした（practice_intro をなくした）
#   - 休憩は、課題2の「始める」の画面（P-2「おつかれさまでした」）にまとめた（break をなくした）
#   - 年齢などの質問（pre）を最後にまとめた。設定 [ui] survey_at_end = false で、これまでどおり最初に戻せる
# 2026-11-19：各課題の直後に、選んだ曲への自信を1問聞く画面（conf1・conf2）を足した
SCREENS = ["consent", "practice", "task1_intro", "task1", "conf1", "task2_intro", "task2", "conf2",
           "funnel1", "funnel2", "funnel3", "post", "pre", "debrief", "end"]
SCREENS_SURVEY_FIRST = ["consent", "pre", "practice", "task1_intro", "task1", "conf1", "task2_intro", "task2", "conf2",
                        "funnel1", "funnel2", "funnel3", "post", "debrief", "end"]
# 前の形の画面にいる人（作り直す前に出したURL）の行き先
LEGACY_NEXT = {"practice_intro": "practice", "break": "task2_intro"}
FINISHED = {"end", "declined"}


def new_task_state(cafe: str, memory: bool) -> dict[str, Any]:
    """課題1つ分の状態。memory は「この課題でメモリを入れるか」。"""
    # phase: "open"（相談できる）→ "closing"（時間切れ。相談はできず、試聴と入れ替えだけできる）
    return {"cafe": cafe, "memory": memory, "chat": [], "picks": [], "provenance": {}, "seen_ids": [],
            "last_pick_change_at": None, "busy": False, "phase": "open", "closed_at": None}


class SessionStore:
    """参加者の状態をファイルで持つ。"""

    def __init__(self, state_dir: Path, max_active: int, heartbeat_timeout_s: int) -> None:
        self.dir = state_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_active = max_active
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self._by_token: dict[str, str] = {}
        self._cache: dict[str, dict[str, Any]] = {}
        self.admit_count = 0  # 起動してから入場させた人数（枠を譲った人を後ろに回すのに使う）
        self._locks: dict[str, asyncio.Lock] = {}
        self.reload()

    def reload(self) -> None:
        """状態のフォルダを読み直す（URLを新しく出したときなど）。"""
        for p in self.dir.glob("*.json"):
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                logger.error("状態のファイルを読めない: %s (%s)", p.name, e)
                continue
            pid = st["participant_id"]
            self._by_token[st["token"]] = pid
            self._cache.setdefault(pid, st)

    def find(self, token: str) -> dict[str, Any] | None:
        """合言葉から参加者の状態を探す。"""
        if token not in self._by_token:
            self.reload()
        pid = self._by_token.get(token)
        return self._cache.get(pid) if pid else None

    def lock(self, pid: str) -> asyncio.Lock:
        return self._locks.setdefault(pid, asyncio.Lock())

    def save(self, st: dict[str, Any]) -> None:
        """状態を書く（いったん別名で書いてから入れ替える。途中で止まっても壊れないように）。"""
        p = self.dir / f"{st['participant_id']}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        self._cache[st["participant_id"]] = st
        self._by_token[st["token"]] = st["participant_id"]

    # ---- 同時に受けられる人数 ----

    def _recent(self, st: dict[str, Any], now: float) -> bool:
        return now - float(st.get("last_seen") or 0) < self.heartbeat_timeout_s

    def active_count(self, now: float) -> int:
        """いま実験中（入場ずみ、終わっていない、最近画面から連絡がある）の人数。"""
        return sum(1 for st in self._cache.values()
                   if st.get("admitted") and st.get("screen") not in FINISHED and self._recent(st, now))

    def try_admit(self, st: dict[str, Any], now: float) -> bool:
        """入場させてよいかを決める。待っている人の中では、先に来た人から入れる。"""
        if st.get("admitted"):
            return True
        st.setdefault("waiting_since", now)
        free = self.max_active - self.active_count(now)
        if free <= 0:
            return False
        # 順番が来たのに3分「始める」を押さず、枠を譲った人（yield_after）は、そのあと誰か1人が入るまで後ろに回す。
        # 誰かが入れば、もとの待ち始めの時刻のまま列の先頭に戻る
        waiting = sorted((s for s in self._cache.values()
                          if not s.get("admitted") and s.get("waiting_since") and self._recent(s, now)
                          and s.get("screen") not in FINISHED),
                         key=lambda s: (s.get("yield_after") == self.admit_count, s["waiting_since"]))
        ahead = [s["participant_id"] for s in waiting[:free]]
        if st["participant_id"] not in ahead:
            return False
        st["admitted"] = True
        st["admitted_at"] = now
        self.admit_count += 1
        return True

    def give_way(self, st: dict[str, Any]) -> None:
        """順番が来たのに時間内に「始める」を押さなかった人の枠を、次の人に譲る（列には残る）。"""
        st["admitted"] = False
        st["yield_after"] = self.admit_count

    def waiting_position(self, st: dict[str, Any], now: float) -> int:
        waiting = sorted((s for s in self._cache.values()
                          if not s.get("admitted") and s.get("waiting_since") and self._recent(s, now)),
                         key=lambda s: s["waiting_since"])
        ids = [s["participant_id"] for s in waiting]
        return ids.index(st["participant_id"]) + 1 if st["participant_id"] in ids else 1


def now_s() -> float:
    return time.time()
