"""実験の流れ（画面の順番、時間切れ、質問の答え、画面に送る中身）。

規則3：view() が画面（ブラウザ）に送る中身を作る。ここにメモリの文章・メモリのID・条件は入れない
（条件は種明かしの画面でだけ、文面として伝える）。

2026-11-17 画面を Figma の UI案 v1（Material 3）に合わせて作り直した。筆者がまだ決めていない形は、
設定ファイルの [ui] で切り替えられるようにし、初めの値は Figma の形（仮）にした：
  survey_at_end    = true  年齢などの質問を最後にまとめる
  tutorial         = true  練習は、光った所を押して進む使い方の練習。本物のAIは呼ばない
  finish_needs_all = true  延長中、8曲そろうまで「終了」を押せない
"""

from __future__ import annotations

import heapq
import logging
from typing import Any

from .session import LEGACY_NEXT, SCREENS, SCREENS_SURVEY_FIRST, now_s, new_task_state
from .services import Services

logger = logging.getLogger(__name__)

TASK_SCREENS = {"practice", "task1", "task2"}
INTROS = {"practice_intro": "practice", "task1_intro": "task1", "task2_intro": "task2"}  # practice_intro は前の形の人だけ
CAFE_OF = {"practice": lambda st: "C", "task1": lambda st: st["cafe_order"][0], "task2": lambda st: st["cafe_order"][1]}
SURVEY = {"pre": "事前", "post": "事後"}
CONF = {"conf1": 1, "conf2": 2}  # 各課題の直後の、選んだ曲への自信（2026-11-19）。答えの id は confidence_task1 / confidence_task2
UI_DEFAULTS = {"survey_at_end": True, "tutorial": True, "finish_needs_all": True}
# 待ち時間の見込みに使う、画面ごとの目安の秒数（少し長め。パイロットの記録が集まったら、記録から出し直す。待機画面の設計.md の2節）
GUESS_S = {"ready": 60, "consent": 120, "pre": 60, "practice": 240, "practice_intro": 60, "task1_intro": 60,
           "break": 120, "task2_intro": 180, "conf1": 20, "conf2": 20, "funnel1": 30, "funnel2": 30, "funnel3": 30, "funnel4": 30, "post": 30, "debrief": 90, "end": 0}


class Flow:
    """画面の順番と、画面に送る中身。"""

    def __init__(self, svc: Services) -> None:
        self.svc = svc
        self.cfg = svc.cfg
        self.ui = {**UI_DEFAULTS, **{k: bool(v) for k, v in self.cfg.raw.get("ui", {}).items()}}
        order = SCREENS if self.ui["survey_at_end"] else SCREENS_SURVEY_FIRST
        # じょうご型の画面の数は、質問のファイルの「じょうご」の問いの数に合わせる（実験1は3問、実験2は4問。2026-12-01）
        n_funnel = len(self.svc.texts.questions.get("じょうご", []))
        funnels = [f"funnel{i + 1}" for i in range(n_funnel)]
        i = order.index("funnel1")
        self.order = order[:i] + funnels + [s for s in order[i:] if not s.startswith("funnel")]
        self.funnel = {name: k for k, name in enumerate(funnels)}

    @property
    def tutorial_on(self) -> bool:
        """練習を台本どおりの使い方の練習にするか（台本の文面がなければ、これまでどおりAIと話す練習）。"""
        return self.ui["tutorial"] and bool(self.svc.texts.tutorial.get("steps"))

    # ---- 記録 ----

    def context(self, st: dict[str, Any]) -> dict[str, Any]:
        """どの記録にも入れる情報。"""
        screen = st.get("screen")
        ctx = {"condition": st["condition"], "memory_id": st.get("memory_id"), "cafe_order": st["cafe_order"],
               "block": st.get("block"), "is_test": st.get("is_test", False), "screen": screen}
        # 実験2の印（2026-12-01）。実験1の人の記録には足さない。memory_blind は伏せた番号（M5 など）で、memory_id は入れない
        for k in ("experiment", "memory_blind", "community"):
            if st.get(k):
                ctx[k] = st[k]
        if screen in TASK_SCREENS:
            t = st["tasks"][screen]
            ctx.update({"task": screen, "cafe": t["cafe"], "task_memory": t["memory"],
                        "cafe_image": self.svc.texts.cafes[t["cafe"]].image_id,  # どの絵を見せたか（2-7）
                        "order": {"practice": 0, "task1": 1, "task2": 2}[screen]})
        return ctx

    def log(self, st: dict[str, Any], event: str, **payload: Any) -> None:
        self.svc.log.write(st["participant_id"], self.context(st), event, **payload)

    # ---- 画面の移動 ----

    def _limit(self, screen: str) -> int:
        if screen == "practice" and self.tutorial_on:
            return 0  # 使い方の練習は時間を区切らない（画面の時計は「10:00」のまま止めて見せる）
        return {"practice": self.cfg.practice_seconds, "task1": self.cfg.task_seconds,
                "task2": self.cfg.task_seconds}.get(screen, 0)

    def enter(self, st: dict[str, Any], screen: str, reason: str) -> None:
        """次の画面へ移る。出た時刻と入った時刻を記録する。"""
        now = now_s()
        old = st.get("screen")
        if old:
            if old in TASK_SCREENS:
                t = st["tasks"][old]
                self.log(st, "final_selection", picks=[{"song_id": sid, **t["provenance"].get(sid, {})}
                                                       for sid in t["picks"]],
                         n_picks=len(t["picks"]), last_pick_change_at=t["last_pick_change_at"])
            self.log(st, "screen_exit", duration_s=round(now - float(st.get("screen_entered_at") or now), 3),
                     reason=reason)
        st["screen"] = screen
        st["screen_entered_at"] = now
        limit = self._limit(screen)
        st["deadline"] = now + limit if screen in TASK_SCREENS and limit > 0 else None
        if screen in TASK_SCREENS and screen not in st["tasks"]:
            st["tasks"][screen] = new_task_state(CAFE_OF[screen](st),
                                                 memory=(screen == "task2" and st["condition"] == "other"))
        self.log(st, "screen_enter", deadline=st["deadline"])

    def next_screen(self, screen: str) -> str:
        if screen in LEGACY_NEXT:
            return LEGACY_NEXT[screen]
        return self.order[self.order.index(screen) + 1]

    def tick(self, st: dict[str, Any]) -> bool:
        """時間を見て、課題を「やわらかく」終える。変えたら True。

        制限時間が来たら、新しい相談だけを止める（作っている途中の返事は届ける）。そこから grace_seconds のあいだは
        試聴と入れ替えだけでき、「終了」か延長の時間切れで次へ進む。
        """
        screen = st.get("screen")
        if screen not in TASK_SCREENS or not st.get("deadline") or now_s() < st["deadline"]:
            return False
        t = st["tasks"][screen]
        if t.get("phase", "open") == "open":
            t["phase"] = "closing"
            t["closed_at"] = st["deadline"]
            st["deadline"] = st["deadline"] + self.cfg.grace_seconds
            self.log(st, "time_up", n_picks=len(t["picks"]), ai_busy=bool(t.get("busy")),
                     grace_seconds=self.cfg.grace_seconds)
            if now_s() < st["deadline"]:
                return True
        self.log(st, "grace_over", n_picks=len(t["picks"]))
        self.enter(st, self.next_screen(screen), reason="grace_timeout")
        return True

    # ---- 質問 ----

    def questions(self, st: dict[str, Any], screen: str) -> list[dict[str, Any]]:
        # 画面ではカフェの名前を出さず、課題の順に「カフェ1」「カフェ2」と呼ぶ
        c1, c2 = "カフェ1", "カフェ2"
        if screen in SURVEY:
            return self.svc.texts.survey(SURVEY[screen], c1, c2)
        if screen in self.funnel:
            return [self.svc.texts.survey("じょうご", c1, c2)[self.funnel[screen]]]
        if screen in CONF:
            n = CONF[screen]
            return [{**q, "id": f"{q['id']}_task{n}"} for q in self.svc.texts.survey("自信", c1, c2)]
        return []

    def _survey_number(self, screen: str) -> tuple[int, int]:
        """続けて並ぶ質問の画面のうち、何問目か（Figma の「質問 1 / 4」）。"""
        qs = set(SURVEY) | set(self.funnel) | set(CONF)
        if screen not in self.order:
            return 1, 1
        i = self.order.index(screen)
        a = i
        while a > 0 and self.order[a - 1] in qs:
            a -= 1
        b = i
        while b + 1 < len(self.order) and self.order[b + 1] in qs:
            b += 1
        return i - a + 1, b - a + 1

    @staticmethod
    def _valid(q: dict[str, Any], answers: dict[str, Any]) -> str | None:
        """答えを確かめる。おかしければ、参加者に見せる短い文を返す。"""
        v = answers.get(q["id"])
        kind = q["形"]
        if kind == "数":
            try:
                n = int(v)
            except (TypeError, ValueError):
                return "選んでください"
            if not (q.get("最小", 0) <= n <= q.get("最大", 999)):
                return "範囲の中から選んでください"
        elif kind == "選ぶ" and v not in q["選択肢"]:
            return "選んでください"
        elif kind == "7段階" and v not in [1, 2, 3, 4, 5, 6, 7, "1", "2", "3", "4", "5", "6", "7"]:
            return "選んでください"
        elif kind == "文" and not str(v or "").strip():
            return "書いてください"
        if q.get("自信") and answers.get(q["id"] + "_confidence") not in [1, 2, 3, 4, 5, 6, 7, "1", "2", "3", "4", "5", "6", "7"]:
            return "自信の程度を選んでください"
        return None

    def need(self, screen: str) -> int:
        return self.cfg.practice_songs_to_pick if screen == "practice" else self.cfg.songs_to_pick

    def advance(self, st: dict[str, Any], from_screen: str, payload: dict[str, Any]) -> dict[str, Any]:
        """参加者が「次へ」を押したとき。戻ることはできない（画面が今の画面と違えば受け付けない）。"""
        if st["screen"] != from_screen:
            return {"ok": True}  # 二重押しや古い画面からの送信は無視する
        screen = st["screen"]
        if screen == "ready" and st.get("resume_screen"):  # 休憩のあと順番待ちをして、順番が来た（2026-11-20）
            target = st.pop("resume_screen")
            st.pop("resume_waited", None)
            st.pop("break_since", None)
            self.enter(st, target, reason="resumed")
            return {"ok": True}
        if screen == "ready":  # 待ったあと、順番が来て「始める」を押した
            self.enter(st, self.next_screen("consent") if st.get("consented") else "consent", reason="ready")
            return {"ok": True}
        if screen == "consent":
            agree = bool(payload.get("agree"))
            self.log(st, "consent", agree=agree)
            self.enter(st, self.next_screen("consent") if agree else "declined",
                       reason="consent" if agree else "declined")
            return {"ok": True}
        if screen in SURVEY or screen in self.funnel or screen in CONF:
            answers = payload.get("answers") or {}
            qs = self.questions(st, screen)
            errors = {q["id"]: e for q in qs if (e := self._valid(q, answers))}
            if errors:
                return {"ok": False, "errors": errors}
            clean = {k: v for k, v in answers.items() if any(k.startswith(q["id"]) for q in qs)}
            st.setdefault("answers", {})[screen] = clean
            self.log(st, "answers", part=screen, answers=clean)
            self.enter(st, self.next_screen(screen), reason="answered")
            return {"ok": True}
        if screen in INTROS:  # 「始める」を押した（ここから時計が動く）
            self.enter(st, INTROS[screen], reason="started")
            return {"ok": True}
        if screen == "practice":
            if len(st["tasks"]["practice"]["picks"]) < self.cfg.practice_songs_to_pick:
                return {"ok": False, "errors": {"_": "曲を選んでから進んでください"}}
            self.enter(st, self.next_screen(screen), reason="practice_done")
            return {"ok": True}
        if screen in ("task1", "task2"):
            # 時間切れのあとだけ「終了」で進める。早く終えることはできない（全員10分）
            t = st["tasks"][screen]
            if t.get("phase") != "closing":
                return {"ok": False, "errors": {"_": "時間になるまでは進めません"}}
            if self.ui["finish_needs_all"] and len(t["picks"]) < self.need(screen):
                return {"ok": False, "errors": {"_": f"{self.need(screen)}曲そろうと押せます"}}
            self.log(st, "decided", n_picks=len(t["picks"]))
            self.enter(st, self.next_screen(screen), reason="decided")
            return {"ok": True}
        if screen == "break":  # 前の形の人だけ
            self.enter(st, self.next_screen(screen), reason="break_done")
            return {"ok": True}
        if screen == "debrief":
            self.enter(st, "end", reason="debrief_done")
            return {"ok": True}
        return {"ok": False, "errors": {"_": "進めません"}}

    # ---- 入口の待ち時間の見込み（待機画面の設計.md の2節） ----

    def _remaining_s(self, st: dict[str, Any], now: float) -> float:
        """受けている人が終わるまでの残りの見込み（秒）。少し長めに見る。"""
        full_task = self.cfg.task_seconds + self.cfg.grace_seconds
        screen = st.get("screen") or "consent"
        if screen in ("task1", "task2") and st.get("deadline"):
            t = st["tasks"].get(screen, {})
            r = max(0.0, st["deadline"] - now) + (self.cfg.grace_seconds if t.get("phase", "open") == "open" else 0)
        elif screen in ("task1", "task2"):
            r = full_task
        else:
            r = max(30.0, GUESS_S.get(screen, 60) - (now - float(st.get("screen_entered_at") or now)))
        rest = self.order[self.order.index(screen) + 1:] if screen in self.order else self.order  # ready は同意の前
        for s in rest:
            r += full_task if s in ("task1", "task2") else GUESS_S.get(s, 60)
        return r

    def wait_estimate(self, st: dict[str, Any], now: float) -> dict[str, Any]:
        """待っている人が始められるまでの見込み。空く枠の早い順に、前に待っている人を入れていく。"""
        store = self.svc.store
        active = [s for s in store._cache.values()
                  if s.get("admitted") and s.get("screen") not in ("end", "declined") and store._recent(s, now)]
        slots = [self._remaining_s(s, now) for s in active][: store.max_active]
        slots += [0.0] * max(0, store.max_active - len(slots))
        heapq.heapify(slots)
        full = sum(self.cfg.task_seconds + self.cfg.grace_seconds if s in ("task1", "task2") else GUESS_S.get(s, 60)
                   for s in self.order)
        ahead = store.waiting_position(st, now) - 1
        for _ in range(ahead):
            heapq.heappush(slots, heapq.heappop(slots) + full)
        wait = max(60.0, slots[0]) if slots else 60.0
        return {"wait_s": round(wait), "ahead": ahead}

    # ---- 画面に送る中身 ----

    def view(self, st: dict[str, Any]) -> dict[str, Any]:
        """画面に送る中身。メモリ・メモリのID・条件は入れない（規則3）。"""
        tx = self.svc.texts
        screen = st["screen"]
        out: dict[str, Any] = {"screen": screen, "step": self.order.index(screen) + 1 if screen in self.order else None,
                               "steps": len(self.order)}
        if st.get("deadline"):
            out["remaining_s"] = max(0, round(st["deadline"] - now_s(), 1))
        if screen == "consent":
            out["html"] = tx.page("説明と同意")
        elif screen in SURVEY or screen in self.funnel or screen in CONF:
            out["questions"] = self.questions(st, screen)
            out["q_no"], out["q_total"] = self._survey_number(screen)
            if screen == "pre":
                out["title"] = "最後に、あなたについて教えてください" if self.ui["survey_at_end"] else "はじめに、いくつか教えてください"
        elif screen == "break":
            out["html"] = tx.page("休憩")
        elif screen in INTROS:
            out.update(self.intro_view(st, INTROS[screen]))
        elif screen == "debrief":
            out["html"] = tx.debrief(st["condition"])
            out["withdrawn"] = bool(st.get("withdrawal_requested"))
        elif screen == "end":
            out["html"] = tx.page("終了")
        elif screen == "declined":
            out["html"] = tx.page("同意しない")
        elif screen in TASK_SCREENS:
            out.update(self.task_view(st, screen))
        return out

    def _values(self) -> dict[str, str]:
        return {"曲数": str(self.cfg.songs_to_pick), "分": str(self.cfg.task_seconds // 60),
                "延長の分": str(max(1, self.cfg.grace_seconds // 60))}

    def intro_view(self, st: dict[str, Any], task: str) -> dict[str, Any]:
        """「始める」を押す前の画面（Figma の P-1・P-2。時計はまだ動かない）。"""
        tx = self.svc.texts
        out = {"intro_html": tx.page("課題の説明", 何回目=task[-1], **self._values()), "task_no": task[-1]}
        if task == "task2":
            out["break_html"] = tx.page("休憩")
        return out

    def task_view(self, st: dict[str, Any], screen: str) -> dict[str, Any]:
        t = st["tasks"][screen]
        cafe = self.svc.texts.cafes[t["cafe"]]
        card = self.svc.card_for_client
        out = {"title": "練習" if screen == "practice" else f"課題 {screen[-1]}",
               "panel_html": self.svc.texts.page("課題の画面", **self._values()),
               "has_image": cafe.image is not None, "image_ver": cafe.image_id.split(":")[-1],
               "need": self.need(screen), "slots": self.cfg.songs_to_pick,
               "task_seconds": self.cfg.task_seconds,
               "chat": [{"role": m["role"], "text": m["text"], "cards": [card(s) for s in m.get("cards", [])]}
                        for m in t["chat"]],
               "picks": [card(s) for s in t["picks"]], "busy": bool(t.get("busy")),
               "practice": screen == "practice", "phase": t.get("phase", "open"),
               "finish_needs_all": self.ui["finish_needs_all"]}
        if screen == "practice" and self.tutorial_on:
            tut = self.svc.texts.tutorial
            out["tutorial"] = {k: tut[k] for k in ("message", "start", "end", "steps") if k in tut}
        return out
