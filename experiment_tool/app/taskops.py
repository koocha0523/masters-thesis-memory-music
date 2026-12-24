"""課題の画面での操作（AIに話しかける、選ぶ・外す、試聴する）と、データ取り消しの申し出。

参加者が自分で検索する窓は置かない。曲と出会うのはAIの提案だけ。

選んだ曲ごとに出どころ（AIの答えで見たか、自分の検索で見たか、先に見たのはどちらか）を記録する。
一覧にない曲は選べない：この課題でAIの提案として画面に出た曲だけを選べる。
"""

from __future__ import annotations

import logging
from typing import Any

from .flow import TASK_SCREENS, Flow
from .session import now_s

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 500
# 返事待ちの印がこの秒数より長く残っていたら、残ったものとみなして外す（AIの1回の上限 180秒×作り直しより長くとる）
BUSY_STALE_S = 600


class TaskOps:
    """課題の画面での操作。"""

    def __init__(self, flow: Flow) -> None:
        self.flow = flow
        self.svc = flow.svc
        self.cfg = flow.cfg

    def _task(self, st: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        screen = st.get("screen")
        if screen not in TASK_SCREENS:
            return None
        return screen, st["tasks"][screen]

    @staticmethod
    def _mark_seen(t: dict[str, Any], song_ids: list[str], source: str) -> None:
        now = now_s()
        for sid in song_ids:
            p = t["provenance"].setdefault(sid, {"first": source, "ai_at": None, "search_at": None})
            if p.get(f"{source}_at") is None:
                p[f"{source}_at"] = now

    # ---- AIに話しかける ----

    def begin_chat(self, st: dict[str, Any], text: str) -> dict[str, Any] | None:
        """AIに渡す前の準備（参加者の状態の鍵をかけた中で呼ぶ）。だめなら None。"""
        found = self._task(st)
        text = (text or "").strip()[:MAX_MESSAGE_CHARS]
        if found and found[1].get("busy") and now_s() - float(found[1].get("busy_since") or 0) > BUSY_STALE_S:
            # 2026-12-01（実験1で見つかった不具合）：返事待ちの印が残ったままなら外す。ふつうは main.py の直しで残らないが、念のため
            found[1]["busy"] = False
            self.svc.log.write(st["participant_id"], self.flow.context(st), "busy_stale_cleared")
        if not found or not text or found[1].get("busy") or found[1].get("phase", "open") != "open":
            return None  # 時間切れのあと（closing）は新しい相談を受けない
        screen, t = found
        t["busy"] = True
        t["busy_since"] = now_s()
        ctx = self.flow.context(st)
        self.svc.log.write(st["participant_id"], ctx, "chat_user", text=text,
                           queue_length=self.svc.client.queue_length)
        memory = self.svc.memory_text(st) if t["memory"] else ""
        prompts, assistant = self.svc.ai_for(st)
        return {
            "screen": screen, "ctx": ctx, "text": text, "t_start": now_s(),
            "assistant": assistant, "ai_version": st.get("ai_version") or "本番",
            "kwargs": {
                "system": prompts.build(memory),
                "template_text": prompts.build(None),
                "history": [self._history_item(m) for m in t["chat"]],
                "user_text": text,
                "memory": memory,
                "allowed_texts": [text] + [m["text"] for m in t["chat"] if m["role"] == "user"],  # 参加者の発言だけ（2-6）
                "exclude": self._exclude(t),
                "picks_note": self._picks_note(t),
            },
        }

    def _history_item(self, m: dict[str, Any]) -> dict[str, str]:
        """これまでの会話をAIに渡す形にする。AIの回には、そのとき提案した曲も添える（AIだけが読む）。"""
        if m["role"] == "user":
            return {"role": "user", "content": m["text"]}
        songs = [s for sid in m.get("cards", []) if (s := self.svc.catalog.get(sid))]
        listed = "、".join(f"{s.song} / {s.artist}" for s in songs)
        return {"role": "assistant", "content": m["text"] + (f"\n（このとき提案した曲：{listed}）" if listed else "")}

    def _exclude(self, t: dict[str, Any]) -> set[str]:
        """検索の結果から除く曲：すでに選んだ曲と、この課題でAIが一度出した曲（設定 exclude_shown）。"""
        if not self.cfg.exclude_shown:
            return set()
        shown = {sid for sid, p in t["provenance"].items() if p.get("ai_at") is not None}
        return shown | set(t["picks"])

    def _picks_note(self, t: dict[str, Any]) -> str:
        """いま選んでいる曲をAIに知らせる文（設定 tell_ai_picks）。選んでいなければ空。"""
        if not self.cfg.tell_ai_picks or not t["picks"]:
            return ""
        songs = [s for sid in t["picks"] if (s := self.svc.catalog.get(sid))]
        lines = "\n".join(f"- {s.song} / {s.artist}" for s in songs)
        return self.svc.prompts.fixed.picks_notice.replace("{{曲}}", lines)

    def system_for(self, st: dict[str, Any]) -> str | None:
        """いまの課題のAIへの指示（メモリを含む）。先読みに使う。課題の画面でなければ None。"""
        found = self._task(st)
        if not found:
            return None
        t = found[1]
        memory = self.svc.memory_text(st) if t["memory"] else ""
        return self.svc.ai_for(st)[0].build(memory)

    def all_systems(self) -> list[str]:
        """ありうるAIへの指示の全部（メモリ全部と「なし」。本番はメモリ8つ＋なし＝9通り）。サーバーを起動したときに
        先に読ませておく。llama-server は読んだ結果を保存しておき、同じ指示が来たら読み直さずに使う（最初の1回と、
        違うメモリの人が交互に頼んだときの読み直しがなくなる）。2026-11-17：カフェの情報を指示から外したので、カフェごとには作らない（2-8）。"""
        out: list[str] = []
        ids = self.svc.memories.ids()
        fixed = self.cfg.raw["experiment"].get("prewarm_blind")  # 実験2：使うメモリ（伏せた番号）だけを先に読ませる（2026-12-01）
        if fixed:
            ids = [self.svc.memory_id_for({"memory_blind": b}) for b in fixed]
        for mid in ["", *ids]:
            s = self.svc.prompts.build(self.svc.memories.get(mid) if mid else "")
            if s not in out:
                out.append(s)
        return out

    async def run_chat(self, job: dict[str, Any], on_stage=None, on_text=None):
        """AIに答えを作らせる（鍵をかけずに呼ぶ。時間がかかるため）。on_stage で進み具合を、on_text で点検ずみの途中の文を知らせる。"""
        return await job["assistant"].turn(**job["kwargs"], on_stage=on_stage, on_text=on_text)

    def finish_chat(self, st: dict[str, Any], job: dict[str, Any], res) -> dict[str, Any]:
        """答えを状態と記録に入れる（鍵をかけた中で呼ぶ）。画面に送るのは答えの文とカードだけ。"""
        t = st["tasks"][job["screen"]]
        t["seen_ids"] = list(dict.fromkeys(t["seen_ids"] + res.candidates))
        t["chat"].append({"role": "user", "text": job["text"], "at": job["t_start"]})
        t["chat"].append({"role": "ai", "text": res.shown_text, "cards": res.cards, "at": now_s(),
                          "set_no": sum(1 for m in t["chat"] if m.get("cards")) + (1 if res.cards else 0)})
        self._mark_seen(t, res.cards, "ai")
        t["busy"] = False
        pid, ctx = st["participant_id"], job["ctx"]
        # cards は画面に並べた順（無作為）。display_position は各曲の左からの位置（1〜5）
        self.svc.log.write(pid, ctx, "ai_reply", shown_text=res.shown_text, cards=res.cards,
                           display_position={sid: i + 1 for i, sid in enumerate(res.cards)},
                           ai_order=res.ai_order, filled_by_program=res.filled_by_program,
                           candidates=res.candidates,
                           search_plan=res.search_plan, plan_raw=res.plan_raw, search_rule=res.search_rule, tool_calls=res.tool_calls, attempts=res.attempts,
                           blocked_count=res.blocked_count, fallback_used=res.fallback_used, error=res.error,
                           had_thinking=res.had_thinking,
                           first_text_s=res.first_text_s, partial_attempts=res.partial_attempts,
                           pick_raw=res.pick_raw, explained_in_card_order=res.explained_in_card_order,
                           ai_version=job["ai_version"],
                           wait_s=res.wait_s, gen_s=res.gen_s, calls=res.calls,
                           total_s=round(now_s() - job["t_start"], 3),
                           arrived_after_screen_change=(st["screen"] != job["screen"]))
        if res.blocked_count:
            self.svc.log.write(pid, ctx, "leak_blocked", blocked_count=res.blocked_count,
                               fallback_used=res.fallback_used)
        card = self.svc.card_for_client
        return {"ok": True, "text": res.shown_text, "cards": [card(s) for s in res.cards]}

    # ---- 使い方の練習（台本どおり。本物のAIは呼ばない。2026-11-17 Figma の TU-2〜TU-3） ----

    def begin_scripted(self, st: dict[str, Any], text: str) -> dict[str, Any] | None:
        """練習で送ったとき。決まった返事を出す準備をする（鍵をかけた中で呼ぶ）。だめなら None。"""
        found = self._task(st)
        text = (text or "").strip()[:MAX_MESSAGE_CHARS]
        if not found or found[0] != "practice" or not text or found[1].get("busy"):
            return None
        found[1]["busy"] = True
        ctx = self.flow.context(st)
        self.svc.log.write(st["participant_id"], ctx, "chat_user", text=text, scripted=True)
        return {"screen": "practice", "ctx": ctx, "text": text, "t_start": now_s()}

    def scripted_songs(self) -> list[str]:
        """練習の台本の5曲（一覧にない曲は、人気の順の曲で補う）。"""
        n = self.cfg.songs_per_reply
        ids = [s for s in self.svc.texts.tutorial.get("songs", []) if self.svc.catalog.get(s)][:n]
        if len(ids) < n:
            ids += [s.id for s in self.svc.catalog.popular(n - len(ids), set(ids))]
        return ids

    def finish_scripted(self, st: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
        """練習の決まった返事を、状態と記録に入れる（鍵をかけた中で呼ぶ）。"""
        t = st["tasks"]["practice"]
        cards = self.scripted_songs()
        reply = str(self.svc.texts.tutorial.get("reply", ""))
        t["chat"].append({"role": "user", "text": job["text"], "at": job["t_start"]})
        t["chat"].append({"role": "ai", "text": reply, "cards": cards, "at": now_s(), "set_no": 1, "scripted": True})
        self._mark_seen(t, cards, "ai")
        t["busy"] = False
        self.svc.log.write(st["participant_id"], job["ctx"], "scripted_reply", shown_text=reply, cards=cards,
                           display_position={sid: i + 1 for i, sid in enumerate(cards)},
                           total_s=round(now_s() - job["t_start"], 3))
        card = self.svc.card_for_client
        return {"ok": True, "text": reply, "cards": [card(s) for s in cards]}

    def abort_chat(self, st: dict[str, Any], job: dict[str, Any], err: str) -> None:
        st["tasks"][job["screen"]]["busy"] = False
        self.svc.log.write(st["participant_id"], job["ctx"], "ai_error", error=err)

    # ---- 選ぶ・試聴 ----

    def pick(self, st: dict[str, Any], song_id: str, action: str, how: str = "") -> dict[str, Any]:
        """選ぶ・外す。how は画面での操作（"button"＝追加する・削除する、"drag"＝ドラッグ）。記録だけに使う。"""
        found = self._task(st)
        if not found or self.svc.catalog.get(song_id) is None:
            return {"ok": False, "error": "選べない曲です"}
        screen, t = found
        if song_id not in t["provenance"]:
            return {"ok": False, "error": "選べない曲です"}
        # 選べる上限は練習でも8曲（2026-11-17 Figma の練習は8つの枠で、追加とドラッグで2曲入れる）。
        # 練習を終えるのに要る数（practice_songs_to_pick）は flow.advance で確かめる
        need = self.cfg.songs_to_pick
        if action == "add":
            if song_id in t["picks"]:
                return {"ok": True}
            if len(t["picks"]) >= need:
                return {"ok": False, "error": f"選べるのは{need}曲までです。入れ替えるときは、先に1曲外してください"}
            t["picks"].append(song_id)
        elif action == "remove" and song_id in t["picks"]:
            t["picks"].remove(song_id)
        else:
            return {"ok": True}
        t["last_pick_change_at"] = now_s()
        p = t["provenance"][song_id]
        pos = next((m["cards"].index(song_id) + 1 for m in reversed(t["chat"]) if song_id in m.get("cards", [])), None)
        self.flow.log(st, "pick", action=action, how=how if how in ("button", "drag") else "", song_id=song_id, first_seen=p["first"],
                      seen_in_ai=p["ai_at"] is not None, display_position=pos,
                      ai_at=p["ai_at"], search_at=p["search_at"], picks_after=list(t["picks"]))
        return {"ok": True, "picks": [self.svc.card_for_client(s) for s in t["picks"]]}

    def can_play(self, st: dict[str, Any], song_id: str) -> bool:
        """いまの課題で画面に出た曲だけ流す。"""
        found = self._task(st)
        return bool(found) and self.svc.catalog.get(song_id) is not None and song_id in found[1]["provenance"]

    def audio_url(self, st: dict[str, Any], song_id: str) -> dict[str, Any]:
        if not self.can_play(st, song_id):
            return {"ok": False}
        return {"ok": True, "url": self.svc.signer.url(song_id, st["participant_id"])}

    def copy(self, st: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        """曲名と歌手名をコピーした（どの曲を、どの欄から。コピーできたか）。いまの課題に出た曲だけ記録する。"""
        sid = str(payload.get("song_id", ""))
        if not self.can_play(st, sid):
            return {"ok": False}
        where = str(payload.get("where", ""))[:10]
        self.svc.log.write(st["participant_id"], self.flow.context(st), "copy", song_id=sid,
                           where=where if where in ("proposal", "tray") else "", copied=bool(payload.get("ok")))
        return {"ok": True}

    def listen(self, st: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        if not self._task(st):
            return {"ok": False}
        event = str(payload.get("event", ""))[:20]
        if event not in {"play", "pause", "ended", "stop", "error"}:
            return {"ok": False}

        def num(key: str) -> float | None:
            try:
                return round(float(payload.get(key)), 2)
            except (TypeError, ValueError):
                return None

        self.flow.log(st, "listen", action=event, song_id=str(payload.get("song_id", ""))[:40],
                      position_s=num("position_s"), listened_s=num("listened_s"))
        return {"ok": True}

    def withdraw(self, st: dict[str, Any]) -> dict[str, Any]:
        if st.get("screen") != "debrief":
            return {"ok": False}
        if not st.get("withdrawal_requested"):
            st["withdrawal_requested"] = True
            self.flow.log(st, "withdrawal_request")
        return {"ok": True}
