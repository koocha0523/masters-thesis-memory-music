"""AIとの1回のやり取り（参加者の発言 → 検索の言葉を決める → 検索 → 5曲を選ぶ → 点検 → 返す）。

流れ（1回の提案はちょうど5曲。AIが候補の中から番号で選ぶ）：
  1段階目：AIが検索の言葉を決める（AIへの指示とメモリを見たうえで決めるので、メモリの効果はここに出る）
  検索　　：サーバーが曲の一覧を検索し、番号つきの候補（すでに選んだ曲・前に出した曲を除く）を作る
  2段階目：AIが候補からちょうど5曲を番号で選び、参加者への短い一文を書く（メモリの効果は選び方にも出る）
  仕上げ　：番号が足りなければ候補の上位で補い、多ければ切る。5曲は毎回無作為に並べ、並べた順を記録する
2段階目は1段階目の「続き」として並べ、Ollama が一度読んだ指示を読み直さずに済むようにする（速さのため）。

規則3：メモリはこのファイルの中でAIへの指示と点検に使うだけ。画面に送るのは shown_text と cards だけ。
規則4：一文は返す前に点検し、だめなら作り直させ（max_retries 回まで）、それでもだめなら決まった文に差し替える。

書いた所から順に出す：2段階目の答えは、AIが1行書き終えるたびに、
「それまでの行の全部」を点検し、通ったときだけ画面に送る（点検していない文は1文字も出さない。規則4はそのまま）。
最後の1行と5曲のカードは、全体の点検が終わってから送る。途中の行で点検に引っかかったら、その回はそこで出すのをやめ、
作り直させるときは画面の途中の文を消してから、作り直した答えを同じように出す。
"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from . import leakcheck
from .catalog import Catalog, Song
from .config import Config
from .llm import LlmClient
from .prompts import PromptBuilder

logger = logging.getLogger(__name__)

_NUMBERS_LINE = re.compile(r"番号\s*[:：]\s*(.+)")
_MESSAGE_LINE = re.compile(r"ひとこと\s*[:：]\s*(.+)", re.DOTALL)
_SHUFFLE = random.SystemRandom()


@dataclass
class TurnResult:
    """1回のやり取りの結果。shown_text（一文）と cards（並べた順の5曲）だけが参加者の画面に送られる。"""

    shown_text: str
    cards: list[str]
    ai_order: list[str] = field(default_factory=list)       # AIが選んだ順（補った曲は後ろ）
    filled_by_program: int = 0                                # 番号が足りず、候補の上位で補った数
    candidates: list[str] = field(default_factory=list)      # AIに見せた候補（番号の順）
    search_plan: list[str] = field(default_factory=list)
    plan_raw: str = ""                                        # 1段階目のAIの答えそのまま（検索の言葉。画面には出さない）
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    calls: list[dict[str, float]] = field(default_factory=list)
    blocked_count: int = 0
    fallback_used: bool = False
    error: str | None = None
    had_thinking: bool = False
    pick_raw: str = ""                                        # 番号だけを選ばせたときのAIの答え（2026-11-18〜）
    explained_in_card_order: bool = False                     # 説明を、画面のカードの順に書かせたか
    first_text_s: float | None = None                         # 送ってから、答えの文の最初の行を画面に送るまでの秒数
    partial_attempts: list[int] = field(default_factory=list) # 途中の文を画面に出した回（attempt の番号）
    # 検索をどう決めたか（2026-11-17）："ai"＝AIの検索の言葉で見つかった／"chitchat"＝お礼・あいさつだけなので検索しない／
    # "meta"＝AIが設定の質問への決まった返事を選んだ／"forced"＝AIが「なし」か0曲だったので、もう一度書かせて見つかった／
    # "popular"＝それでも0曲だったので、人気の順で補った
    search_rule: str = "ai"

    @property
    def wait_s(self) -> float:
        return round(sum(c["wait_s"] for c in self.calls), 3)

    @property
    def gen_s(self) -> float:
        return round(sum(c["gen_s"] for c in self.calls), 3)


_PREFIX = re.compile(r"^\s*ひとこと\s*[:：]\s*")


def clean_message(text: str) -> str:
    """番号を選んだあとの答え（説明だけの答え）を、画面に出す文にする：頭の「ひとこと:」と、番号の行を除く。"""
    return "\n".join(ln for ln in _PREFIX.sub("", text).splitlines() if not _NUMBERS_LINE.search(ln)).strip()


class _LineStreamer:
    """書いている途中の答えから、書き終えた行だけを取り出し、点検を通ったものを画面に送る。
    whole=False：「ひとこと:」より後だけ（番号と説明を1回で書かせる前の形）。whole=True：答え全体（番号を先に選ばせたあとの説明）。"""

    def __init__(self, check, emit, res: TurnResult, t0: float, attempt: int, whole: bool = False) -> None:
        self.check, self.emit, self.res, self.t0, self.attempt = check, emit, res, t0, attempt
        self.whole = whole
        self.shown = ""        # いま画面に出している文
        self.stopped = False   # 点検に引っかかったので、この回はもう出さない

    async def feed(self, text: str | None) -> None:
        if self.emit is None:
            return
        if text is None:  # llama-server が途中で失敗し、Ollama で作り直す
            if self.shown:
                self.shown = ""
                await self.emit("")
            return
        if self.stopped:
            return
        if self.whole:
            body = _PREFIX.sub("", text)
        else:
            m = _MESSAGE_LINE.search(text)
            if not m:
                return
            body = m.group(1)
        if "\n" not in body:
            return
        done_lines = body.split("\n")[:-1]  # 最後の行はまだ書いている途中かもしれないので出さない
        visible = "\n".join(ln for ln in done_lines if not _NUMBERS_LINE.search(ln)).strip()
        if not visible or visible == self.shown:
            return
        if not self.check(visible):
            self.stopped = True
            return
        self.shown = visible
        if self.res.first_text_s is None:
            self.res.first_text_s = round(time.monotonic() - self.t0, 3)
        if self.attempt not in self.res.partial_attempts:
            self.res.partial_attempts.append(self.attempt)
        await self.emit(visible)


class Assistant:
    """AIとのやり取りをまとめる。"""

    def __init__(self, cfg: Config, catalog: Catalog, client: LlmClient, prompts: PromptBuilder) -> None:
        self.cfg = cfg
        self.catalog = catalog
        self.client = client
        self.prompts = prompts

    async def _ask(self, messages: list[dict[str, Any]], res: TurnResult, on_delta=None,
                   options: dict[str, Any] | None = None) -> str:
        reply = await self.client.chat(messages, use_tools=False, on_delta=on_delta, options=options)
        res.calls.append(reply.timing.__dict__)
        res.had_thinking |= reply.raw_had_thinking
        return reply.content

    # ---- 1段階目と検索 ----

    def _parse_plan(self, text: str) -> list[str]:
        """1段階目の答えから、検索の言葉を取り出す（多くて max_tool_rounds 個）。

        長い行は捨てずに、カンマで区切った最初の8語までにする（2026-11-15。前は80字を超える行を捨てていて、
        事前の試しの312回のうち8回で検索の言葉が空になり、曲が1つも出なかった）。
        """
        out: list[str] = []
        for line in text.splitlines():
            q = line.strip().strip(" -*・\"'「」`")
            if not q or q == "なし" or q == self.prompts.fixed.fixed_reply:
                continue
            if len(q) > 80:
                q = ", ".join([w.strip() for w in re.split(r"[,、]", q) if w.strip()][:8])[:160]
            out.append(q)
        return out[: self.cfg.max_tool_rounds]

    def _search(self, queries: list[str], exclude: set[str], res: TurnResult) -> list[Song]:
        """検索の言葉ごとに曲の一覧を探し、重ならない候補の列を作る（除く曲は入れない）。"""
        candidates: list[Song] = []
        taken: set[str] = set()
        for q in queries:
            pool = self.catalog.search(q, self.cfg.tool_limit + len(exclude) + len(taken))
            found = [s for s in pool if s.id not in exclude and s.id not in taken][: self.cfg.tool_limit]
            res.tool_calls.append({"name": "search_songs", "query": q, "returned_ids": [s.id for s in found],
                                   "excluded": sum(1 for s in pool if s.id in exclude)})
            for s in found:
                taken.add(s.id)
                candidates.append(s)
        return candidates

    def is_chitchat(self, user_text: str) -> bool:
        """お礼・あいさつ・あいづちだけでできた発言か（それ以外は必ず検索する）。"""
        phrases = {re.sub(r"\s+", "", p.lower()) for p in self.prompts.fixed.chitchat_phrases}
        parts = [re.sub(r"\s+", "", p.lower()) for p in re.split(r"[。、，,.!！?？…〜~♪ｗ笑\n]+", user_text)]
        parts = [p for p in parts if p]
        return bool(parts) and bool(phrases) and all(p in phrases for p in parts)

    async def _generate(self, messages: list[dict[str, Any]], exclude: set[str], res: TurnResult,
                        user_text: str = "") -> tuple[list[dict[str, Any]], list[Song]]:
        """1段階目と検索を行い、2段階目に渡すメッセージと、番号つきの候補を返す。

        いつも5曲を返す：どんな発言でも検索する。AIが検索の言葉を書かないか、
        検索で0曲なら、もう一度だけ検索の言葉を書かせ、それでも0曲なら人気の順で補う。どの道を通ったかは search_rule に残す。
        """
        no_search = lambda out: (out + [{"role": "system", "content": self.prompts.fixed.no_search_wrap}], [])
        # 2026-11-19 いつも5曲を返す。お礼・あいさつの発言や、AIが設定の質問への
        # 決まった返事を選んだときに検索しない分かれ道は外した（余分な設計は可能な限り外す）
        plan_msgs = messages + [{"role": "system", "content": self.prompts.fixed.plan_instruction}]
        plan_text = await self._ask(plan_msgs, res)
        queries = self._parse_plan(plan_text)
        res.search_plan = queries
        res.plan_raw = plan_text[:500]
        out = plan_msgs + [{"role": "assistant", "content": plan_text}]
        candidates = self._search(queries, exclude, res) if queries else []
        if not candidates and self.prompts.fixed.force_search_instruction:
            out = out + [{"role": "system", "content": self.prompts.fixed.force_search_instruction}]
            again = await self._ask(out, res)
            more = [q for q in self._parse_plan(again) if q not in queries]
            res.search_plan = queries + more
            res.plan_raw = (plan_text + "\n---\n" + again)[:800]
            out = out + [{"role": "assistant", "content": again}]
            candidates = self._search(more, exclude, res) if more else []
            res.search_rule = "forced"
            if not candidates:
                candidates = self.catalog.popular(self.cfg.tool_limit, exclude)
                res.search_rule = "popular"
        # 候補が5曲に満たないときも、足りない分を人気の順で補い、いつも5曲にする
        # （本物のメモリの事前の試し720回のうち1回で、検索で見つかったのが1曲だけで、1曲しか出なかった）。
        # 補った曲もAIに候補として見せる。search_rule の後ろに "+popular" をつけて記録する
        n = self.cfg.songs_per_reply
        if 0 < len(candidates) < n:
            have = exclude | {s.id for s in candidates}
            candidates = candidates + self.catalog.popular(n - len(candidates), have)
            res.search_rule += "+popular"
        res.candidates = [s.id for s in candidates]
        if not candidates:
            return no_search(out)
        lines = [f"{i}. {s.song} / {s.artist}（{', '.join(s.tags[: self.cfg.tool_tags_shown])}）"
                 for i, s in enumerate(candidates, 1)]
        wrap = (self.prompts.fixed.results_wrap.replace("{{結果}}", "\n".join(lines))
                .replace("{{曲数}}", str(self.cfg.songs_per_reply)))
        return out + [{"role": "system", "content": wrap}], candidates

    async def prewarm(self, system: str) -> dict[str, float]:
        """AIへの指示（メモリを含む）を先に読ませておく。課題の「始める」を押したときに呼ぶ（両方の条件で同じ）。"""
        reply = await self.client.chat([{"role": "system", "content": system}], use_tools=False,
                                       options={"num_predict": 1})
        return reply.timing.__dict__

    # ---- 2段階目の読み取り ----

    @staticmethod
    def _parse_answer(text: str, n_candidates: int) -> tuple[list[int], str]:
        """「番号: 3, 1, 7」と「ひとこと: ……」を読み取る。番号は候補の範囲で、重なりを除く。"""
        numbers: list[int] = []
        m = _NUMBERS_LINE.search(text)
        if m:
            for tok in re.findall(r"\d+", m.group(1)):
                k = int(tok)
                if 1 <= k <= n_candidates and k not in numbers:
                    numbers.append(k)
        mm = _MESSAGE_LINE.search(text)
        if mm:  # 番号の行が「ひとこと」のあとに来ても、文には入れない
            message = "\n".join(ln for ln in mm.group(1).splitlines() if not _NUMBERS_LINE.search(ln)).strip()
        else:  # 形が崩れたときは、番号の行を除いた残りを一文として使う
            message = "\n".join(ln for ln in text.splitlines() if not _NUMBERS_LINE.search(ln)).strip()
        return numbers, message

    def _choose(self, numbers: list[int], candidates: list[Song], res: TurnResult) -> list[str]:
        """ちょうど songs_per_reply 曲にする：AIの番号を使い、足りなければ候補の上位で補い、多ければ切る。"""
        n = self.cfg.songs_per_reply
        chosen = [candidates[k - 1].id for k in numbers][:n]
        for s in candidates:
            if len(chosen) >= n:
                break
            if s.id not in chosen:
                chosen.append(s.id)
                res.filled_by_program += 1
        return chosen

    def _check(self, message: str, memory: str, template_text: str, allowed: list[str],
               names: list[str]) -> dict[str, Any]:
        mem = leakcheck.check(message, memory, allowed, names, self.cfg.leak_min_chars)
        tpl = leakcheck.check(message, template_text, allowed + [self.prompts.fixed.fixed_reply], names,
                              self.cfg.template_min_chars)
        return {"ok": mem.ok and tpl.ok, "memory_matches": list(mem.matches),
                "allowed_overlaps": list(mem.allowed_overlaps), "template_matches": list(tpl.matches)}

    # ---- 1回のやり取り ----

    async def turn(self, *, system: str, template_text: str, history: list[dict[str, str]], user_text: str,
                   memory: str, allowed_texts: list[str], exclude: set[str] | None = None,
                   picks_note: str = "", on_stage=None, on_text=None, songs_only: bool = False) -> TurnResult:
        """参加者の発言1つに対して、点検ずみの一文と、ちょうど5曲（無作為に並べた順）を作る。

        Args:
            system: AIへの指示（メモリ入り）。
            template_text: AIへの指示のうちメモリを「なし」にしたもの（指示そのものの漏れを点検するため）。
            history: これまでの会話（参加者の発言と、AIの一文と提案した曲）。
            user_text: 参加者の今回の発言。
            memory: メモリの文章（メモリなしなら空文字）。点検にだけ使う。
            allowed_texts: 重なっても止めない文（参加者の発言）。
            exclude: 候補から除く曲（すでに選んだ曲、この課題でAIが一度出した曲）。
            picks_note: いま選んでいる曲をAIに知らせる文（空なら知らせない）。
            on_stage: 進み具合（"searching" / "writing" / "rewriting"）を画面に知らせるための関数。
            on_text: 点検を通った途中の文を画面に送る関数（空文字なら「途中の文を消す」）。
            songs_only: 番号を選ばせて並べたところで止め、説明の文を書かせない（事前の試しを速くするためだけ。2026-11-19）。
                選ぶ曲と並びは、説明を書かせるときと同じ（説明は番号を選んだあとに書かせるため）。点検は行わない。
        """
        res = TurnResult(shown_text="", cards=[])
        t0 = time.monotonic()  # 送った時（first_text_s を測る起点）
        notice = [{"role": "system", "content": picks_note}] if picks_note else []
        base: list[dict[str, Any]] = [{"role": "system", "content": system}, *history, *notice,
                                      {"role": "user", "content": user_text}]
        exclude = exclude or set()

        async def stage(name: str) -> None:
            if on_stage:
                await on_stage(name)

        try:
            await stage("searching")
            messages, candidates = await self._generate(base, exclude, res, user_text)
            names = [s.song for s in candidates] + [s.artist for s in candidates]
            await stage("writing")
            check = lambda m: self._check(m, memory, template_text, allowed_texts, names)["ok"]
            explain = self.prompts.fixed.explain_instruction
            if candidates and explain:
                # AIの説明の順と、画面の5曲の並びが合っていなかった。
                # 先に番号だけを選ばせ、プログラムが無作為に並べ（2026-11-15 の決定のまま）、その並びのとおりに説明を書かせる。
                # AIの言葉を読んで並べ直すことはしない。
                pick = await self._ask(messages, res, options={"num_predict": 60})
                res.pick_raw = pick[:300]
                numbers, _ = self._parse_answer(pick, len(candidates))
                res.ai_order = self._choose(numbers, candidates, res)
                res.cards = res.ai_order[:]
                _SHUFFLE.shuffle(res.cards)  # 無作為に並べる（最初の曲に飛びつく偏りへの対策。並べた順は記録する）
                by_id = {s.id: s for s in candidates}
                order = "\n".join(f"{i}. {by_id[sid].song} / {by_id[sid].artist}" for i, sid in enumerate(res.cards, 1))
                line = _NUMBERS_LINE.search(pick)
                messages = messages + [{"role": "assistant", "content": line.group(0).strip() if line else pick.strip()[:100]},
                                       {"role": "system", "content": explain.replace("{{並び}}", order)}]
                res.explained_in_card_order = True
                if songs_only:
                    return res  # 説明の文を書かせない（shown_text は空、blocked_count・fallback_used は 0 のまま）
            whole = res.explained_in_card_order
            parse = (lambda a: (numbers, clean_message(a))) if whole else (lambda a: self._parse_answer(a, len(candidates)))
            streamer = _LineStreamer(check, on_text, res, t0, attempt=0, whole=whole)
            answer = await self._ask(messages, res, streamer.feed if on_text else None)
            numbers, message = parse(answer)
            for attempt in range(self.cfg.leak_max_retries + 1):
                verdict = self._check(message, memory, template_text, allowed_texts, names)
                res.attempts.append({"attempt": attempt, "text": answer, "numbers": numbers, **verdict})
                if verdict["ok"]:
                    break
                res.blocked_count += 1
                if attempt == self.cfg.leak_max_retries:
                    message = ""  # 点検で止めたままなら、決まった文に差し替える
                    break
                messages = messages + [{"role": "assistant", "content": answer},
                                       {"role": "system", "content": self.prompts.fixed.retry_instruction}]
                if streamer.shown:
                    await on_text("")  # 画面の途中の文を消す
                await stage("rewriting")
                streamer = _LineStreamer(check, on_text, res, t0, attempt=attempt + 1, whole=whole)
                answer = await self._ask(messages, res, streamer.feed if on_text else None)
                numbers, message = parse(answer)
        except (httpx.HTTPError, KeyError, ValueError) as e:
            logger.error("AIの返事を作れなかった: %s", e)
            res.error = f"{type(e).__name__}: {e}"
            res.shown_text = self.prompts.fixed.error
            return res
        if candidates and not res.explained_in_card_order:
            res.ai_order = self._choose(numbers, candidates, res)
            res.cards = res.ai_order[:]
            _SHUFFLE.shuffle(res.cards)  # 無作為に並べる（最初の曲に飛びつく偏りへの対策。並べた順は記録する）
        if not message.strip():
            res.fallback_used = res.blocked_count > 0
            if res.fallback_used:
                res.shown_text = self.prompts.fixed.fallback
            elif res.cards:
                res.shown_text = self.prompts.fixed.default_message
            else:
                res.shown_text = self.prompts.fixed.error
                res.error = "空の答え"
        else:
            res.shown_text = message
        if self.prompts.fixed.append_song_list and res.cards:
            # 2026-11-18 曲の一覧はAIに書かせず、プログラムが答えの最後に、カードと同じ順でつける
            songs = [self.catalog.get(sid) for sid in res.cards]
            res.shown_text = res.shown_text.rstrip() + "\n\n" + "\n".join(f"{s.song} / {s.artist}" for s in songs if s)
        return res
