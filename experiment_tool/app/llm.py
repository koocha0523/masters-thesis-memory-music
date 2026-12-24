"""AIとのやり取りと、順番待ちの列。

本番（2026-11-17〜）は llama-server（llama.cpp の改良版、研究室のPCのグラフィックス Vega 64）に頼み、
返事が来ない・失敗したときは、その1回を Ollama（同じモデル、CPU）で作り直す。切り替えたあとは
retry_after_s ごとに llama-server が戻ったかを小さく試し、戻っていれば llama-server に戻す。
どちらで作ったか（backend）は、1回ごとに記録に残す。
会話の形への整形は、llama-server ではモデルのファイルに入っている型（chat template）を使う。
Ollama の整形と1文字も違わないことを確かめた（研究室のPCでAIを速くする検討.md 第8節）。

規則1：問い合わせ先は、このPCの中だけ（config.py で 127.0.0.1 以外を拒否している）。
AIへの質問は列（キュー）に並べ、同時に処理する数を num_parallel までにする。
1回ごとに「待った時間」と「作るのにかかった時間」を測る。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .config import Config
from .prompts import SEARCH_TOOL

logger = logging.getLogger(__name__)

# 「考える途中の文」の印。think=false でも、念のため出力から除く
_THINK = re.compile(r"<think>.*?</think>|<\|?channel\|?>thought.*?<\|?channel\|?>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """考える途中の文を取り除く（規則4：画面に出さない）。"""
    text = _THINK.sub("", text)
    if "<think>" in text:  # 閉じていない場合は、そこから後ろを捨てる
        text = text.split("<think>")[0]
    return text.strip()


@dataclass
class CallTiming:
    """1回の問い合わせの時間（秒）。"""

    wait_s: float
    gen_s: float
    backend: str = "ollama"          # この1回を作ったもの（"llama-server" か "ollama"）
    fallback_reason: str = ""        # llama-server から Ollama に切り替えた理由（切り替えなければ空）


@dataclass
class ChatReply:
    """Ollama の1回の返事。"""

    content: str
    tool_calls: list[dict[str, Any]]
    timing: CallTiming
    eval_count: int | None = None
    raw_had_thinking: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def _to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ollama の形のメッセージを、llama-server（OpenAI の形）に直す。違うのは道具の呼び出しの書き方だけ。"""
    out: list[dict[str, Any]] = []
    ids: list[str] = []
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for j, c in enumerate(m["tool_calls"]):
                f = c.get("function", {})
                cid = c.get("id") or f"call_{i}_{j}"
                calls.append({"id": cid, "type": "function", "function": {
                    "name": f.get("name"), "arguments": json.dumps(f.get("arguments", {}), ensure_ascii=False)}})
            ids = [c["id"] for c in calls]
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif m.get("role") == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id") or (ids.pop(0) if ids else "call_0"),
                        "content": m.get("content", "")})
        else:
            out.append({"role": m["role"], "content": m.get("content", "")})
    return out


class LlmClient:
    """AIへの問い合わせ。同時に動かす数を制限する。llama-server が使えないときは Ollama で作る。"""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._sem = asyncio.Semaphore(cfg.num_parallel)
        self._waiting = 0
        self._client = httpx.AsyncClient(base_url=cfg.ollama_url, timeout=cfg.request_timeout_s)
        ls = cfg.llama
        self._llama = (httpx.AsyncClient(base_url=ls.url, timeout=ls.timeout_s) if ls else None)
        self._llama_down_until: float | None = None   # llama-server を休ませている間の終わり（None なら使う）
        self.switch_log: list[dict[str, Any]] = []      # 切り替えの記録（起動からの全部）

    @property
    def busy(self) -> bool:
        """いまAIが誰かの返事を作っているか。"""
        return self._sem.locked()

    @property
    def queue_length(self) -> int:
        """いま列で待っている数。"""
        return self._waiting

    @property
    def primary(self) -> str:
        """いま主に使っているもの。"""
        return "llama-server" if self._llama and self._llama_down_until is None else "ollama"

    async def _llama_ok(self) -> bool:
        """llama-server を使ってよいか。休ませている間は、時間が来たら小さな問い合わせで確かめる。"""
        if self._llama is None:
            return False
        if self._llama_down_until is None:
            return True
        if time.monotonic() < self._llama_down_until:
            return False
        try:
            r = await self._llama.post("/completion", json={"prompt": "a", "n_predict": 1, "cache_prompt": False},
                                       timeout=15)
            r.raise_for_status()
        except httpx.HTTPError as e:
            self._llama_down_until = time.monotonic() + self.cfg.llama.retry_after_s
            logger.warning("llama-server はまだ戻っていない: %s", e)
            return False
        self._llama_down_until = None
        self.switch_log.append({"t": time.time(), "to": "llama-server", "reason": "戻ったのを確かめた"})
        logger.warning("llama-server に戻した")
        return True

    async def _chat_llama(self, messages: list[dict[str, Any]], use_tools: bool,
                          options: dict[str, Any] | None, on_delta=None) -> dict[str, Any]:
        """llama-server に頼み、Ollama の返事と同じ形に直して返す。

        on_delta を渡すと、AIが書いている途中の文（それまでに書いた全部）を、届くたびに渡す（AIが書き終えた所から順に画面に出す）。画面に出してよいかの点検は、受け取る側（assistant.py）が1行ずつ行う。
        """
        o = self.cfg.generation | (options or {})
        ls = self.cfg.llama
        body: dict[str, Any] = {
            "messages": _to_openai(messages), "stream": False, "cache_prompt": True,
            "temperature": o["temperature"], "top_p": o["top_p"], "top_k": o["top_k"], "seed": o["seed"],
            "max_tokens": o["num_predict"], "min_p": ls.min_p, "repeat_penalty": ls.repeat_penalty,
            "chat_template_kwargs": {"enable_thinking": self.cfg.think},
        }
        if use_tools:
            body["tools"] = [SEARCH_TOOL]
        if on_delta is not None and not use_tools:
            return await self._stream_llama(body, on_delta)
        r = await self._llama.post("/v1/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        m = data["choices"][0]["message"]
        calls = [{"function": {"name": c["function"]["name"],
                               "arguments": json.loads(c["function"].get("arguments") or "{}")}}
                 for c in (m.get("tool_calls") or [])]
        tm = data.get("timings", {})
        return {"message": {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls,
                            "thinking": m.get("reasoning_content") or ""},
                "eval_count": data.get("usage", {}).get("completion_tokens"),
                "prompt_eval_count": tm.get("prompt_n"), "prompt_cached": tm.get("cache_n")}

    async def _stream_llama(self, body: dict[str, Any], on_delta) -> dict[str, Any]:
        """llama-server に、書いた所から順に返してもらう（server-sent events という、1行ずつ届く形）。"""
        body = body | {"stream": True}
        content, thinking, usage, timings = "", "", None, {}
        async with self._llama.stream("POST", "/v1/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                for ch in chunk.get("choices") or []:
                    d = ch.get("delta") or {}
                    thinking += d.get("reasoning_content") or ""
                    if d.get("content"):
                        content += d["content"]
                        await on_delta(content)
        return {"message": {"role": "assistant", "content": content, "tool_calls": [], "thinking": thinking},
                "eval_count": (usage or {}).get("completion_tokens"),
                "prompt_eval_count": timings.get("prompt_n"), "prompt_cached": timings.get("cache_n")}

    async def _chat_ollama(self, messages: list[dict[str, Any]], use_tools: bool,
                           options: dict[str, Any] | None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "think": self.cfg.think,
            "options": self.cfg.generation | (options or {}),
            "keep_alive": self.cfg.keep_alive,
        }
        if use_tools:
            body["tools"] = [SEARCH_TOOL]
        r = await self._client.post("/api/chat", json=body)
        r.raise_for_status()
        return r.json()

    async def chat(self, messages: list[dict[str, Any]], use_tools: bool = True,
                   options: dict[str, Any] | None = None, on_delta=None) -> ChatReply:
        """メッセージを渡して、返事を1回もらう。options で生成の設定の一部を上書きできる（先読み用）。

        on_delta：書いている途中の文を受け取る関数（llama-server のときだけ呼ぶ）。途中で失敗して Ollama で作り直すときは、
        on_delta(None) で「それまでの途中の文を消す」ことを知らせる（Ollama の分は、できあがってから1回で渡す）。
        """
        t0 = time.monotonic()
        self._waiting += 1
        try:
            await self._sem.acquire()
        finally:
            self._waiting -= 1
        t1 = time.monotonic()
        backend, reason = "ollama", ""
        try:
            data = None
            if await self._llama_ok():
                try:
                    data = await self._chat_llama(messages, use_tools, options, on_delta)
                    backend = "llama-server"
                except (httpx.HTTPError, KeyError, ValueError, IndexError) as e:
                    if on_delta is not None:
                        await on_delta(None)
                    reason = f"{type(e).__name__}: {e}"[:300]
                    self._llama_down_until = time.monotonic() + self.cfg.llama.retry_after_s
                    self.switch_log.append({"t": time.time(), "to": "ollama", "reason": reason})
                    logger.error("llama-server が失敗したので Ollama で作り直す: %s", reason)
            if data is None:
                data = await self._chat_ollama(messages, use_tools, options)
        finally:
            self._sem.release()
        t2 = time.monotonic()
        msg = data.get("message", {})
        content = msg.get("content", "") or ""
        had_thinking = bool(msg.get("thinking")) or "<think>" in content
        return ChatReply(
            content=strip_thinking(content),
            tool_calls=msg.get("tool_calls") or [],
            timing=CallTiming(wait_s=round(t1 - t0, 3), gen_s=round(t2 - t1, 3), backend=backend,
                              fallback_reason=reason),
            eval_count=data.get("eval_count"),
            raw_had_thinking=had_thinking,
        )

    async def version(self) -> str:
        """記録に残す版。llama-server を使うときは、その版も並べる。"""
        r = await self._client.get("/api/version")
        r.raise_for_status()
        v = f"ollama {r.json().get('version', '')}"
        if self._llama:
            try:
                p = (await self._llama.get("/props", timeout=10)).json()
                v = f"llama-server {p.get('build_info', '?')} / {v}"
            except (httpx.HTTPError, ValueError) as e:
                logger.warning("llama-server の版を読めない: %s", e)
                v = f"llama-server ? / {v}"
        return v

    async def model_digest(self) -> str:
        """使うモデルの識別子（digest）。モデルが入っていなければ空文字。
        llama-server を使うときは、llama-server が読んだファイルが Ollama の同じモデルの本体と同じことも確かめる。"""
        r = await self._client.get("/api/tags")
        r.raise_for_status()
        digest = ""
        for m in r.json().get("models", []):
            if m.get("name") == self.cfg.model or m.get("model") == self.cfg.model:
                digest = str(m.get("digest", ""))
        if digest and self._llama:
            try:
                p = (await self._llama.get("/props", timeout=10)).json()
            except (httpx.HTTPError, ValueError) as e:
                # llama-server が動いていなくても起動はする（その間は Ollama で作る。戻ったかは retry_after_s ごとに確かめる）
                logger.error("llama-server に届かないので、Ollama で始める: %s", e)
                self._llama_down_until = time.monotonic() + self.cfg.llama.retry_after_s
                self.switch_log.append({"t": time.time(), "to": "ollama", "reason": f"起動時に届かない: {e}"[:300]})
                return f"{digest} / llama-server:届かない"
            path = str(p.get("model_path", ""))
            if Path(path).name != self.cfg.llama.model_file.name:
                raise RuntimeError(f"llama-server が別のモデルを読んでいます: {path}")
            digest = f"{digest} / llama-server:{Path(path).name}"
        return digest

    async def close(self) -> None:
        await self._client.aclose()
        if self._llama:
            await self._llama.aclose()


OllamaClient = LlmClient  # 前の名前（試しを動かす.py などが使う）
