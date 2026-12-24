"""サーバーが使う部品を1か所にまとめる（設定、曲の一覧、文面、AI、記録、状態、メモリ、試聴）。

起動するたびに、実験の設定を記録の最初の行（session_start）に入れるための情報も集める。
"""

from __future__ import annotations

import logging
import subprocess
import unicodedata
from datetime import datetime
from typing import Any

from .assistant import Assistant
from .audio import AudioFiles, AudioSigner
from .catalog import Catalog
from .config import BASE_DIR, Config
from .eventlog import EventLog
from .llm import LlmClient
from .memories import MemoryBank
from .prompts import PromptBuilder
from .session import SessionStore
from .texts import Texts

logger = logging.getLogger(__name__)


def load_blind_map(path) -> dict[str, str]:
    """伏せた番号の対応表（列：memory_id, 伏せた番号）を読み、{伏せた番号: memory_id} を返す。中身はどこにも出さない。"""
    import csv
    import unicodedata
    if not path.exists():
        raise RuntimeError(f"伏せた番号の対応表がありません: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {unicodedata.normalize("NFC", r["伏せた番号"].strip()): r["memory_id"].strip() for r in rows if r.get("伏せた番号")}
    if len(set(out.values())) != len(out):
        raise RuntimeError("伏せた番号の対応表に、同じ memory_id が2回出てきます")
    return out


def _git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=BASE_DIR, capture_output=True,
                           text=True, timeout=5, check=False)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


class Services:
    """サーバーの部品一式。"""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.catalog = Catalog(cfg)
        self.texts = Texts(cfg.texts_dir, cfg.questions_file)
        self.prompts = PromptBuilder(cfg.texts_dir, cfg.songs_to_pick, cfg.songs_per_reply)
        self.client = LlmClient(cfg)
        self.assistant = Assistant(cfg, self.catalog, self.client, self.prompts)
        # AIへの指示の版（指示を最小限にした版を自分で触って確かめる）。人ごとに st["ai_version"] で選ぶ
        self.ai: dict[str, tuple[PromptBuilder, Assistant]] = {"本番": (self.prompts, self.assistant)}
        for name, folder in cfg.raw.get("ai_versions", {}).items():
            pb = PromptBuilder(BASE_DIR / folder, cfg.songs_to_pick, cfg.songs_per_reply)
            self.ai[name] = (pb, Assistant(cfg, self.catalog, self.client, pb))
        self.store = SessionStore(cfg.state_dir, cfg.max_active, cfg.heartbeat_timeout_s)
        self.memories = MemoryBank(cfg.memory_dir)
        # 伏せた番号（M1〜）→ memory_id（2026-12-01 実験2）。対応はサーバーの中だけに持ち、画面・記録・ログには出さない
        self._blind: dict[str, str] = load_blind_map(cfg.blind_map_file) if cfg.blind_map_file else {}
        self.signer = AudioSigner(cfg.music4all_dir / "audios", cfg.audio_url_ttl_s)
        self.audio = AudioFiles(cfg.music4all_dir / "audios", BASE_DIR / "実行中" / "試聴の音",
                                cfg.audio_kbps)
        self.log: EventLog | None = None  # start() で作る（Ollama の版などが要るため）
        # 前の起動でAIの返事を待っている途中だったものは、待ちを解く
        for st in self.store._cache.values():
            for t in st.get("tasks", {}).values():
                t["busy"] = False

    async def start(self) -> dict[str, Any]:
        """AI（llama-server と Ollama）の版とモデルの識別子を確かめ、記録の準備をする。"""
        version = await self.client.version()
        digest = await self.client.model_digest()
        if not digest:
            raise RuntimeError(f"モデルが Ollama に入っていません: {self.cfg.model}（ollama pull で取る）")
        header = {
            "run_id": self.run_id,
            "phase": self.cfg.phase,
            "app_commit": _git_commit(),
            "ollama_version": version,
            "model": self.cfg.model,
            "model_digest": digest,
            "generation": self.cfg.generation,
            "think": self.cfg.think,
            "num_ctx": self.cfg.num_ctx,
            "num_parallel": self.cfg.num_parallel,
            # 本番のAI（llama-server）の設定。止まったときは1回ごとに Ollama へ切り替え、記録の calls に backend を残す
            "llama_server": ({k: str(v) for k, v in self.cfg.llama.__dict__.items()} if self.cfg.llama else None),
            **self.prompts.record(),
            "ai_versions": {name: pb.record() for name, (pb, _) in self.ai.items() if name != "本番"},
            "texts_version": self.texts.version,
            "catalog": {"include_terms": list(self.cfg.include_terms), "exclude_terms": list(self.cfg.exclude_terms),
                        "n_songs": len(self.catalog.songs), "fingerprint": self.catalog.fingerprint(),
                        "synonyms": self.cfg.synonyms, "search_limit": self.cfg.search_limit,
                        "tool_limit": self.cfg.tool_limit},
            "experiment": self.cfg.raw["experiment"],
            "leakcheck": self.cfg.raw["leakcheck"],
            "ai": self.cfg.raw["ai"],
        }
        self.log = EventLog(self.cfg.raw_log_dir, self.run_id, header)
        logger.info("Ollama %s / %s (%s) / 曲 %d / メモリ %d件", version, self.cfg.model, digest[:12],
                    len(self.catalog.songs), len(self.memories.ids()))
        return header

    def card_for_client(self, song_id: str) -> dict[str, Any]:
        """画面に送る曲のカード（曲のID、歌手名、曲名、主なタグ）。"""
        s = self.catalog.get(song_id)
        return s.card() if s else {"id": song_id, "artist": "", "song": "（不明な曲）", "tags": []}

    def memory_id_for(self, st: dict[str, Any]) -> str | None:
        """その人に入れるメモリのID。実験2の人は状態に伏せた番号（memory_blind）だけを持ち、ここで対応表から引く。"""
        blind = st.get("memory_blind")
        if blind:
            if blind not in self._blind:
                raise KeyError(f"伏せた番号が対応表にありません: {blind}")
            return self._blind[blind]
        return st.get("memory_id")

    def memory_text(self, st: dict[str, Any]) -> str:
        """その人のメモリの文章（サーバーの中だけで使う。メモリなしなら空）。"""
        return self.memories.get(self.memory_id_for(st))

    def check_blind(self, blinds: set[str]) -> None:
        """割り付け表に書いた伏せた番号が、どれも対応表とメモリの置き場所にあるかを確かめる（中身・IDは出さない）。"""
        for b in sorted(blinds):
            mid = self._blind.get(b)
            if mid is None:
                raise RuntimeError(f"伏せた番号 {b} が対応表にありません（{self.cfg.blind_map_file}）")
            if unicodedata.normalize("NFC", mid) not in self.memories.ids():  # get() の失敗の文は ID を含むので使わない
                raise RuntimeError(f"伏せた番号 {b} のメモリの文章が置き場所にありません")
            logger.info("伏せた番号 %s：対応表とメモリの文章を確かめた（ID と中身は出さない）", b)

    def ai_for(self, st: dict[str, Any]) -> tuple[PromptBuilder, Assistant]:
        """その人のAIへの指示の版（なければ本番）。"""
        return self.ai.get(st.get("ai_version") or "本番", self.ai["本番"])
