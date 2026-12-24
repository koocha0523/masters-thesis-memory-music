"""設定ファイル（設定.toml）を読み込み、おかしな値がないかを確かめる。

機械やモデルに依存する値は、すべて設定ファイルから来る。プログラムの中には書かない。
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
# 試しのときだけ、環境変数 PILOT_CONFIG で別の設定ファイルを使える（ふだんは 設定.toml）
DEFAULT_CONFIG = Path(os.environ.get("PILOT_CONFIG", BASE_DIR / "設定.toml"))


class ConfigError(ValueError):
    """設定ファイルの値が使えないときに出す。"""


@dataclass(frozen=True)
class LlamaServer:
    """本番のAI（llama-server）の設定。止まったら Ollama に切り替える。"""

    enabled: bool
    url: str
    timeout_s: float
    retry_after_s: float
    binary: Path
    model_file: Path
    mtp_file: Path
    device: str
    n_cpu_moe: int
    threads: int
    cache_ram_mib: int
    min_p: float
    repeat_penalty: float


@dataclass(frozen=True)
class Config:
    """実験全体の設定。読み込んだあとは変えない。"""

    raw: dict[str, Any]
    host: str
    port: int
    ollama_url: str
    model: str
    num_ctx: int
    num_parallel: int
    request_timeout_s: float
    max_tool_rounds: int
    keep_alive: str
    generation: dict[str, Any]
    think: bool
    music4all_dir: Path
    raw_log_dir: Path
    state_dir: Path
    memory_dir: Path
    assignment_file: Path
    texts_dir: Path
    phase: str
    max_active: int
    practice_seconds: int
    task_seconds: int
    grace_seconds: int
    songs_per_reply: int
    tell_ai_picks: bool
    exclude_shown: bool
    songs_to_pick: int
    practice_songs_to_pick: int
    heartbeat_timeout_s: int
    audio_url_ttl_s: int
    audio_kbps: int
    leak_min_chars: int
    leak_max_retries: int
    template_min_chars: int
    include_terms: tuple[str, ...]
    exclude_terms: tuple[str, ...]
    search_limit: int
    tool_limit: int
    tool_tags_shown: int
    synonyms: dict[str, str] = field(default_factory=dict)
    llama: LlamaServer | None = None   # None なら Ollama だけを使う
    # 2026-12-01 実験2のために足した（書かなければ実験1と同じ動き）
    experiment_name: str = "実験1"          # [experiment] name。記録の印に使う
    questions_file: Path | None = None      # [paths] questions_file。なければ 文面/質問.toml
    blind_map_file: Path | None = None      # [paths] blind_map_file。伏せた番号（M1〜）と memory_id の対応表（中身は画面・記録に出さない）


def _path(value: str) -> Path:
    """設定ファイルのあるフォルダから見た相対パスを、絶対パスにする。"""
    p = Path(value)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """設定ファイルを読み、確かめてから返す。

    Raises:
        ConfigError: 外部のクラウドのモデルが指定されているなど、使えない値があるとき。
    """
    with path.open("rb") as f:
        raw = tomllib.load(f)

    o, g, p, e = raw["ollama"], raw["generation"], raw["paths"], raw["experiment"]
    lc, cat = raw["leakcheck"], raw["catalog"]

    model = str(o["model"])
    # 規則1：外部の会社のAIサービスに送らない。cloud がつくモデルは使わない
    if "cloud" in model.lower():
        raise ConfigError(f"外部のクラウドで動くモデルは使えません: {model}")
    if not str(o["url"]).startswith(("http://127.0.0.1", "http://localhost")):
        raise ConfigError("Ollama はこのPCの中（127.0.0.1）のものだけを使います")
    if int(o["num_ctx"]) < 8192:
        raise ConfigError("num_ctx は 8192 以上にしてください")
    if e["phase"] not in ("pilot", "main"):
        raise ConfigError("phase は pilot か main にしてください")

    llama = None
    ls = raw.get("llama_server", {})
    if ls.get("enabled"):
        if not str(ls["url"]).startswith(("http://127.0.0.1", "http://localhost")):
            raise ConfigError("llama-server はこのPCの中（127.0.0.1）のものだけを使います")
        home = lambda v: Path(os.path.expanduser(str(v)))  # noqa: E731
        llama = LlamaServer(
            enabled=True, url=str(ls["url"]).rstrip("/"), timeout_s=float(ls["timeout_s"]),
            retry_after_s=float(ls["retry_after_s"]), binary=home(ls["binary"]), model_file=home(ls["model_file"]),
            mtp_file=home(ls["mtp_file"]), device=str(ls["device"]), n_cpu_moe=int(ls["n_cpu_moe"]),
            threads=int(ls["threads"]), cache_ram_mib=int(ls["cache_ram_mib"]), min_p=float(ls["min_p"]),
            repeat_penalty=float(ls["repeat_penalty"]))

    generation = {k: g[k] for k in ("temperature", "top_p", "top_k", "seed", "num_predict")}
    generation["num_ctx"] = int(o["num_ctx"])

    return Config(
        raw=raw,
        host=str(raw["server"]["host"]),
        port=int(raw["server"]["port"]),
        ollama_url=str(o["url"]).rstrip("/"),
        model=model,
        num_ctx=int(o["num_ctx"]),
        num_parallel=int(o["num_parallel"]),
        request_timeout_s=float(o["request_timeout_s"]),
        max_tool_rounds=int(o["max_tool_rounds"]),
        keep_alive=str(o["keep_alive"]),
        generation=generation,
        think=bool(g["think"]),
        music4all_dir=_path(p["music4all_dir"]),
        raw_log_dir=_path(p["raw_log_dir"]),
        state_dir=_path(p["state_dir"]),
        memory_dir=_path(p["memory_dir"]),
        assignment_file=_path(p["assignment_file"]),
        texts_dir=_path(p["texts_dir"]),
        phase=str(e["phase"]),
        max_active=int(e["max_active_participants"]),
        practice_seconds=int(e["practice_seconds"]),
        task_seconds=int(e["task_seconds"]),
        grace_seconds=int(e["grace_seconds"]),
        songs_per_reply=int(raw["ai"]["songs_per_reply"]),
        tell_ai_picks=bool(raw["ai"]["tell_ai_picks"]),
        exclude_shown=bool(raw["ai"]["exclude_shown"]),
        songs_to_pick=int(e["songs_to_pick"]),
        practice_songs_to_pick=int(e["practice_songs_to_pick"]),
        heartbeat_timeout_s=int(e["heartbeat_timeout_s"]),
        audio_url_ttl_s=int(e["audio_url_ttl_s"]),
        audio_kbps=int(e.get("audio_kbps", 0)),
        leak_min_chars=int(lc["min_chars"]),
        leak_max_retries=int(lc["max_retries"]),
        template_min_chars=int(lc["template_min_chars"]),
        include_terms=tuple(str(t).lower() for t in cat["include_terms"]),
        exclude_terms=tuple(str(t).lower() for t in cat["exclude_terms"]),
        search_limit=int(cat["search_limit"]),
        tool_limit=int(cat["tool_limit"]),
        tool_tags_shown=int(cat["tool_tags_shown"]),
        synonyms={str(k): str(v).lower() for k, v in cat.get("synonyms", {}).items()},
        llama=llama,
        experiment_name=str(e.get("name", "実験1")),
        questions_file=_path(p["questions_file"]) if p.get("questions_file") else None,
        blind_map_file=_path(p["blind_map_file"]) if p.get("blind_map_file") else None,
    )
