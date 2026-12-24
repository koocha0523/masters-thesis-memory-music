"""AIへの指示（システムプロンプト）と、検索の道具の定義を組み立てる。

2つの条件で、指示は「利用者について覚えていること」の部分以外、1文字も違わない（規則：条件の比較のため）。
メモリなしの条件では、同じ場所を「なし」にする。
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

NO_MEMORY = "なし"

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_songs",
        "description": (
            "カフェ向けの曲の一覧を検索する。ジャンル、雰囲気、楽器、年代、歌手名、曲名などの言葉で探せる。"
            "英語のタグ（jazz, bossa nova, acoustic, piano, mellow, 70s など）がよく当たる。"
            "返すのは、曲のID、歌手名、曲名、主なタグ。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "検索の言葉。空白で区切って複数書ける"},
            },
            "required": ["query"],
        },
    },
}


@dataclass(frozen=True)
class FixedTexts:
    """AIまわりの決まった文。"""

    fixed_reply: str
    fallback: str
    error: str
    retry_instruction: str
    ground_instruction: str
    plan_instruction: str
    picks_notice: str
    results_wrap: str
    no_search_wrap: str
    default_message: str
    force_search_instruction: str = ""          # 取りこぼしを防ぐため、もう一度だけ検索の言葉を書かせる指示
    chitchat_phrases: tuple[str, ...] = ()      # これだけでできた発言は検索しない（お礼・あいさつ・あいづち）
    explain_instruction: str = ""               # 選んだ曲を画面の並びの順に説明させる指示（空なら、番号と説明を1回で書かせる前の形）
    append_song_list: bool = False              # 答えの最後に、プログラムが曲の一覧（曲名 / 歌手名、カードの順）をつけるか


class PromptBuilder:
    """文面フォルダの指示のひな形から、AIへの指示を作る。"""

    def __init__(self, texts_dir: Path, songs_to_pick: int, songs_per_reply: int = 5) -> None:
        self.template = (texts_dir / "AIへの指示.md").read_text(encoding="utf-8")
        with (texts_dir / "AIの決まった文.toml").open("rb") as f:
            t = tomllib.load(f)
        self.fixed = FixedTexts(t["決まった返事"], t["差し替えの文"], t["不具合の文"], t["作り直しの指示"],
                                t["検索し直しの指示"], t["検索の言葉を決める指示"],
                                t["選んでいる曲の知らせ"], t["検索結果の渡し方"], t["検索しなかったときの渡し方"],
                                t["曲だけ出すときの文"], t.get("必ず検索させる指示", ""),
                                tuple(t.get("検索しなくてよい発言", [])), t.get("説明の書き方", ""),
                                bool(t.get("答えの最後に曲の一覧をつける", False)))
        self.songs_to_pick = songs_to_pick
        self.songs_per_reply = songs_per_reply
        joined = self.template + "\n" + repr(t) + "\n" + repr(SEARCH_TOOL)
        self.version = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]

    def build(self, memory: str | None, songs_to_pick: int | None = None) -> str:
        """指示を組み立てる。memory が None か空なら「なし」を入れる。
        2026-11-17：カフェの情報（依頼書）は渡さない。曲数も伝えない。"""
        mem = memory.strip() if memory and memory.strip() else NO_MEMORY
        return (
            self.template
            .replace("{{曲数}}", str(songs_to_pick or self.songs_to_pick))
            .replace("{{決まった返事}}", self.fixed.fixed_reply)
            .replace("{{1回の曲数}}", str(self.songs_per_reply))
            .replace("{{メモリ}}", mem)
        )

    def record(self) -> dict:
        """記録に残す、指示の版と全文（メモリの部分は空欄のひな形のまま）。"""
        return {
            "prompt_version": self.version,
            "prompt_template": self.template,
            "tool_definition": SEARCH_TOOL,
            "fixed_texts": self.fixed.__dict__,
        }
