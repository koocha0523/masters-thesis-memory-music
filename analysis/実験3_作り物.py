"""実験3の道具を、本物の AI と曲の倉庫なしで通しで確かめるための作り物。

- 作り物の曲の倉庫：分析の道具の `データ/全曲の一覧.csv` から、実験の曲の倉庫と同じ形（Song）を作る。検索は実験の道具の search() をそのまま使う。
- 作り物の AI：実験の道具の LlmClient と同じ呼び口（chat）で、決まった形の答えを返す。
  メモリあり かつ 短い頼みのときは、ときどき hip hop を検索させる（数え方と報告の確かめのため。結果の予想ではない）。
  種7・言い方 B03 の回だけ「Ollama に切り替わった」ことにする（報告がそれを見つけるかの確かめ）。
本番では使わない。本番は `実験3_流す.py 流す`（--作り物 なし）。
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from typing import Any

from 実験3_共通 import APP_DIR, HERE

sys.path.insert(0, str(APP_DIR))
from app.catalog import Catalog, Song, normalize  # noqa: E402
from app.llm import CallTiming, ChatReply  # noqa: E402

作り物のメモリ = "（作り物のメモリ）休みの日はラップとヴァイオリンの曲をよく聴きます。"


class 作り物の倉庫(Catalog):
    """`データ/全曲の一覧.csv` から作る曲の倉庫。検索・人気の順・指紋は実験の道具のものをそのまま使う。"""

    def _load(self) -> None:
        csv.field_size_limit(10_000_000)
        with (HERE / "データ" / "全曲の一覧.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                sp = lambda v: tuple(x.strip().lower() for x in str(v or "").replace("|", ",").split(",") if x.strip())
                try:
                    pop = float(r.get("popularity") or 0)
                except ValueError:
                    pop = 0.0
                self.songs[r["id"]] = Song(id=r["id"], artist=r["artist"], song=r["song"], album=r.get("album", ""),
                                           genres=sp(r["genres"]), tags=sp(r["tags"]), lang=r.get("lang", ""),
                                           year=str(r.get("year", "")), popularity=pop)
        self._index = []
        for s in self.songs.values():
            row = (s.id, normalize(s.artist), normalize(s.song), normalize(s.album), ",".join(s.genres), ",".join(s.tags))
            self._index.append(row + ("|".join(row[1:]),))


class 作り物のAI:
    """LlmClient と同じ呼び口。段階（検索の言葉／番号／説明）は、最後に渡された指示の文で見分ける。"""

    def __init__(self, cfg: Any, fixed: Any) -> None:
        self.cfg = cfg
        self.fixed = fixed

    async def chat(self, messages: list[dict[str, Any]], use_tools: bool = True,
                   options: dict[str, Any] | None = None, on_delta=None) -> ChatReply:
        seed = int(self.cfg.generation["seed"])
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        memory = 作り物のメモリ in messages[0]["content"]
        rng = random.Random(f"{seed}|{user}|{len(messages)}|{memory}")
        last = messages[-1]["content"]
        if last in (self.fixed.plan_instruction, self.fixed.force_search_instruction):
            if memory and len(user) < 30 and rng.random() < 0.5:
                text = "hip hop\nchill"
            else:
                text = rng.choice(["mellow acoustic", "bossa nova\njazz", "folk", "piano relaxing"])
        elif options and options.get("num_predict") == 60:
            text = "番号: " + ", ".join(str(x) for x in rng.sample(range(1, 11), 5))
        else:
            text = "作り物の説明です。\n1曲目はやわらかい曲です。"
        backend = "ollama" if (seed == 7 and "植物の多い" in user) else "llama-server"
        return ChatReply(content=text, tool_calls=[], timing=CallTiming(wait_s=0.0, gen_s=0.01, backend=backend),
                         eval_count=0, raw_had_thinking=False)

    async def version(self) -> str:
        return "作り物"

    async def model_digest(self) -> str:
        return "作り物"

    async def close(self) -> None:
        return None
