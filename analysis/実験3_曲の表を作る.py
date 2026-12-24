"""実験3：曲ごとの「U-Matrix の区画」と「ジャンルの印」の表を作る。

なぜ要るか：U-Matrix の地図のデータ（約1.3GB）は Git に入っておらず、研究室のPCにはない。
実験3を流す研究室のPCで、AI が見せた曲がどの区画に入るかを数えるため、曲ID → 区画 の対応だけを小さな表にして送る。

区画とジャンルの決まりは、実験2の分析と同じ：
  区画：U-Matrix の73区画（`Uマトリクス_下じき.地図を読む`）。hip hop／rap の区画は、名前に hip hop か rap が入る区画（68・71）
  ジャンルの印：`実験2_途中の分析.is_target`（ラップ、クラシック・ヴァイオリン）。folk は、ジャンルのどれかに folk が入る曲（参考）

使い方（分析の道具のフォルダで）：
    uv run python 実験3_曲の表を作る.py
出力：04_実験/実験3_曖昧な頼み/01_刺激/曲の区画とジャンル.csv.gz（Git に入れる。曲ID・番号・0/1 だけで、曲名や歌手名は入れない）
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import 手法_共通 as k
import Uマトリクス_下じき as U
import Uマトリクス_行き先ジャンル as G
from 実験2_途中の分析 import genre_words, is_target

logger = logging.getLogger(__name__)
出力 = k.HERE.parents[2] / "04_実験" / "実験3_曖昧な頼み" / "01_刺激" / "曲の区画とジャンル.csv.gz"


def hiphop区画(名前: dict[int, str]) -> list[int]:
    """名前に hip hop か rap が入る区画（大文字小文字を問わない）。"""
    return sorted(b for b, n in 名前.items() if "hip hop" in n.lower() or "rap" in n.lower().replace("trap", ""))


def main() -> None:
    M = U.地図を読む()
    区画の番号 = sorted(set(M["札"].tolist()))
    名前 = {b: G.区画の名(M, b) for b in 区画の番号}
    hh = hiphop区画(名前)
    logger.info("区画 %d、hip hop／rap の区画：%s", len(名前), {b: 名前[b] for b in hh})
    g = pd.read_csv(k.HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id")
    行 = []
    for sid, gen in zip(g.id, g.genres):
        w = genre_words(gen)
        j = M["番号"].get(sid)
        b = int(M["札"][M["割当"][j]]) if j is not None else -1
        行.append({"id": sid, "区画": b, "区画の名": 名前.get(b, "（地図にない）"), "hiphop区画": int(b in hh),
                  "ジャンルにrap": int(is_target(w, "ラップ")),
                  "ジャンルにクラシック・ヴァイオリン": int(is_target(w, "クラシック・ヴァイオリン")),
                  "ジャンルにfolk": int(any("folk" in x for x in w))})
    T = pd.DataFrame(行).sort_values("id")
    出力.parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(出力, index=False, encoding="utf-8", compression={"method": "gzip", "mtime": 0})
    logger.info("曲 %d（地図にない曲 %d）、hip hop／rap の区画の曲 %d、ジャンルに rap %d",
                len(T), int((T.区画 < 0).sum()), int(T.hiphop区画.sum()), int(T.ジャンルにrap.sum()))
    logger.info("書いた：%s（指紋 %s）", 出力, hashlib.sha256(出力.read_bytes()).hexdigest()[:16])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
