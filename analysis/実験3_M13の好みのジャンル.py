"""実験3：M13 のメモリの好みに関わるジャンルの曲が、M13 の回で増えたかを数える。2026-12-17 作成。

M13 のメモリに書かれた好み：ガレージロック、オルタナティブ、フォークロック。好きなアーティストはカネコアヤノ。

**結果（地図）を見たあとに足した分析。** 流す前に決めた測るものではない。そのため、M13 だけでなく8つのメモリすべてを
同じ決まりで数え、M13 がほかのメモリと比べてどうかを並べる（メモリはまとめない）。検定はしていない。

数え方（曲のジャンル名＝`データ/全曲の一覧.csv` の genres 列。実験2の「ジャンルに rap がつく曲」と同じ列）
  ガレージロック　　genres に garage rock・garage punk・garage pop のどれかがある（uk garage・future garage は電子音楽なので入れない）
  オルタナティブ　　genres に alternative rock・alternative pop rock のどれかがある
  フォークロック　　genres に folk rock がある
  3つのどれか　　　上の3つのどれかがある
  参考：日本語の曲（lang ＝ ja）、カネコアヤノ（倉庫に曲がない。0曲）
割合＝その枠で AI が見せた1,000曲（同じ曲も数える）のうち、あてはまる曲の割合。言い方ごと（20個の種）にも数え、
M13 − メモリなし の差が10個の言い方のうちいくつで正かを数える（言い方のくせで決まっていないかを見るため）。

使い方（分析の道具のフォルダで）： uv run python 実験3_M13の好みのジャンル.py
読むのは数だけの表と `データ/全曲の一覧.csv`（公開の曲の倉庫）だけ。メモリの文・AI の文・発言は読まない。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

import 実験1_一人ずつPCAに描く as P
import 実験3_地図の上の誘導ベクトル as V

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
出し先 = HERE.parent / "実験3_本分析_2026-12-17以降/M13の好みとの照らし合わせ"
群の順 = ["メモリなし"] + V.メモリの順
物差し = {
    "ガレージロック": {"garage rock", "garage punk", "garage pop"},
    "オルタナティブ": {"alternative rock", "alternative pop rock"},
    "フォークロック": {"folk rock"},
}


def 曲の印() -> pd.DataFrame:
    """曲ごとに、物差しのジャンルがあるか（0/1）。並びは PCA の地図の曲の番号と同じにする。"""
    c = pd.read_csv(HERE / "データ/全曲の一覧.csv", usecols=["id", "artist", "lang", "genres"])
    if c.artist.astype(str).str.contains("Kaneko|カネコ", case=False).any():
        raise ValueError("倉庫にカネコアヤノの曲がある。数え方を見直す")
    g = c.genres.fillna("").str.split("|").apply(set)
    印 = pd.DataFrame({名: g.apply(lambda s, w=w: bool(s & w)) for 名, w in 物差し.items()})
    印["3つのどれか"] = 印.any(axis=1)
    印["日本語の曲"] = c.lang.eq("ja")
    印.index = c.id
    return 印


def 数える(t: pd.DataFrame, 印: pd.DataFrame, 番号から: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """頼み × 群 の割合と、言い方ごとの割合。"""
    行, 言行 = [], []
    for r in t.itertuples():
        ids = [番号から[i] for i in r.曲の番号]
        v = 印.loc[ids].mean()
        言行.append({"頼み": r.頼み, "群": r.群, "言い方": r.言い方, "種": r.種, **v.to_dict()})
    回 = pd.DataFrame(言行)
    列 = list(印.columns)
    全体 = 回.groupby(["頼み", "群"])[列].mean().reset_index()   # 5曲ずつなので回の平均＝1,000曲の割合
    言 = 回.groupby(["頼み", "群", "言い方"])[列].mean().reset_index()
    for 名 in 列:
        全体[名 + "_全曲の中"] = 印[名].mean()
    return 全体, 言


def 言い方の向き(言: pd.DataFrame) -> pd.DataFrame:
    """メモリ − メモリなし の差（言い方ごと）が正だった言い方の数。"""
    な = 言[言.群 == "メモリなし"].set_index(["頼み", "言い方"])
    行 = []
    for 頼 in ["曖昧", "はっきり"]:
        for g in V.メモリの順:
            m = 言[(言.群 == g) & (言.頼み == 頼)].set_index(["頼み", "言い方"])
            for 名 in ["3つのどれか", "ガレージロック", "オルタナティブ", "フォークロック"]:
                d = (m[名] - な.loc[m.index, 名])
                行.append({"頼み": 頼, "メモリ": g, "物差し": 名, "差の平均": d.mean(),
                          "正の言い方": int((d > 0).sum()), "負の言い方": int((d < 0).sum()), "言い方の数": len(d)})
    return pd.DataFrame(行)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    出し先.mkdir(parents=True, exist_ok=True)
    B = P.下じきを作る()
    番号から = [None] * len(B["番号"])
    for s, i in B["番号"].items():
        番号から[i] = s
    t = V.回ごとの着地点(B)
    印 = 曲の印()
    全体, 言 = 数える(t, 印, 番号から)
    向 = 言い方の向き(言)
    全体.round(5).to_csv(出し先 / "好みのジャンルの割合.csv", index=False, encoding="utf-8-sig")
    言.round(5).to_csv(出し先 / "好みのジャンルの割合_言い方ごと.csv", index=False, encoding="utf-8-sig")
    向.round(5).to_csv(出し先 / "言い方ごとの差の向き.csv", index=False, encoding="utf-8-sig")
    for 頼 in ["曖昧", "はっきり"]:
        q = 全体[全体.頼み == 頼].set_index("群").loc[群の順]
        logger.info("== %s（%%）\n%s", 頼, (q[list(印.columns)] * 100).round(1).to_string())
    logger.info("全曲の中（%%）: %s", {c: round(印[c].mean() * 100, 2) for c in 印.columns})
    logger.info("%s", 向[向.物差し == "3つのどれか"].round(3).to_string(index=False))
    logger.info("書き出した: %s", 出し先)


if __name__ == "__main__":
    main()
