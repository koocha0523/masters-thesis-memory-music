"""古い結論を確かめ直すための、下ごしらえ。

**3つの地図で同じ数字を出す。**

| 地図 | 中身 | 使われた場所 |
|---|---|---|
| **音1280** | 1曲＝1280個の数。**古い分析（2026-11〜12）が使った地図そのもの** | `本分析_全員_20261130/` |
| **PCA** | 4つの数値を2次元に押しつぶしたもの | `16_`〜`22_` |
| **U-Matrix** | ジャンルの重なりで並べた4,100ます | `19_`〜`22_` |

**音1280 を入れたのが肝です。** これで「古い数字を再現できるか」から確かめられます。
再現できなければ、こちらの計算が違う。再現できて PCA で出なければ、**地図の違い**です。

**散らばりの目盛り**はどの地図も「でたらめに選んだ2曲の距離＝1.0」にそろえます
（古い分析と同じ）。だから 0.76 のような古い数字と直に比べられます。

読むのは `データ/` の地図と `書き出し/本実験/` の表だけ。
生データ・参加者の発言・AIの文・メモリの文章は読まない。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

import 手法_共通 as k
import 実験1_地図をそろえる as M

標本 = 5000
書 = k.HERE / "データ"
表 = k.HERE.parent / "書き出し/本実験"


# ───────────────────────── 3つの地図 ─────────────────────────

def 基準距離(Y: np.ndarray) -> float:
    rng = np.random.default_rng(k.種)
    i = rng.choice(len(Y), size=min(標本, len(Y)), replace=False)
    return float(pdist(Y[i]).mean())


def 地図たち() -> dict[str, dict]:
    m = k.材料を作る()
    番号 = {s: i for i, s in enumerate(m["ids"])}
    出 = {}

    d = np.load(書 / "地図_音.npz", allow_pickle=True)
    assert list(d["ids"]) == list(m["ids"]), "音の地図と材料で曲の並びが違う"
    出["音1280"] = {"Y": np.asarray(d["vectors"], np.float32), "測り方": "コサイン"}

    p = M.読む("PCA")
    出["PCA"] = {"Y": np.asarray(p["Y"], float)}

    e = np.load(k.HERE / "結果/手法_SOM_ESOM/ESOM_ジャッカード 50-50.npz")
    出["U-Matrix"] = {"Y": np.asarray(e["位置"], float)[e["割当"]]}

    for 名, g in 出.items():
        g["番号"] = 番号
        g.setdefault("測り方", "ユークリッド")
        # **音1280だけ、古い分析とまったく同じにする。**
        # 古い道具 `指標.spread` は「コサイン距離の平均」で、目盛りそろえをしていない
        # （`試聴と散らばり.py` の13行目に明記）。そこを合わせないと数字が再現できない。
        g["基準"] = 1.0 if g["測り方"] == "コサイン" else 基準距離(g["Y"])
        g["重心"] = g["Y"].mean(axis=0)
    return 出


def 散らばり(曲たち, g: dict) -> float:
    """すべての2曲の組の距離の平均。

    音1280は**コサイン距離**（古い分析の `指標.spread` と同じ。目盛りそろえなし）。
    2次元の地図は**ユークリッド距離**を、でたらめな2曲＝1.0 にそろえる。
    """
    i = [g["番号"][s] for s in 曲たち if s in g["番号"]]
    if len(i) < 2:
        return np.nan
    X = g["Y"][i]
    やり = "cosine" if g["測り方"] == "コサイン" else "euclidean"
    return float(pdist(X, metric=やり).mean()) / g["基準"]


def 重心(曲たち, g: dict) -> np.ndarray | None:
    i = [g["番号"][s] for s in 曲たち if s in g["番号"]]
    return g["Y"][i].mean(axis=0) if i else None


# ───────────────────────── 行動の表（地図に関わらない） ─────────────────────────

def _読む(名: str) -> pd.DataFrame:
    t = pd.read_csv(表 / f"{名}.csv")
    t.columns = [c.lstrip("﻿") for c in t.columns]
    return t[t.task.isin(["task1", "task2"])].copy()


def 行動の表() -> dict[str, pd.DataFrame]:
    """試聴・選ぶ操作を、回に割り振る。回の境目はAIの答えが届いた時刻。"""
    答 = _読む("AIの答え")[["participant_id", "task", "turn", "t_task_s"]]
    試 = _読む("試聴")
    操 = _読む("選ぶ操作")

    def 回を振る(t: pd.DataFrame) -> pd.DataFrame:
        出 = []
        for 鍵, g in t.groupby(["participant_id", "task"], sort=False):
            a = 答[(答.participant_id == 鍵[0]) & (答.task == 鍵[1])].sort_values("t_task_s")
            if a.empty:
                continue
            g = g.copy()
            g["turn"] = np.searchsorted(a.t_task_s.to_numpy(), g.t_task_s.to_numpy(),
                                        side="right")
            g = g[g.turn >= 1]
            g["turn"] = a.turn.to_numpy()[g.turn.to_numpy() - 1]
            出.append(g)
        return pd.concat(出, ignore_index=True) if 出 else t.iloc[:0]

    試 = 回を振る(試)
    操 = 回を振る(操)
    # 1曲ごとの聴いた秒（その回のぶん）
    秒 = (試[試.listened_s > 0].groupby(["participant_id", "task", "turn", "song_id"])
          .listened_s.sum().reset_index())
    return {"答え": 答, "試聴": 試, "選ぶ操作": 操, "回ごとの秒": 秒}


def 人ごとの行動() -> pd.DataFrame:
    """聴く時間の偏り（ジニ係数）と、聴き直しの割合。課題1と2の平均。"""
    試 = _読む("試聴")
    見 = _読む("見せた曲")
    行 = []
    for 鍵, g in 試.groupby(["participant_id", "task"], sort=False):
        秒 = g[g.listened_s > 0].groupby("song_id").listened_s.sum().to_numpy()
        秒 = np.sort(秒[秒 > 0])
        if len(秒) < 2:
            continue
        n = len(秒)
        ジニ = float((2 * np.arange(1, n + 1) - n - 1) @ 秒 / (n * 秒.sum()))
        再 = g[g.action == "play"].groupby("song_id").size()
        行.append({"participant_id": 鍵[0], "task": 鍵[1], "偏り": ジニ,
                   "聴いた秒の合計": float(秒.sum()),
                   "1曲あたりの秒": float(秒.mean()),
                   "2回以上再生した曲": int((再 >= 2).sum()),
                   "再生の合計": int(再.sum()),
                   "聴き直しの割合": float((再 - 1).clip(lower=0).sum() / max(再.sum(), 1))})
    t = pd.DataFrame(行)
    return t.groupby("participant_id")[["偏り", "聴いた秒の合計", "1曲あたりの秒",
                                        "2回以上再生した曲", "聴き直しの割合"]].mean()


# ───────────────────────── 地図ごとの表 ─────────────────────────

def 回ごと(D: k.記録, g: dict, 行動: dict) -> pd.DataFrame:
    """人×課題×回ごとに、5曲の散らばりと、その回の選んだ数・聴いた秒。"""
    T = D.ターン()
    選 = (行動["選ぶ操作"][行動["選ぶ操作"].action == "add"]
          .groupby(["participant_id", "task", "turn"]).size().rename("選んだ数"))
    秒 = (行動["回ごとの秒"].groupby(["participant_id", "task", "turn"])
          .agg(その回の秒=("listened_s", "sum"), その回の曲数=("song_id", "size")))
    行 = []
    for r in T.itertuples():
        行.append({"participant_id": r.participant_id, "task": r.task, "turn": int(r.turn),
                   "condition": r.condition, "memory_id": r.memory_id,
                   "cafe1": r.cafe1, "cafe2": r.cafe2,
                   "5曲の散らばり": 散らばり(r.songs, g)})
    t = pd.DataFrame(行)
    t = t.join(選, on=["participant_id", "task", "turn"])
    t = t.join(秒, on=["participant_id", "task", "turn"])
    return t.fillna({"選んだ数": 0, "その回の秒": 0.0, "その回の曲数": 0})


def 組ごと(D: k.記録, g: dict, 回表: pd.DataFrame) -> pd.DataFrame:
    """人×課題ごとに、見せた曲すべて・選んだ8曲・1回目の5曲の散らばり。"""
    層 = {名: {(r.participant_id, r.task): list(r.songs) for r in D.組(名).itertuples()}
         for 名 in ("見せた曲", "最後の8曲")}
    行 = []
    for (p, 課), q in 回表.groupby(["participant_id", "task"], sort=False):
        q = q.sort_values("turn")
        見 = 層["見せた曲"].get((p, 課), [])
        八 = 層["最後の8曲"].get((p, 課), [])
        c = 重心(見, g)
        行.append({"participant_id": p, "task": 課,
                   "condition": q.condition.iloc[0], "memory_id": q.memory_id.iloc[0],
                   "cafe": q.cafe1.iloc[0] if 課 == "task1" else q.cafe2.iloc[0],
                   "cafe_order": f"{q.cafe1.iloc[0]}{q.cafe2.iloc[0]}",
                   "回数": len(q),
                   "見せた曲の散らばり": 散らばり(見, g),
                   "選んだ8曲の散らばり": 散らばり(八, g),
                   "1回目の5曲の散らばり": float(q["5曲の散らばり"].iloc[0]),
                   "最後の回の5曲の散らばり": float(q["5曲の散らばり"].iloc[-1]),
                   "5曲の散らばりの平均": float(q["5曲の散らばり"].mean()),
                   "5曲の散らばりの上下": float(q["5曲の散らばり"].std(ddof=1))
                   if len(q) > 1 else np.nan,
                   "5曲の散らばりの傾き": (float(np.polyfit(q.turn, q["5曲の散らばり"], 1)[0])
                                   if len(q) >= 3 else np.nan),
                   "見せた曲の重心x": (float(c[0]) if c is not None else np.nan),
                   "見せた曲の数": len([s for s in 見 if s in g["番号"]]),
                   "選んだ8曲の数": len([s for s in 八 if s in g["番号"]])})
    return pd.DataFrame(行)
