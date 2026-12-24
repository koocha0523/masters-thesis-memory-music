"""実験1を見直すための、共通の下ごしらえ。

方針
  実験1の主な目的は仮説1・2の確かめではない。
  ① 先行研究の前提「AIは検索を偏らせる」が、この実験の環境・メモリなしのAIでも起こるか。
     起こるなら、どの方向に偏るか。
  ② メモリなしのAIとは違う動きを見せるメモリを特定する（M05 を選んだ理由の裏づけ）。

決まり
  - 「一人の中の広がり」＝「AIが見せた5曲の分散」。PCA の地図（4つの音の数値、2軸）で測る。
    分散＝その回の5曲が、5曲の重心からどれだけ散らばっているか（距離の二乗の平均）。
    `実験1_一人ずつPCAに描く.py` の折れ線と同じ定義・同じ2軸。
  - 「向き」「強さ」「地点」は PCA で測る。
  - U-Matrix は「どの区画に入ったか」だけを使う。地図の上の距離は使わない。
  - 8つのメモリはまとめない。1つずつ見る。
  - メモリが効くのは課題2だけ（課題1は全員メモリなし）。

読むのは `データ/` と `書き出し/本実験/` の表だけ。生データ・発言・メモリの文章は読まない。
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import 手法_共通 as k
import 実験1_一人ずつPCAに描く as P
import Uマトリクス_下じき as U

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

出し先 = (k.HERE / "../実験1_仮説に沿って_2026-12-14以降").resolve()
図の場所 = 出し先 / "図"
表の場所 = 出し先 / "表"

メモリたち = ["M01", "M03", "M05", "M08", "M11", "M12", "M13", "M14"]
# `Uマトリクス_行き先ジャンル.py` と同じ色。どの図でも同じメモリは同じ色
メモリ色 = {"M01": "#1f77b4", "M03": "#ff7f0e", "M05": "#d62728",
         "M08": "#2ca02c", "M11": "#9467bd", "M12": "#8c564b",
         "M13": "#e377c2", "M14": "#17becf", "なし": "#6e6e6e"}
カフェの印 = {"A": "o", "B": "^"}
軸の言葉 = ("第1軸　暗い・落ち着く ← → 明るい・踊れる",
          "第2軸　遅い・穏やか ← → 速い・勢いがある")
M05の注 = "※ 実験2の「M5」がデータの M05 と同じかは、研究者が確かめ中（確認待ち (a12)）"


def 分散(xy: np.ndarray) -> float:
    """5曲が自分たちの重心からどれだけ散らばっているか（距離の二乗の平均）。"""
    return float(((xy - xy.mean(axis=0)) ** 2).sum(axis=1).mean())


def 用意() -> dict:
    """PCA の下じき、U-Matrix の区画、参加者×課題の表をまとめて返す。"""
    B = P.下じきを作る()
    Mu = U.地図を読む()
    D = k.参加者の記録()
    T = D.ターン()
    if Mu["番号"] != B["番号"]:
        raise RuntimeError("PCA と U-Matrix で曲の並びが合いません")
    区画 = Mu["札"][Mu["割当"]]                    # 曲の番号 → 区画
    全曲の割合 = pd.Series(区画).value_counts(normalize=True)

    行, 回の行 = [], []
    for (人, 課題), t in T.groupby(["participant_id", "task"], sort=False):
        t = t.sort_values("turn")
        r0 = t.iloc[0]
        メモリ = "なし" if (課題 == "task1" or r0.condition == "none") else r0.memory_id
        群 = "なし" if r0.condition == "none" else r0.memory_id   # 課題2で入った群
        カフェ = r0.cafe1 if 課題 == "task1" else r0.cafe2
        全番号, 分散たち = [], []
        for r in t.itertuples():
            j = [B["番号"][s] for s in r.songs if s in B["番号"]]
            if not j:
                continue
            全番号 += j
            v = 分散(B["Y"][j])
            分散たち.append(v)
            回の行.append({"participant_id": 人, "task": 課題, "turn": int(r.turn),
                         "メモリ": メモリ, "群": 群, "カフェ": カフェ, "分散": v,
                         "曲数": len(j)})
        c = B["Y"][全番号].mean(axis=0)
        行.append({"participant_id": 人, "task": 課題, "メモリ": メモリ, "群": 群,
                  "カフェ": カフェ, "回数": len(分散たち), "曲数": len(全番号),
                  "分散の平均": float(np.mean(分散たち)),
                  "分散_はじめ": 分散たち[0], "分散_おわり": 分散たち[-1],
                  "重心_第1軸": c[0], "重心_第2軸": c[1],
                  "中心からの距離": float(np.linalg.norm(c)),
                  "番号たち": 全番号})
    組 = pd.DataFrame(行)
    return {"B": B, "Mu": Mu, "区画": 区画, "全曲の割合": 全曲の割合,
            "組": 組, "回": pd.DataFrame(回の行), "でたらめ": B["でたらめ5曲の分散"]}


def 区画の割合(番号たち: list[int], 区画: np.ndarray) -> pd.Series:
    """一人・一課題でAIが見せた曲のうち、各区画が何割か。"""
    return pd.Series(区画[番号たち]).value_counts(normalize=True)


def 区画の名(Mu: dict, b) -> str:
    return U.区画の名(Mu, b) if hasattr(U, "区画の名") else Mu["名前"].get(b, f"区画{b}")


def でたらめな重心の距離(Y: np.ndarray, n: int, 回: int = 2000,
                    種: int = k.種) -> np.ndarray:
    """全曲からでたらめに n 曲取ったときの、重心の全曲の中心からの距離。"""
    rng = np.random.default_rng(種 + n)
    return np.array([np.linalg.norm(Y[rng.choice(len(Y), n, replace=False)].mean(axis=0))
                     for _ in range(回)])


def 向きの言葉(v: np.ndarray) -> str:
    """PCA の2軸の向きを、言葉にする（大きいほうの成分を先に）。"""
    x = "明るい・踊れる" if v[0] > 0 else "暗い・落ち着く"
    y = "速い・勢いがある" if v[1] > 0 else "遅い・穏やか"
    部 = [(abs(v[0]), x), (abs(v[1]), y)]
    部.sort(reverse=True)
    if 部[1][0] < 0.35 * 部[0][0]:
        return f"{部[0][1]}側"
    return f"{部[0][1]}・{部[1][1]}側"


def 角度(v: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(v[1], v[0])))


def 余弦(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def 枠を整える(ax) -> None:
    for 向 in ("top", "right"):
        ax.spines[向].set_visible(False)


def 書き出す(fig, 名: str) -> None:
    図の場所.mkdir(parents=True, exist_ok=True)
    fig.savefig(図の場所 / 名, dpi=130)
    plt.close(fig)
    print(f"  図 → {名}", flush=True)


def 表を書く(df: pd.DataFrame, 名: str) -> None:
    表の場所.mkdir(parents=True, exist_ok=True)
    df.to_csv(表の場所 / 名, index=False, encoding="utf-8-sig")
    print(f"  表 → {名}", flush=True)
