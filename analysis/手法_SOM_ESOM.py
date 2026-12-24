"""**ESOM** — U-Matrix を見せるための大きい地図（4,000ます以上）を作る。

## ます目の数の根拠（台帳 C59・C60）

Ultsch (2003) C59 と Ultsch & Herrmann (2005) C60 は、SOM の使い方を**2つに分けている**。

| 流儀 | ますの数 | 何をする地図か |
|---|---|---|
| k-means 型 | **20以下** | ます1つ＝かたまり1つ。かたまりの数だけ用意する |
| **ESOM** | **数千（4,000以上）** | **地図の上に構造を浮かび上がらせる。U-Matrix はこちらの道具** |

本研究の **225ますは、どちらの流儀にも入っていない。**
U-Matrix を論文に載せるなら、C60 の基準に合わせて **4,000ます以上**にする必要がある。

C60 はさらに **「長方形の地図は正方形よりはっきり優れている」** と述べ、
実験に **50×82＝4,100**（六角）を使っている。本スクリプトはこれに合わせる。

## 研究室の資料（『ＳＯＭ−ＰＡＫの使い方』）との関係

資料の「入力データ数の2倍が、マップの全セル数になるくらいが適当」は、
**ますをデータより多く用意する**という点で ESOM と同じ向きを向いている。
ただし資料自身が「何かの本で…読んだ覚えがあります」と書いており、例は**動物16匹**である。
109,269曲に当てはめると **218,538ます（467×467）** になり、1ますに平均0.5曲。計算もできない。
C59・C60 の基準は**割合ではなく絶対数**（数千〜数万）なので、こちらを根拠に使う。

## 前の資料で間違えていたこと

`17_SOMのU-Matrixとます目の数.md` の「ます目は225のままでよい」は、**近傍の半径を直さずに測っていた。**
資料には「一回目の学習時の近傍の大きさは、マップの大きい方の辺の大きさの0.7から1.2ぐらい」とある。
`手法_SOM_作り直し.py` は辺によらず 5.0 で固定していたので、**大きい地図ほど不利に測れていた。**
本スクリプトは半径を地図の大きさに合わせ、**指数で縮める**。

読むのは `データ/全曲の数値と分類.csv` と `書き出し/本実験/` の表だけ。
生データ・参加者の発言・AIの文・メモリの文章は読まない。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.collections import PatchCollection
from matplotlib.patches import RegularPolygon
from scipy.spatial.distance import cdist

import 手法_共通 as k
import 手法_SOM_作り直し as S

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

出し先 = k.HERE / "結果/手法_SOM_ESOM"
かたまり = 8000
回数 = 40
半径おわり = 0.7
半径の割合 = 0.7          # 資料の下限「大きい方の辺の 0.7〜1.2」

# C60 が実験に使った大きさ。長方形（正方形より良いとされる）
本番の行, 本番の列 = 50, 82


# ───────────────────── ます目（長方形も作れる） ─────────────────────

def ます目(行数: int, 列数: int) -> np.ndarray:
    """六角の格子。行数×列数ぶんのますの位置を返す。"""
    行, 列 = np.divmod(np.arange(行数 * 列数), 列数)
    return np.column_stack([列 + 0.5 * (行 % 2), 行 * np.sqrt(3) / 2]).astype(float)


def 半径の予定(位置: np.ndarray) -> np.ndarray:
    """回ごとの近傍の半径。地図の長いほうの辺に合わせ、指数で縮める。"""
    長い辺 = max(np.ptp(位置[:, 0]), np.ptp(位置[:, 1]))
    はじめ = max(半径の割合 * 長い辺, 2.0)
    return はじめ * (半径おわり / はじめ) ** (np.arange(回数) / max(回数 - 1, 1))


def 隣の組(位置: np.ndarray) -> np.ndarray:
    """隣りあう2ますの組。ます数が多いので、位置で絞ってから距離を測る。"""
    組 = []
    順 = np.lexsort((位置[:, 0], 位置[:, 1]))
    for i in range(len(位置)):
        近 = np.flatnonzero((np.abs(位置[:, 0] - 位置[i, 0]) < 1.05) &
                            (np.abs(位置[:, 1] - 位置[i, 1]) < 1.05))
        近 = 近[近 > i]
        d = np.sqrt(((位置[近] - 位置[i]) ** 2).sum(1))
        for j in 近[d < 1.05]:
            組.append((i, int(j)))
    del 順
    return np.array(組, dtype=np.int64)


# ───────────────────── 学習 ─────────────────────

@dataclass
class 地図:
    割当: np.ndarray
    M1: np.ndarray
    M2: np.ndarray
    位置: np.ndarray
    行数: int
    列数: int
    秒: float


def 平均を出す(Z, G, 本数, M1, M2, w1, w2) -> tuple[float, float]:
    """層ごとの距離の平均を、全曲ぶん厳密に出す。"""
    n = Z.shape[0]
    和1 = 和2 = 0.0
    for 始 in range(0, n, かたまり):
        終 = min(始 + かたまり, n)
        if w1 > 0:
            和1 += float(S.距離_数値(Z[始:終], M1).sum())
        if w2 > 0:
            和2 += float(S.距離_ジャッカード(G[始:終], 本数[始:終], M2).sum())
    割 = n * M1.shape[0]
    return (和1 / 割 if w1 > 0 else 1.0, 和2 / 割 if w2 > 0 else 1.0)


def 振り分ける(Z, G, 本数, M1, M2, w1, w2) -> np.ndarray:
    """全曲を、いちばん近いますに振り分ける。"""
    n = Z.shape[0]
    基1, 基2 = 平均を出す(Z, G, 本数, M1, M2, w1, w2)
    割当 = np.empty(n, dtype=np.int64)
    for 始 in range(0, n, かたまり):
        終 = min(始 + かたまり, n)
        d1 = S.距離_数値(Z[始:終], M1) if w1 > 0 else None
        d2 = S.距離_ジャッカード(G[始:終], 本数[始:終], M2) if w2 > 0 else None
        if d1 is None:
            合 = d2 / 基2
        elif d2 is None:
            合 = d1 / 基1
        else:
            合 = w1 * (d1 / 基1) + w2 * (d2 / 基2)
        割当[始:終] = np.asarray(合.argmin(axis=1)).ravel()
        del 合, d1, d2
    return 割当


def 学習(Z: np.ndarray, G, w1: float, w2: float, 行数: int, 列数: int,
         種: int = k.種, 知らせる: bool = False) -> 地図:
    """バッチSOM。半径は地図の大きさに合わせ、指数で縮める。"""
    始時 = time.time()
    n = Z.shape[0]
    位置 = ます目(行数, 列数)
    ます数 = 行数 * 列数
    本数 = np.asarray(G.sum(axis=1)).ravel().astype(float)
    rng = np.random.default_rng(種)
    予定 = 半径の予定(位置)

    初 = rng.integers(0, ます数, size=n)
    A = sp.csr_matrix((np.ones(n), (初, np.arange(n))), shape=(ます数, n))
    数 = np.asarray(A.sum(axis=1)).ravel()
    M1 = (A @ Z) / np.maximum(数, 1)[:, None]
    M2 = np.asarray((A @ G).todense()) / np.maximum(数, 1)[:, None]

    格子 = cdist(位置, 位置)
    割当 = 初
    for 回 in range(回数):
        H = np.exp(-(格子 ** 2) / (2 * 予定[回] ** 2))
        割当 = 振り分ける(Z, G, 本数, M1, M2, w1, w2)
        A = sp.csr_matrix((np.ones(n), (割当, np.arange(n))), shape=(ます数, n))
        数 = np.asarray(A.sum(axis=1)).ravel()
        重 = H @ 数
        M1 = (H @ (A @ Z)) / 重[:, None]
        M2 = (H @ np.asarray((A @ G).todense())) / 重[:, None]
        del H
        if 知らせる and (回 % 10 == 0 or 回 == 回数 - 1):
            print(f"    回{回 + 1:3d}/{回数}  半径 {予定[回]:6.2f}  "
                  f"使ったます {int((数 > 0).sum()):5d}/{ます数}  {time.time() - 始時:6.1f}秒",
                  flush=True)
    return 地図(割当, M1, M2, 位置, 行数, 列数, time.time() - 始時)


# ───────────────────── 測る ─────────────────────

def 壁(M1, M2, w1, w2, 組) -> np.ndarray:
    """隣りあうますの見本どうしのちがい（学習に使った距離と同じ形）。"""
    a, b = 組[:, 0], 組[:, 1]
    e1 = np.sqrt(((M1[a] - M1[b]) ** 2).sum(1))
    mn = np.minimum(M2[a], M2[b]).sum(1)
    mx = np.maximum(M2[a], M2[b]).sum(1)
    e2 = 1.0 - mn / np.maximum(mx, 1e-12)
    if w1 > 0 and w2 > 0:
        return w1 * (e1 / e1.mean()) + w2 * (e2 / e2.mean())
    return e1 / e1.mean() if w2 == 0 else e2 / e2.mean()


def U高さ(ます数: int, 組: np.ndarray, 壁値: np.ndarray, 平均で: bool = True) -> np.ndarray:
    """U-height。Ultsch (2003) の定義は**隣ぜんぶとの距離の和**。

    本研究は端のますの隣が少ないので、既定では**平均**にして端と中央を比べられるようにする。
    """
    和 = np.zeros(ます数)
    数 = np.zeros(ます数)
    np.add.at(和, 組[:, 0], 壁値)
    np.add.at(和, 組[:, 1], 壁値)
    np.add.at(数, 組[:, 0], 1)
    np.add.at(数, 組[:, 1], 1)
    return 和 / np.maximum(数, 1) if 平均で else 和


def 誤差(Z, G, g: 地図, w1, w2) -> dict:
    """量子化誤差と地形の誤差。ます目の数が変わっても意味が変わらない単位。"""
    n = Z.shape[0]
    本数 = np.asarray(G.sum(axis=1)).ravel().astype(float)
    基1, 基2 = 平均を出す(Z, G, 本数, g.M1, g.M2, w1, w2)
    gd = cdist(g.位置, g.位置)
    和1 = 和2 = 0.0
    はずれ = 0
    for 始 in range(0, n, かたまり):
        終 = min(始 + かたまり, n)
        d1 = S.距離_数値(Z[始:終], g.M1) if w1 > 0 else None
        d2 = S.距離_ジャッカード(G[始:終], 本数[始:終], g.M2) if w2 > 0 else None
        合 = (w1 * (d1 / 基1) + w2 * (d2 / 基2)) if (w1 > 0 and w2 > 0) else \
             (d1 / 基1 if w2 == 0 else d2 / 基2)
        o = np.argpartition(合, 1, axis=1)[:, :2]
        入 = np.take_along_axis(合, o, axis=1)
        逆 = 入[:, 0] > 入[:, 1]
        o[逆] = o[逆][:, ::-1]
        一, 二 = o[:, 0], o[:, 1]
        はずれ += int((gd[一, 二] > 1.01).sum())
        和1 += float(np.sqrt(((Z[始:終] - g.M1[一]) ** 2).sum(1)).sum())
        Gc = np.asarray(G[始:終].todense(), dtype=np.float32)
        mn = np.minimum(Gc, g.M2[一]).sum(1)
        mx = np.maximum(Gc, g.M2[一]).sum(1)
        和2 += float((1.0 - mn / np.maximum(mx, 1e-12)).sum())
        del 合, d1, d2, Gc, o
    return {"量子化誤差（数値）": round(和1 / n, 4),
            "量子化誤差（ジャンル）": round(和2 / n, 4),
            "地形の誤差": round(はずれ / n, 4)}


# ───────────────────── 図 ─────────────────────

def U図(ax, g: 地図, 組, 壁値, U, 見せた数=None, 題="") -> None:
    """U-Matrix。ますの六角＝U高さ、ますとますの間の小六角＝その2ますの間の壁。

    Ultsch (2003)：濃い（高い）＝山脈＝かたまりの境目、薄い（低い）＝谷＝かたまりの中心。
    """
    ax.set_aspect("equal")
    最 = max(U.max(), 壁値.max()) or 1.0
    cmap = plt.get_cmap("Greys")
    半 = 0.56 if g.列数 <= 30 else 0.58
    小 = 0.26 if g.列数 <= 30 else 0.30

    形 = [RegularPolygon((x, y), numVertices=6, radius=半, orientation=0)
          for x, y in g.位置]
    色 = [cmap(v / 最) for v in U]
    for t, (a, b) in enumerate(組):
        x = (g.位置[a, 0] + g.位置[b, 0]) / 2
        y = (g.位置[a, 1] + g.位置[b, 1]) / 2
        形.append(RegularPolygon((x, y), numVertices=6, radius=小, orientation=0))
        色.append(cmap(壁値[t] / 最))
    ax.add_collection(PatchCollection(形, facecolors=色, edgecolors="none"))

    if 見せた数 is not None:
        あり = 見せた数 > 0
        ax.scatter(g.位置[あり, 0], g.位置[あり, 1],
                   s=6 + 26 * 見せた数[あり] / max(見せた数.max(), 1),
                   c="#e2231a", linewidths=0, alpha=0.85, zorder=5)

    ax.set_xlim(g.位置[:, 0].min() - 1, g.位置[:, 0].max() + 1)
    ax.set_ylim(g.位置[:, 1].min() - 1, g.位置[:, 1].max() + 1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(題, fontsize=12)


# ───────────────────── main ─────────────────────

やり方 = [("4つの数値だけ（100-0）", 1.0, 0.0),
          ("ジャッカード 50-50", 0.5, 0.5),
          ("ジャンルだけ（0-100）", 0.0, 1.0)]

試すます目 = [(15, 15), (20, 20), (30, 30), (40, 40), (50, 50), (50, 82)]


def main() -> None:
    出し先.mkdir(parents=True, exist_ok=True)
    m = k.材料を作る()
    Z, G, ids = m["Z"], m["G"], m["ids"]
    番号 = {s: i for i, s in enumerate(ids)}
    D = k.参加者の記録()
    見せた = sorted({番号[s] for r in D.組("見せた曲").itertuples() for s in r.songs if s in 番号})
    N = len(ids)

    # ─── A　ます目の数をやり直す（半径を直してから） ───
    print("[A] ます目の数（近傍の半径を地図の大きさに合わせて測り直す）", flush=True)
    行A = []
    for 行数, 列数 in 試すます目:
        g = 学習(Z, G, 0.5, 0.5, 行数, 列数)
        組 = 隣の組(g.位置)
        壁値 = 壁(g.M1, g.M2, 0.5, 0.5, 組)
        数 = np.bincount(g.割当, minlength=行数 * 列数).astype(float)
        使 = 数 > 0
        p = 数[使] / 数.sum()
        読 = 読める度合い(g, D, Z, G, 番号)
        行A.append({"ます目": f"{行数}×{列数}", "ます数": 行数 * 列数,
                    "1ますの曲数（平均）": round(N / (行数 * 列数), 1),
                    "空きます": int((~使).sum()), "実質ます数": round(float(1 / (p ** 2).sum()), 1),
                    **誤差(Z, G, g, 0.5, 0.5),
                    "壁のばらつき（変動係数）": round(float(壁値.std() / 壁値.mean()), 4),
                    **読, "秒": round(g.秒, 1)})
        print("   ", {kk: vv for kk, vv in 行A[-1].items()
                      if kk in ("ます目", "量子化誤差（数値）", "地形の誤差",
                                "狭まり（4つの数値と）", "壁のばらつき（変動係数）", "秒")}, flush=True)
        pd.DataFrame(行A).to_csv(出し先 / "ます目の数_半径を直して.csv",
                                 index=False, encoding="utf-8-sig")

    # ─── B　本番の ESOM（50×82＝4,100）と U-Matrix ───
    print(f"\n[B] ESOM {本番の行}×{本番の列}＝{本番の行 * 本番の列}ます", flush=True)
    fig, axes = plt.subplots(len(やり方), 1, figsize=(19, 11.5 * len(やり方) / 2.1))
    行B = []
    for i, (名札, w1, w2) in enumerate(やり方):
        print(f"  {名札}", flush=True)
        g = 学習(Z, G, w1, w2, 本番の行, 本番の列, 知らせる=True)
        組 = 隣の組(g.位置)
        壁値 = 壁(g.M1, g.M2, w1, w2, 組)
        U = U高さ(本番の行 * 本番の列, 組, 壁値)
        数 = np.bincount(g.割当, minlength=本番の行 * 本番の列).astype(float)
        見 = np.bincount(g.割当[見せた], minlength=本番の行 * 本番の列).astype(float)
        e = 誤差(Z, G, g, w1, w2)
        使 = 数 > 0
        p = 数[使] / 数.sum()
        行B.append({"やり方": 名札, "ます目": f"{本番の行}×{本番の列}", "ます数": 本番の行 * 本番の列,
                    "空きます": int((~使).sum()), "実質ます数": round(float(1 / (p ** 2).sum()), 1),
                    "1ますの曲数（中央）": float(np.median(数[使])),
                    "1ますの曲数（最多）": int(数.max()), **e,
                    "壁のばらつき（変動係数）": round(float(壁値.std() / 壁値.mean()), 4),
                    "いちばん高い壁は平均の何倍": round(float(壁値.max() / 壁値.mean()), 2),
                    "AIが見せた曲が入ったます": int((見 > 0).sum()),
                    **読める度合い(g, D, Z, G, 番号), "秒": round(g.秒, 1)})
        U図(axes[i], g, 組, 壁値, U, 見,
            f"{名札}　濃い＝山脈（かたまりの境目）／薄い＝谷（かたまりの中心）／"
            f"赤い点＝AIが見せた1,433曲が入ったます")
        np.save(出し先 / f"ESOM_割当_{i}.npy", g.割当)
        pd.DataFrame(行B).to_csv(出し先 / "ESOM_4100ます.csv", index=False, encoding="utf-8-sig")
        print("   ", 行B[-1], flush=True)
    fig.suptitle(f"図1　ESOM の U-Matrix（{本番の行}×{本番の列}＝{本番の行 * 本番の列}ます、六角、長方形）\n"
                 f"ます目の数は Ultsch & Herrmann (2005) の基準「4,000以上」と、"
                 f"同論文が実験に使った {本番の行}×{本番の列} に合わせた", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(出し先 / "図1_ESOMのUマトリクス.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\n→ {出し先}", flush=True)


def 読める度合い(g: 地図, D, Z, G, 番号) -> dict:
    """`手法_SOM_作り直し.読めるか` と同じ中身を、長方形のます目でも使えるようにしたもの。"""
    from scipy.spatial.distance import pdist
    from scipy.stats import pearsonr
    P = g.位置[g.割当]
    組 = D.組("最後の8曲")
    手 = {(r.participant_id, r.task): [番号[s] for s in r.songs if s in 番号]
          for r in 組.itertuples()}
    S行, 動行 = [], []
    for r in 組.itertuples():
        i = [番号[s] for s in r.songs if s in 番号]
        if len(i) < 2:
            continue
        B = np.asarray(G[i].todense(), dtype=bool)
        S行.append({"数値": k.広がり_ユークリッド(Z[i]), "ジャンル": k.広がり_ジャッカード(B),
                    "ます": k.広がり_ユークリッド(P[i]), "同じます": float((pdist(P[i]) == 0).mean())})
    for p in D.参加者.itertuples():
        x, y = 手.get((p.participant_id, "task1")), 手.get((p.participant_id, "task2"))
        if not x or not y:
            continue
        Ba = np.asarray(G[x].todense(), dtype=float).mean(axis=0)
        Bb = np.asarray(G[y].todense(), dtype=float).mean(axis=0)
        動行.append({"数値": k.移動(Z[x], Z[y]),
                     "ジャンル": float(np.linalg.norm(Bb - Ba)), "ます": k.移動(P[x], P[y])})
    Sd, 動 = pd.DataFrame(S行), pd.DataFrame(動行)
    return {"狭まり（4つの数値と）": round(float(pearsonr(Sd.数値, Sd.ます)[0]), 4),
            "狭まり（ジャンルと）": round(float(pearsonr(Sd.ジャンル, Sd.ます)[0]), 4),
            "移動（4つの数値と）": round(float(pearsonr(動.数値, 動.ます)[0]), 4),
            "移動（ジャンルと）": round(float(pearsonr(動.ジャンル, 動.ます)[0]), 4),
            "8曲が同じますに入った割合": round(float(Sd.同じます.mean()), 4)}


if __name__ == "__main__":
    main()
