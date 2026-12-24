"""手法4のやり直し — 4つの数値と853ジャンルを、**本当のジャッカードで**同時に1枚の地図に載せる。

**なぜ作り直すのか**（`手法ごとのレポート/04_supersom.md` 4-1）
  R の `kohonen` の `tanimoto` は名前と違い **ハミング距離÷853** だった。
  そのため「ジャンルが重なるか」ではなく「2曲が合わせていくつジャンルを持つか」を測っていた。
  `kohonen` には距離の式を差し込む口がないので、**SOM 自体を書き直す。**

**なぜ SOM なら望みがあるのか**（UMAP・コレスポンデンス分析が失敗したのに）
  曲どうしのジャッカード距離は **87.3% の組がちょうど 1.0**（まったく重ならない）で、
  曲どうしの距離を材料にする手法（UMAP）は、この時点で詰んでいる。
  **SOM が測るのは「曲 ↔ ますの見本」の距離で、曲どうしの距離ではない。**
  ますの見本は数百曲の平均なので 853 個の成分が薄く埋まっており、
  **「このますの曲たちは、私のジャンルをどれくらい持っているか」を測れる。**
  これが SOM を作り直す値打ちである。

**使う距離**
  層1（4つの数値）  ユークリッド距離の2乗（kohonen の `sumofsquares` と同じ）
  層2（853ジャンル） **一般化ジャッカード距離（Ruzicka）** d = 1 − Σmin(x,m) / Σmax(x,m)
                     x が0/1、m が0〜1 のとき、x が0/1どうしなら**ふつうのジャッカード距離に一致する。**
                     疎行列の掛け算1回（S = G·Mᵀ）で全曲ぶん計算できる:
                       Σmin = S,  Σmax = ‖m‖₁ + （その曲のジャンル数） − S
  対照として層2に **ハミング÷853**（kohonen の `tanimoto` と同じ式）も走らせ、
  「距離の式だけが原因だったのか」を切り分ける。

**ほかの設定は 04_supersom.md と同じにそろえる**（比べられるように）
  ます目 15×15＝225（六角）／くり返し 20回／種 42／層ごとに平均で割る／重み 50-50・80-20・20-80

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
from matplotlib.collections import RegularPolyCollection
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr
from sklearn.metrics import adjusted_rand_score

import 手法_共通 as k

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

出し先 = k.HERE / "結果/手法_SOM_作り直し"
辺 = 15
回数 = 20
半径はじめ, 半径おわり = 5.0, 0.7


# ─────────────────────────── ます目 ───────────────────────────

def ます目(辺: int) -> np.ndarray:
    """15×15 の六角の格子の、ますの位置（225×2）。"""
    行, 列 = np.divmod(np.arange(辺 * 辺), 辺)
    return np.column_stack([列 + 0.5 * (行 % 2), 行 * np.sqrt(3) / 2]).astype(float)


def 近さ(位置: np.ndarray, 半径: float) -> np.ndarray:
    """ますどうしの近さ（ガウス）。225×225。"""
    d = np.sqrt(((位置[:, None, :] - 位置[None, :, :]) ** 2).sum(-1))
    return np.exp(-(d ** 2) / (2 * 半径 ** 2))


# ─────────────────────────── 距離 ───────────────────────────

def 距離_数値(Z: np.ndarray, M1: np.ndarray) -> np.ndarray:
    """ユークリッド距離の2乗。n×225。"""
    return ((Z ** 2).sum(1)[:, None] - 2 * (Z @ M1.T) + (M1 ** 2).sum(1)[None, :]).astype(np.float32)


def 距離_ジャッカード(G, 本数: np.ndarray, M2: np.ndarray) -> np.ndarray:
    """一般化ジャッカード距離 1 − Σmin/Σmax。x が0/1なのでこの形で厳密に計算できる。"""
    S = (G @ M2.T).astype(np.float32)                       # Σmin(x, m)
    和 = M2.sum(1).astype(np.float32)[None, :] + 本数.astype(np.float32)[:, None] - S  # Σmax(x, m)
    return (1.0 - S / np.maximum(和, 1e-12)).astype(np.float32)


def 距離_ハミング(G, 本数: np.ndarray, M2: np.ndarray) -> np.ndarray:
    """ハミング距離÷853。kohonen の `tanimoto` と同じ式（対照用）。"""
    S = (G @ M2.T).astype(np.float32)
    p = M2.shape[1]
    return ((本数.astype(np.float32)[:, None] + M2.sum(1).astype(np.float32)[None, :] - 2 * S) / p).astype(np.float32)


# ─────────────────────────── SOM 本体 ───────────────────────────

@dataclass
class 地図:
    割当: np.ndarray
    M1: np.ndarray
    M2: np.ndarray
    位置: np.ndarray
    秒: float


def 学習(Z: np.ndarray, G, w1: float, w2: float, 距離2, 種: int = k.種) -> 地図:
    """バッチ SOM。層ごとに距離の平均で割ってから重みを掛ける。"""
    始 = time.time()
    n = Z.shape[0]
    位置 = ます目(辺)
    ます数 = 辺 * 辺
    本数 = np.asarray(G.sum(axis=1)).ravel().astype(float)
    rng = np.random.default_rng(種)

    # はじめの見本：曲を無作為に225組に分けて、その平均をとる（見本が薄く埋まった形から始める）
    初 = rng.integers(0, ます数, size=n)
    A = sp.csr_matrix((np.ones(n), (初, np.arange(n))), shape=(ます数, n))
    数 = np.asarray(A.sum(axis=1)).ravel()
    M1 = (A @ Z) / 数[:, None]
    M2 = np.asarray((A @ G).todense()) / 数[:, None]

    割当 = 初
    for 回 in range(回数):
        半径 = 半径はじめ + (半径おわり - 半径はじめ) * 回 / max(回数 - 1, 1)
        H = 近さ(位置, 半径)
        d1 = 距離_数値(Z, M1) if w1 > 0 else None
        d2 = 距離2(G, 本数, M2) if w2 > 0 else None
        if d1 is None:
            合 = d2 / d2.mean()
        elif d2 is None:
            合 = d1 / d1.mean()
        else:
            合 = w1 * (d1 / d1.mean()) + w2 * (d2 / d2.mean())
        割当 = np.asarray(合.argmin(axis=1)).ravel()
        del 合, d1, d2
        A = sp.csr_matrix((np.ones(n), (割当, np.arange(n))), shape=(ます数, n))
        数 = np.asarray(A.sum(axis=1)).ravel()
        重 = H @ 数
        M1 = (H @ (A @ Z)) / 重[:, None]
        M2 = (H @ np.asarray((A @ G).todense())) / 重[:, None]
    return 地図(割当, M1, M2, 位置, time.time() - 始)


# ─────────────────────────── 測る ───────────────────────────

def ますの中身(割当: np.ndarray, G, 名) -> dict:
    n = len(割当)
    A = sp.csr_matrix((np.ones(n), (割当, np.arange(n))), shape=(辺 * 辺, n))
    数 = np.asarray(A.sum(axis=1)).ravel()
    C = np.asarray((A @ G).todense())
    使 = 数 > 0
    多 = C.argmax(1)
    占 = C.max(1)[使] / 数[使]
    return {"使ったます": int(使.sum()),
            "1ますの曲数（中央）": float(np.median(数[使])),
            "1ますの曲数（最多）": int(数.max()),
            "1ますの曲数（最少）": int(数[使].min()),
            "いちばん多いジャンルの種類": int(len(set(多[使].tolist()))),
            "rock か pop のます": int(sum(名[i] in ("rock", "pop") for i in 多[使])),
            "1ますの最多ジャンルが占める割合": round(float(占.mean()), 4)}


def 読めるか(割当: np.ndarray, 位置, D, Z, G, 番号) -> dict:
    P = 位置[割当]
    組 = D.組("最後の8曲")
    手 = {(r.participant_id, r.task): [番号[s] for s in r.songs if s in 番号] for r in 組.itertuples()}
    S行, 動行 = [], []
    for r in 組.itertuples():
        i = [番号[s] for s in r.songs if s in 番号]
        if len(i) < 2:
            continue
        B = np.asarray(G[i].todense(), dtype=bool)
        S行.append({"広がり_4つの数値": k.広がり_ユークリッド(Z[i]),
                    "広がり_ジャンル": k.広がり_ジャッカード(B),
                    "広がり_ますの上": k.広がり_ユークリッド(P[i]),
                    "同じます": float((pdist(P[i]) == 0).mean())})
    for p in D.参加者.itertuples():
        x, y = 手.get((p.participant_id, "task1")), 手.get((p.participant_id, "task2"))
        if not x or not y:
            continue
        Ba = np.asarray(G[x].todense(), dtype=float).mean(axis=0)
        Bb = np.asarray(G[y].todense(), dtype=float).mean(axis=0)
        動行.append({"移動_4つの数値": k.移動(Z[x], Z[y]),
                     "移動_ジャンルの空間": float(np.linalg.norm(Bb - Ba)),   # 03・04 と同じ定義
                     "移動_ますの上": k.移動(P[x], P[y])})
    S, 動 = pd.DataFrame(S行), pd.DataFrame(動行)
    return {"狭まりの相関（4つの数値と）": round(float(pearsonr(S.広がり_4つの数値, S.広がり_ますの上)[0]), 4),
            "狭まりの相関（ジャンルと）": round(float(pearsonr(S.広がり_ジャンル, S.広がり_ますの上)[0]), 4),
            "移動の相関（4つの数値と）": round(float(pearsonr(動.移動_4つの数値, 動.移動_ますの上)[0]), 4),
            "移動の相関（ジャンルと）": round(float(pearsonr(動.移動_ジャンルの空間, 動.移動_ますの上)[0]), 4),
            "8曲が同じますに入った組の割合": round(float(S.同じます.mean()), 4),
            "組": len(S), "人": len(動)}


def 地形(g: 地図, Z, G, w1, w2, 距離2, 標本: int = 20000) -> dict:
    """地図として素直か。
      となりはずれ率  いちばん近いますと2番目に近いますが隣どうしでない曲の割合（低いほど良い）
      格子と見本の相関 ますの格子の上の距離と、見本どうしの距離の相関（高いほど「遠い＝ちがう」が成り立つ）
    """
    本数 = np.asarray(G.sum(axis=1)).ravel().astype(float)
    rng = np.random.default_rng(k.種)
    s = rng.choice(Z.shape[0], min(標本, Z.shape[0]), replace=False)
    gd = np.sqrt(((g.位置[:, None, :] - g.位置[None, :, :]) ** 2).sum(-1))
    d1 = 距離_数値(Z[s], g.M1)
    d2 = 距離2(G[s], 本数[s], g.M2)
    合 = (w1 * (d1 / d1.mean()) + w2 * (d2 / d2.mean())) if w1 > 0 and w2 > 0 else \
         (d1 / d1.mean() if w2 == 0 else d2 / d2.mean())
    o = np.argsort(合, axis=1)[:, :2]
    e1 = ((g.M1[:, None, :] - g.M1[None, :, :]) ** 2).sum(-1)
    mn = np.minimum(g.M2[:, None, :], g.M2[None, :, :]).sum(-1)
    mx = np.maximum(g.M2[:, None, :], g.M2[None, :, :]).sum(-1)
    e2 = 1 - mn / np.maximum(mx, 1e-12)
    E = (w1 * (e1 / e1.mean()) + w2 * (e2 / e2.mean())) if w1 > 0 and w2 > 0 else \
        (e1 / e1.mean() if w2 == 0 else e2 / e2.mean())
    iu = np.triu_indices(辺 * 辺, 1)
    return {"となりはずれ率": round(float((gd[o[:, 0], o[:, 1]] > 1.01).mean()), 4),
            "格子の距離と見本の距離の相関": round(float(pearsonr(gd[iu], E[iu])[0]), 3)}


def 見本と位置の相関(M1: np.ndarray, 位置: np.ndarray) -> dict:
    out = {}
    for j, 列 in enumerate(k.数値の列):
        out[f"{列}×横"] = round(float(pearsonr(M1[:, j], 位置[:, 0])[0]), 3)
        out[f"{列}×縦"] = round(float(pearsonr(M1[:, j], 位置[:, 1])[0]), 3)
    return out


# ─────────────────────────── 図 ───────────────────────────

def 六角(ax, 位置, 値, cmap="Greys", 題="", vmax=None):
    ax.set_aspect("equal")
    ax.scatter(位置[:, 0], 位置[:, 1], c=値, cmap=cmap, s=78, marker="h",
               vmin=0, vmax=vmax if vmax is not None else (値.max() or 1), linewidths=0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(題, fontsize=10)


# ─────────────────────────── main ───────────────────────────

試す = [("ジャンルだけ（0-100）", 0.0, 1.0, "ジャッカード"),
        ("ジャッカード 20-80", 0.2, 0.8, "ジャッカード"),
        ("ジャッカード 50-50", 0.5, 0.5, "ジャッカード"),
        ("ジャッカード 80-20", 0.8, 0.2, "ジャッカード"),
        ("ハミング 20-80（kohonenの式）", 0.2, 0.8, "ハミング"),
        ("ハミング 50-50（kohonenの式）", 0.5, 0.5, "ハミング"),
        ("4つの数値だけ（100-0）", 1.0, 0.0, "ジャッカード")]
距離の表 = {"ジャッカード": 距離_ジャッカード, "ハミング": 距離_ハミング}


def main() -> None:
    出し先.mkdir(parents=True, exist_ok=True)
    m = k.材料を作る()
    Z, G, ids, 名 = m["Z"], m["G"], m["ids"], list(m["ジャンル名"])
    番号 = {s: i for i, s in enumerate(ids)}
    D = k.参加者の記録()
    見せた = sorted({番号[s] for r in D.組("見せた曲").itertuples() for s in r.songs if s in 番号})

    地図たち, 行 = {}, []
    for 名札, w1, w2, 式 in 試す:
        g = 学習(Z, G, w1, w2, 距離の表[式])
        地図たち[名札] = g
        r = {"やり方": 名札, "秒": round(g.秒, 1)}
        r.update(ますの中身(g.割当, G, 名))
        r.update(読めるか(g.割当, g.位置, D, Z, G, 番号))
        r.update(地形(g, Z, G, w1, w2, 距離の表[式]))
        行.append(r)
        print(f"{名札:28s} {g.秒:5.1f}秒  ジャンル種類 {r['いちばん多いジャンルの種類']:3d}  "
              f"狭まり（ジャンル）{r['狭まりの相関（ジャンルと）']:+.3f}  "
              f"狭まり（4数値）{r['狭まりの相関（4つの数値と）']:+.3f}  "
              f"移動（ジャンル）{r['移動の相関（ジャンルと）']:+.3f}")
    表 = pd.DataFrame(行)
    表.to_csv(出し先 / "やり方ごとのまとめ.csv", index=False, encoding="utf-8-sig")

    # 見本と位置の相関（地図が何で並んでいるか）
    pd.DataFrame([{"やり方": 名札, **見本と位置の相関(地図たち[名札].M1, 地図たち[名札].位置)}
                  for 名札, *_ in 試す]).to_csv(出し先 / "地図が何で並んでいるか.csv",
                                                index=False, encoding="utf-8-sig")

    # 重み・距離を変えると地図がどれだけ変わるか
    名前 = [t[0] for t in 試す]
    pd.DataFrame([{"くらべる": f"{a} と {b}",
                   "ますの分け方の一致（調整ランド指数）":
                       round(float(adjusted_rand_score(地図たち[a].割当, 地図たち[b].割当)), 4)}
                  for i, a in enumerate(名前) for b in 名前[i + 1:]]
                 ).to_csv(出し先 / "やり方の比べ.csv", index=False, encoding="utf-8-sig")

    # ─── 図1　やり方ごとの地図 ───
    fig, axes = plt.subplots(2, len(試す), figsize=(3.0 * len(試す), 6.4))
    for j, (名札, *_) in enumerate(試す):
        g = 地図たち[名札]
        数 = np.bincount(g.割当, minlength=辺 * 辺).astype(float)
        見 = np.bincount(g.割当[見せた], minlength=辺 * 辺).astype(float)
        六角(axes[0, j], g.位置, np.log10(数 + 1), "Greys", f"{名札}\n全109,269曲（対数）")
        六角(axes[1, j], g.位置, 見, "Reds", "AIが見せた1,433曲")
    fig.suptitle("図1　やり方ごとの地図（上＝全曲の密度、下＝AIが見せた曲）", fontsize=13)
    fig.tight_layout(); fig.savefig(出し先 / "図1_やり方ごとの地図.png", dpi=150); plt.close(fig)

    # ─── 図2　地図が何で並んでいるか（4つの数値の見本） ───
    見る = ["ジャンルだけ（0-100）", "ジャッカード 20-80", "4つの数値だけ（100-0）"]
    fig, axes = plt.subplots(len(見る), 4, figsize=(12, 3.1 * len(見る)))
    for i, 名札 in enumerate(見る):
        g = 地図たち[名札]
        for j, 列 in enumerate(k.数値の列):
            v = g.M1[:, j]
            ax = axes[i, j]; ax.set_aspect("equal")
            ax.scatter(g.位置[:, 0], g.位置[:, 1], c=v, cmap="viridis", s=70, marker="h", linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{名札}／{列}" if i == 0 or True else "", fontsize=9)
    fig.suptitle("図2　ますの見本（4つの数値）— 地図が何で並んでいるか", fontsize=13)
    fig.tight_layout(); fig.savefig(出し先 / "図2_地図が何で並んでいるか.png", dpi=150); plt.close(fig)

    # ─── 図3　ジャンルの地図になっているか ───
    fig, axes = plt.subplots(1, len(試す), figsize=(3.0 * len(試す), 3.6))
    for j, (名札, *_) in enumerate(試す):
        g = 地図たち[名札]
        n = len(g.割当)
        A = sp.csr_matrix((np.ones(n), (g.割当, np.arange(n))), shape=(辺 * 辺, n))
        数 = np.asarray(A.sum(axis=1)).ravel()
        C = np.asarray((A @ G).todense())
        占 = np.where(数 > 0, C.max(1) / np.maximum(数, 1), 0.0)
        六角(axes[j], g.位置, 占, "YlGnBu", f"{名札}\n最多ジャンルの割合", vmax=1.0)
    fig.suptitle("図3　1ますの中で「いちばん多いジャンル」が占める割合（濃いほどジャンルがそろっている）", fontsize=13)
    fig.tight_layout(); fig.savefig(出し先 / "図3_ジャンルがそろっているか.png", dpi=150); plt.close(fig)

    # ─── 図4　「両方を1枚に」の代金 ───
    並び = ["4つの数値だけ（100-0）", "ジャッカード 80-20", "ジャッカード 50-50",
            "ジャッカード 20-80", "ジャンルだけ（0-100）"]
    重み = [0, 20, 50, 80, 100]          # ジャンルに載せた重み（%）
    T = 表.set_index("やり方")
    数 = [T.loc[名, "狭まりの相関（4つの数値と）"] for 名 in 並び]
    ジ = [T.loc[名, "狭まりの相関（ジャンルと）"] for 名 in 並び]
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.plot(重み, 数, "o-", color="#3b6fb6", lw=2.4, ms=9, label="4つの数値の狭まりが読める度合い")
    ax.plot(重み, ジ, "s-", color="#d9762b", lw=2.4, ms=9, label="ジャンルの狭まりが読める度合い")
    ax.axhline(0.912, color="#3b6fb6", ls="--", lw=1.4)
    ax.axhline(0.709, color="#d9762b", ls="--", lw=1.4)
    ax.text(101, 0.912, "  PCA（4つの数値だけの地図）0.912", color="#3b6fb6", va="center", fontsize=10)
    ax.text(101, 0.709, "  コレスポンデンス分析（ジャンルだけの地図）0.709", color="#d9762b", va="center", fontsize=10)
    ax.annotate("1枚にまとめると\nここまで落ちる", xy=(80, 0.533), xytext=(52, 0.80),
                color="#3b6fb6", fontsize=11, ha="center",
                arrowprops=dict(arrowstyle="->", color="#3b6fb6", lw=1.4))
    ax.annotate("ここまでしか\n上がらない", xy=(80, 0.466), xytext=(46, 0.26),
                color="#d9762b", fontsize=11, ha="center",
                arrowprops=dict(arrowstyle="->", color="#d9762b", lw=1.4))
    ax.axvspan(72, 88, color="#888", alpha=0.10)
    ax.text(80, 0.045, "両方がいちばん\nつり合うところ", ha="center", fontsize=10, color="#444")
    ax.set_xticks(重み); ax.set_xticklabels([f"{w}%" for w in 重み])
    ax.set_xlabel("1枚の地図のうち、ジャンルにどれだけ重みを載せたか", fontsize=11)
    ax.set_ylabel("読める度合い（1.0 でぴったり、0 で当てにならない）", fontsize=11)
    ax.set_ylim(0, 1.0); ax.set_xlim(-6, 106)
    ax.grid(alpha=0.25); ax.legend(loc="center left", fontsize=10)
    ax.set_title("図4　「4つの数値とジャンルを1枚の地図に」の代金\n"
                 "どちらかを上げると、もう一方が下がる。専用の地図（点線）には届かない", fontsize=12.5)
    fig.tight_layout(); fig.savefig(出し先 / "図4_1枚にまとめる代金.png", dpi=150,
                                    bbox_inches="tight"); plt.close(fig)

    # ─── 図5　ジャンルだけのSOMの地図（ますにジャンルの名前を書く） ───
    g = 地図たち["ジャンルだけ（0-100）"]
    n = len(g.割当)
    A = sp.csr_matrix((np.ones(n), (g.割当, np.arange(n))), shape=(辺 * 辺, n))
    数 = np.asarray(A.sum(axis=1)).ravel()
    C = np.asarray((A @ G).todense())
    多 = C.argmax(1)
    占 = np.where(数 > 0, C.max(1) / np.maximum(数, 1), 0.0)
    見 = np.bincount(g.割当[見せた], minlength=辺 * 辺).astype(float)

    def 折る(s: str) -> tuple[str, float]:
        """長いジャンル名は2行に折る。返り値は (表示する字, 文字の大きさ)。"""
        if len(s) <= 10:
            return s, 7.2
        語 = s.split(" ")
        if len(語) >= 2:
            半 = len(s) // 2
            切, 幅 = 1, 10 ** 9
            for i in range(1, len(語)):
                差 = abs(len(" ".join(語[:i])) - 半)
                if 差 < 幅:
                    切, 幅 = i, 差
            return " ".join(語[:切]) + "\n" + " ".join(語[切:]), 6.3
        return s, 5.2 if len(s) > 14 else 6.0

    def ジャンルの地図を描く(ax, gg, 数x, 多x, 塗, 数字, 名, cmap, 題):
        ax.set_aspect("equal")
        v = 塗.max() or 1
        for i in range(辺 * 辺):
            x, y = gg.位置[i]
            if 数x[i] == 0:
                ax.scatter([x], [y], s=1750, marker="h", color="#f4f4f4", linewidths=0)
                continue
            col = plt.get_cmap(cmap)(塗[i] / v)
            ax.scatter([x], [y], s=1750, marker="h", color=col, linewidths=0)
            明 = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
            字, 大きさ = 折る(名[多x[i]])
            ax.text(x, y + 0.13, 字, ha="center", va="center", fontsize=大きさ, linespacing=0.95,
                    color="white" if 明 < 0.55 else "#111")
            ax.text(x, y - 0.21, f"{int(数字[i]):,}", ha="center", va="center", fontsize=5.6,
                    color="#eee" if 明 < 0.55 else "#555")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(題, fontsize=13)

    fig, axes = plt.subplots(1, 2, figsize=(30, 15))
    for ax, (塗, 数字, cmap, 題) in zip(axes, [
            (占, 数, "YlGnBu", "ますの色＝そのますの曲が同じジャンルを持つ割合（濃いほどそろっている）\n"
                               "下の数字＝そのますに入った曲数"),
            (見, 見, "Reds", "ますの色＝AIが見せた1,433曲のうち、そのますに入った数\n"
                             "下の数字＝そのますに入った「見せた曲」の数")]):
        ジャンルの地図を描く(ax, g, 数, 多, 塗, 数字, 名, cmap, 題)
    fig.suptitle("図5　ジャンルだけのSOMの地図（15×15＝225ます）\n"
                 "ますの字＝そのますでいちばん多いジャンル／下の数字＝そのますに入った曲数。"
                 "白いますは曲が1曲も入らなかったます", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(出し先 / "図5_ジャンルだけのSOMの地図.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ますごとの中身を表にも出す
    行5 = []
    for i in range(辺 * 辺):
        if 数[i] == 0:
            continue
        o = np.argsort(C[i])[::-1][:3]
        行5.append({"ます": i, "横": round(float(g.位置[i, 0]), 2), "縦": round(float(g.位置[i, 1]), 2),
                    "曲数": int(数[i]), "AIが見せた曲": int(見[i]),
                    "いちばん多いジャンル": 名[多[i]],
                    "その割合": round(float(占[i]), 3),
                    "2番目": 名[o[1]] if C[i][o[1]] > 0 else "",
                    "3番目": 名[o[2]] if C[i][o[2]] > 0 else ""})
    pd.DataFrame(行5).to_csv(出し先 / "ジャンルだけのSOM_ますの中身.csv",
                             index=False, encoding="utf-8-sig")

    # ─── 図6　1:1（50-50）の地図 — ジャンルの名前と、4つの数値を並べて見る ───
    g6 = 地図たち["ジャッカード 50-50"]
    A6 = sp.csr_matrix((np.ones(n), (g6.割当, np.arange(n))), shape=(辺 * 辺, n))
    数6 = np.asarray(A6.sum(axis=1)).ravel()
    C6 = np.asarray((A6 @ G).todense())
    多6 = C6.argmax(1)
    占6 = np.where(数6 > 0, C6.max(1) / np.maximum(数6, 1), 0.0)
    見6 = np.bincount(g6.割当[見せた], minlength=辺 * 辺).astype(float)

    fig = plt.figure(figsize=(30, 21))
    gs = fig.add_gridspec(2, 4, height_ratios=[2.25, 1.0], hspace=0.08, wspace=0.06)
    for 列, (塗, 数字, cmap, 題) in enumerate([
            (占6, 数6, "YlGnBu", "ますの字＝そのますでいちばん多いジャンル／色＝そのジャンルが占める割合\n"
                                 "下の数字＝そのますに入った曲数"),
            (見6, 見6, "Reds", "ますの色＝AIが見せた1,433曲のうち、そのますに入った数\n"
                               "下の数字＝そのますに入った「見せた曲」の数")]):
        ax = fig.add_subplot(gs[0, 列 * 2:列 * 2 + 2])
        ジャンルの地図を描く(ax, g6, 数6, 多6, 塗, 数字, 名, cmap, 題)
    for j, 列名 in enumerate(k.数値の列):
        ax = fig.add_subplot(gs[1, j])
        ax.set_aspect("equal")
        v = g6.M1[:, j]
        ax.scatter(g6.位置[:, 0], g6.位置[:, 1], c=v, cmap="viridis", s=330, marker="h", linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        和 = {"tempo": "速さ", "valence": "明るさ", "energy": "激しさ", "danceability": "踊れるさ"}[列名]
        ax.set_title(f"{列名}（{和}）　黄色いほど大きい", fontsize=13)
    fig.suptitle("図6　4つの数値とジャンルを 1:1 で混ぜたSOMの地図（15×15＝225ます）\n"
                 "上＝ジャンルで見たところ／下＝同じ地図を4つの数値で見たところ", fontsize=18)
    fig.savefig(出し先 / "図6_1対1で混ぜた地図.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    行6 = []
    for i in range(辺 * 辺):
        if 数6[i] == 0:
            continue
        o = np.argsort(C6[i])[::-1][:3]
        行6.append({"ます": i, "曲数": int(数6[i]), "AIが見せた曲": int(見6[i]),
                    "いちばん多いジャンル": 名[多6[i]], "その割合": round(float(占6[i]), 3),
                    "2番目": 名[o[1]] if C6[i][o[1]] > 0 else "",
                    **{列: round(float(g6.M1[i, j]), 3) for j, 列 in enumerate(k.数値の列)}})
    pd.DataFrame(行6).to_csv(出し先 / "1対1で混ぜた地図_ますの中身.csv",
                             index=False, encoding="utf-8-sig")

    print()
    print(表.to_string(index=False))
    print(f"\n→ {出し先}")


if __name__ == "__main__":
    main()
