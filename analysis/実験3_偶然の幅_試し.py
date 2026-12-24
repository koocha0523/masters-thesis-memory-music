"""実験3：誘導ベクトルの長さが「偶然の入れ替わり」で出る幅を、試しに測る。2026-12-17 作成。

**結果を見たあとに試した物差し。** 筆者の（実験3の中で物差しを置かない）を
見直すかどうかを決めてもらうための材料で、まだ採用していない。

考え方（1段目＝種によるゆらぎ）
  メモリを入れると、同じ種でも AI の答えの道すじは別になる（=種を替えたのに近い）。そこで
  「このメモリには何の効き目もない」なら、メモリの回とメモリなしの回は入れ替えても同じはず、と考える。
  言い方ごとに（20回＋20回）、メモリ／メモリなしの札を混ぜて配り直し、矢印の長さを 4,000回作る（並べ替えの検定）。
  その 95%・99% の点が「偶然でも出る長さ」。実際の矢印がそれより長ければ、偶然の入れ替わりだけでは説明しにくい。
  向きの幅は、言い方ごとに回を引き直して（ブートストラップ、2,000回）矢印の角度の 95% の幅を出す。

使い方（分析の道具のフォルダで）： uv run python 実験3_偶然の幅_試し.py
読むのは `実験3_地図の上の誘導ベクトル.py` が書き出した回ごとの着地点（数だけ）。乱数の種は 0 に固定。
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
先 = HERE.parent / "実験3_本分析_2026-12-17以降/地図の上の誘導ベクトル"
メモリの順 = ["M01", "M03", "M05", "M08", "M11", "M12", "M13", "M14"]
並べ替え, 引き直し = 4000, 2000


def 矢印(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    return X[g == 1].mean(0) - X[g == 0].mean(0)


def 一つ(q: pd.DataFrame, m: str, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    both = pd.concat([q[q.群 == "メモリなし"].assign(g=0), q[q.群 == m].assign(g=1)], ignore_index=True)
    X, G, S = both[["着地x", "着地y"]].to_numpy(), both.g.to_numpy(), both.言い方.to_numpy()
    組 = [np.where(S == s)[0] for s in np.unique(S)]
    v = 矢印(X, G)
    長さ, 角度 = float(np.hypot(*v)), float(np.degrees(np.arctan2(v[1], v[0])))
    偶然 = np.empty(並べ替え)
    for i in range(並べ替え):
        g = G.copy()
        for ix in 組:
            g[ix] = rng.permutation(g[ix])
        偶然[i] = np.hypot(*矢印(X, g))
    差 = np.empty(引き直し)
    for i in range(引き直し):
        a = np.concatenate([rng.choice(ix, len(ix)) for ix in 組])
        w = 矢印(X[a], G[a])
        差[i] = (np.degrees(np.arctan2(w[1], w[0])) - 角度 + 180) % 360 - 180
    return ({"メモリ": m, "長さ": 長さ, "角度": 角度,
            "偶然でも出る長さ_95": float(np.quantile(偶然, .95)), "偶然でも出る長さ_99": float(np.quantile(偶然, .99)),
            "偶然でこの長さ以上が出る割合": (1 + int((偶然 >= 長さ).sum())) / (並べ替え + 1),
            "角度の95の幅_下": float(np.quantile(差, .025)), "角度の95の幅_上": float(np.quantile(差, .975))}, 偶然)


def 図(y: pd.DataFrame, 山: dict) -> None:
    """メモリごとに、札を混ぜて作った 4,000本の矢印の長さの山と、本当の長さを並べる。"""
    fig, 軸 = plt.subplots(2, 8, figsize=(26, 7.6), sharex=True, sharey=True)
    for i, 頼 in enumerate(["曖昧", "はっきり"]):
        for j, m in enumerate(メモリの順):
            ax, r = 軸[i, j], y[(y.頼み == 頼) & (y.メモリ == m)].iloc[0]
            ax.hist(山[(頼, m)], bins=np.arange(0, 0.42, 0.01), color="#b9b9b9", edgecolor="white", linewidth=0.4)
            ax.axvline(r.偶然でも出る長さ_95, color="#555", ls="--", lw=1.2)
            超 = r.長さ > r.偶然でも出る長さ_95
            ax.axvline(r.長さ, color="#c0392b" if 超 else "#2c6fbb", lw=3)
            ax.set_title(f"{頼}・{m}\n本当の長さ {r.長さ:.2f}", fontsize=12,
                         color="#c0392b" if 超 else "#2c6fbb", fontweight="bold" if m == "M08" else "normal")
            ax.set_xlim(0, 0.41)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("4,000回のうちの回数", fontsize=11)
            if i == 1:
                ax.set_xlabel("矢印の長さ（地図のナマの単位）", fontsize=10)
    fig.suptitle("札を混ぜて作った矢印の長さ（灰色の山）と、本当の矢印の長さ（太い線）　実験3", fontsize=17, y=0.995)
    fig.text(0.5, 0.925, "灰色の山＝メモリあり／なしの札を言い方ごとに混ぜて配り直し、矢印を作り直した 4,000回の長さ"
             "（メモリに効き目がないときに出る長さ）。点線＝その上位 5% の境（偶然でも出る長さ）。"
             "赤＝点線より長い、青＝点線より短い", ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(先 / "図_偶然でも出る長さ_試し.png", dpi=150)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t = pd.read_csv(先 / "回ごとの着地点_地図のナマの単位.csv")
    rng = np.random.default_rng(0)
    行, 山 = [], {}
    for 頼 in ["曖昧", "はっきり"]:
        q = t[t.頼み == 頼]
        な = q[q.群 == "メモリなし"][["着地x", "着地y"]]
        ば = float(np.sqrt(な.var().sum()))
        for m in メモリの順:
            r, 山[(頼, m)] = 一つ(q, m, rng)
            行.append({"頼み": 頼, **r, "メモリなしの1回ごとのばらつき": ば})
    y = pd.DataFrame(行)
    y.round(4).to_csv(先 / "偶然の幅_試し.csv", index=False, encoding="utf-8-sig")
    図(y, 山)
    logger.info("%s", y.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
