"""実験1を**一人ずつ**、PCA の地図の上に描く。

**U-Matrix の図（`実験1_一人ずつUマトリクスに描く.py`）との違い**

| | U-Matrix | **PCA（これ）** |
|---|---|---|
| ますの間の距離 | 意味が薄い（並べ方は乱数で変わる） | **意味がある**（4つの数値の距離をそのまま押しつぶしたもの） |
| 重心と軌跡 | 描かない | **描く** |
| 縦横の比 | 地図の形のまま | **1対1**（距離を目で測れるように） |

**下じき** 全109,269曲の濃さ（濃いほど曲が多い）＋ジャンルの目印
**点** その回にAIが見せた5曲。色は回の順（紫＝最初 → 黄＝最後）
**矢印** 回ごとの重心の動き
**下の折れ線** 回ごとの**分散**（5曲が重心からどれだけ散らばっているか。
距離の二乗の平均）。点線＝でたらめに5曲選んだときの分散

読むのは `データ/全曲の数値と分類.csv` と `書き出し/本実験/` の表だけ。
生データ・参加者の発言・AIの文・メモリの文章は読まない。
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

import 手法_共通 as k
import 実験1_地図をそろえる as M

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

領域もと = k.HERE / "結果/手法_PCA_領域ごとのジャンル/領域ごとの中身_粗います目.csv"
出し先 = k.HERE / "結果/実験1_一人ずつPCA"
めもり = 150          # 下じきの濃さを数えるます目
印の下限 = 3.5        # この倍率以上のジャンルだけ目印にする
印のます曲数 = 500    # そのますに、これだけ曲があること
印の数 = 22


def 下じきを作る() -> dict:
    """全曲の濃さと、ジャンルの目印を用意する。"""
    d = M.読む("PCA")
    Y = np.asarray(d["Y"], float)
    H, xe, ye = np.histogram2d(Y[:, 0], Y[:, 1], bins=めもり)
    t = pd.read_csv(領域もと)
    印 = t[(t["その倍率"] >= 印の下限) & (t["曲数"] >= 印のます曲数)]\
          .nlargest(印の数, "その倍率").copy()
    rng = np.random.default_rng(k.種)
    五曲 = [Y[rng.choice(len(Y), 5, replace=False)] for _ in range(3000)]
    ぬ = np.array([float(((y - y.mean(axis=0)) ** 2).sum(axis=1).mean()) for y in 五曲])
    return {"Y": Y, "H": H, "xe": xe, "ye": ye, "印": 印,
            "重心": Y.mean(axis=0), "でたらめ5曲の分散": float(np.median(ぬ)),
            "番号": {s: i for i, s in enumerate(d["ids"])}}


def 下じき(ax, B: dict) -> None:
    H, xe, ye = B["H"], B["xe"], B["ye"]
    ax.pcolormesh(xe, ye, H.T, cmap="Greys", norm=LogNorm(vmin=1, vmax=H.max()),
                  alpha=0.55, shading="auto", rasterized=True)
    for n, (_, r) in enumerate(B["印"].sort_values(["第2軸", "第1軸"]).iterrows()):
        ずれ = 0.0 if n % 2 == 0 else -0.17      # 隣どうしが重ならないよう互い違いに
        ax.text(r["第1軸"], r["第2軸"] + ずれ, str(r["特徴的なジャンル"]),
                ha="center", va="center",
                fontsize=7.4, color="#1a3a6b",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.6))
    ax.set_xlabel("第1軸　暗い・落ち着く ← → 明るい・踊れる（39.6%）", fontsize=10)
    ax.set_ylabel("第2軸　遅い・穏やか ← → 速い・勢いがある（31.6%）", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(B["xe"][0], B["xe"][-1])
    ax.set_ylim(B["ye"][0], B["ye"][-1])


def 一組を描く(ax, 回たち: pd.DataFrame, B: dict) -> list[str]:
    """点を置き、重心を矢印でつなぐ。説明の文と、回ごとの分散を返す。"""
    Y, 番号, 重心 = B["Y"], B["番号"], B["重心"]
    n = len(回たち)
    いろ = plt.get_cmap("viridis")(np.linspace(0, 0.92, max(n, 2)))
    中心, 言葉, 分散 = [], [], []
    for i, r in enumerate(回たち.itertuples()):
        j = [番号[s] for s in r.songs if s in 番号]
        if not j:
            continue
        xy = Y[j]
        ax.scatter(xy[:, 0], xy[:, 1], s=76, marker="o", color=いろ[i],
                   edgecolors="black", linewidths=0.7, zorder=4)
        c = xy.mean(axis=0)
        中心.append(c)
        分 = float(((xy - c) ** 2).sum(axis=1).mean())    # 重心からの距離の二乗の平均＝分散
        分散.append((int(r.turn), 分, len(j)))
        言葉.append(f"{r.turn}回目：分散 {分:.2f}（{len(j)}曲）"
                   f"／中心から {np.linalg.norm(c - 重心):.2f}")
    if len(中心) >= 2:
        C = np.array(中心)
        for i in range(len(C) - 1):
            ax.annotate("", xy=C[i + 1], xytext=C[i], zorder=5,
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6,
                                        alpha=0.8, shrinkA=4, shrinkB=4))
        道 = float(np.sqrt(((np.diff(C, axis=0)) ** 2).sum(axis=1)).sum())
        言葉.append(f"— 重心が動いた道のり 合計 {道:.2f}／"
                    f"最初と最後の直線距離 {np.linalg.norm(C[-1] - C[0]):.2f}")
    if len(分散) >= 2:
        言葉.append(f"— 分散 はじめ {分散[0][1]:.2f} → おわり {分散[-1][1]:.2f}"
                    f"（{'狭まった' if 分散[-1][1] < 分散[0][1] else '広がった'}）")
    for i, c in enumerate(中心):
        ax.text(c[0], c[1], str(回たち.turn.iloc[i]), ha="center", va="center",
                fontsize=9, fontweight="bold", color="white", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.14", fc="black", ec="white", lw=0.8))
    return 言葉, 分散


def 分散の図(ax, 分散: list, B: dict, 題: str) -> None:
    """回ごとの分散（5曲が重心からどれだけ散らばっているか）の折れ線。"""
    め = B["でたらめ5曲の分散"]
    ax.axhline(め, color="#888888", ls="--", lw=1.2)
    ax.text(0.99, め, f"  でたらめに5曲選んだとき {め:.2f}", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7.6, color="#555555")
    if 分散:
        回 = [q for q, _, _ in 分散]
        値 = [v for _, v, _ in 分散]
        いろ = plt.get_cmap("viridis")(np.linspace(0, 0.92, max(len(回), 2)))
        ax.plot(回, 値, color="black", lw=1.4, zorder=3)
        ax.scatter(回, 値, s=66, c=いろ[:len(回)], edgecolors="black",
                   linewidths=0.7, zorder=4)
        ax.set_xticks(回)
        ax.set_ylim(0, max(max(値), め) * 1.18)
    ax.set_xlabel("何回目か", fontsize=9)
    ax.set_ylabel("分散", fontsize=9)
    ax.set_title(題, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    for 向 in ("top", "right"):
        ax.spines[向].set_visible(False)


def main() -> None:
    B = 下じきを作る()
    D = k.参加者の記録()
    T = D.ターン()
    枚 = 0
    for 人, t人 in T.groupby("participant_id"):
        メモリ = t人.memory_id.iloc[0] or ""
        条件 = "メモリなし" if t人.condition.iloc[0] == "none" else f"他人のメモリ {メモリ}"
        フォルダ = 出し先 / ("メモリなし" if メモリ == "" else メモリ)
        フォルダ.mkdir(parents=True, exist_ok=True)

        fig = plt.figure(figsize=(17.5, 11.6))
        格 = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.0], hspace=0.30, wspace=0.12,
                             top=0.90, bottom=0.175, left=0.05, right=0.985)
        文 = []
        for i, 課題 in enumerate(["task1", "task2"]):
            ax = fig.add_subplot(格[0, i])
            下じき(ax, B)
            t = t人[t人.task == 課題].sort_values("turn")
            if len(t):
                言葉, 分散 = 一組を描く(ax, t, B)
                カフェ = t.cafe1.iloc[0] if 課題 == "task1" else t.cafe2.iloc[0]
                ax.set_title(f"課題{i+1}（カフェ {カフェ}）　{len(t)}回", fontsize=12.5)
                文.append(f"【課題{i+1}（カフェ {カフェ}）】\n" + "\n".join(言葉))
                分散の図(fig.add_subplot(格[1, i]), 分散, B,
                        f"課題{i+1}　AIが見せた5曲の分散（回ごと）")
            else:
                ax.set_title(f"課題{i+1}　（記録なし）", fontsize=12.5)
                分散の図(fig.add_subplot(格[1, i]), [], B, f"課題{i+1}　（記録なし）")
        fig.suptitle(f"{人}　{条件}　— AIが見せた5曲の、回ごとの動き（PCAの地図）\n"
                     f"濃さ＝全109,269曲の多さ。点の色は回の順（紫＝最初 → 黄＝最後）、"
                     f"黒い数字と矢印＝その回の5曲の重心と動き", fontsize=13, y=0.985)
        for i, s in enumerate(文):
            fig.text(0.045 + 0.50 * i, 0.152, s, fontsize=8.6, va="top")
        fig.savefig(フォルダ / f"{人}.png", dpi=115)
        plt.close(fig)
        枚 += 1
        print(f"  {人}　{条件}", flush=True)
    print(f"\n→ {枚}枚　{出し先}")


if __name__ == "__main__":
    main()
