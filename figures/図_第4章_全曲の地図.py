"""4.6.3節に置く、全曲の地図（素の地図）を描く道具.

全109,269曲を、主成分分析の2つの軸の上に置いた地図。第4・5・6章の図で下に敷いている地図と、
座標もますの切り方も同じものを、ここでは主役として濃く描く。
描く前に、Doc の表6（固有ベクトル・寄与率）と曲数を照らし、合わなければ止める。

使い方（分析の道具のフォルダの環境で動かす）:
    cd 05_分析と結果/検討中/分析の道具 && uv run --no-sync python ../../../tools/図_第4章_全曲の地図.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(根 / "05_分析と結果/検討中/分析の道具"))
import 実験1_一人ずつPCAに描く as P1  # noqa: E402

先 = 根 / "06_原稿/図表/見直し_2026-12-23/1枚ずつの修正"
名 = "新図_全曲の地図_修正案1"
幅, 高 = 283, 248                                     # 本文の幅の3分の2（pt）
左, 下, 辺 = 42, 38, 200                              # 地図の左下の位置と、1辺の長さ（pt）
範囲 = (-4.6, 3.6, -3.85, 4.35)                       # 全曲が入る範囲。縦横とも8.2で、1目盛りの長さが同じになる
濃, 灰 = "#333333", "#777777"
表6 = np.array([[0.076, 0.700], [0.709, -0.017], [0.342, 0.593], [0.612, -0.398]])


def 確かめる() -> None:
    """Doc の表6・曲数と照らす。"""
    d = np.load(根 / "05_分析と結果/検討中/分析の道具/データ/地図_4数値PCA.npz", allow_pickle=True)
    if np.abs(d["軸"] - 表6).max() > 0.0006 or np.abs(d["寄与率"][:2] - [0.396, 0.316]).max() > 0.0006:
        raise SystemExit("表6と合わない")
    if len(d["ids"]) != 109269:
        raise SystemExit("曲数が合わない")


def main() -> None:
    確かめる()
    plt.rcParams.update({"font.family": ["Noto Sans JP", "Hiragino Sans", "sans-serif"], "axes.unicode_minus": True,
                         "pdf.fonttype": 42})
    B = P1.下じきを作る()
    Y, H, xe, ye = B["Y"], B["H"], B["xe"], B["ye"]
    外 = int(((Y[:, 0] < 範囲[0]) | (Y[:, 0] > 範囲[1]) | (Y[:, 1] < 範囲[2]) | (Y[:, 1] > 範囲[3])).sum())
    if 外 or H.sum() != len(Y):
        raise SystemExit(f"地図に入らない曲がある：枠の外 {外}曲、ますの外 {len(Y) - H.sum():.0f}曲")
    色 = LinearSegmentedColormap.from_list("灰", ["#F0F0F0", "#808080"])
    濃さ = LogNorm(vmin=1, vmax=H.max())

    fig = plt.figure(figsize=(幅 / 72, 高 / 72))
    ax = fig.add_axes((左 / 幅, 下 / 高, 辺 / 幅, 辺 / 高))
    ax.pcolormesh(xe, ye, np.ma.masked_equal(H, 0).T, cmap=色, norm=濃さ, shading="flat", rasterized=True)
    ax.set_xlim(*範囲[:2]); ax.set_ylim(*範囲[2:]); ax.set_aspect("equal")
    ax.plot(0, 0, "x", ms=6, color="black", mew=1.2, zorder=9)
    ax.annotate("全曲の重心", (0, 0), (6, 6), textcoords="offset points", fontsize=8, color="black", zorder=9)
    ax.set_xticks([-4, -2, 0, 2]); ax.set_yticks([-2, 0, 2, 4])
    ax.tick_params(width=0.5, length=3, labelsize=7, colors=灰, pad=2)
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_color(灰)
    ax.set_xlabel("第1軸　暗い・落ち着く ←→ 明るい・踊れる", fontsize=8, color=濃, labelpad=5)
    ax.set_ylabel("第2軸　遅い・穏やか ←→ 速い・激しい", fontsize=8, color=濃, labelpad=4)

    cx = fig.add_axes(((左 + 辺 + 9) / 幅, (下 + 辺 - 72) / 高, 5 / 幅, 60 / 高))
    cb = fig.colorbar(ScalarMappable(濃さ, 色), cax=cx, ticks=[1, 10, H.max()])
    cb.ax.set_yticklabels(["1", "10", f"{H.max():.0f}"]); cb.ax.minorticks_off()
    cb.ax.tick_params(width=0.5, length=2, labelsize=7, colors=灰, pad=1.5)
    cb.outline.set_visible(False)
    fig.text((左 + 辺 + 9) / 幅, (下 + 辺 - 4) / 高, "曲の数", fontsize=7, color=灰, va="center")

    fig.savefig(先 / f"{名}.png", dpi=432, facecolor="white")
    fig.savefig(先 / f"{名}.pdf", dpi=600, facecolor="white")
    # Figma で敷く、曲の密度だけの画像（地図の枠いっぱい）
    f2 = plt.figure(figsize=(辺 / 72, 辺 / 72)); a2 = f2.add_axes((0, 0, 1, 1)); a2.axis("off")
    a2.pcolormesh(xe, ye, np.ma.masked_equal(H, 0).T, cmap=色, norm=濃さ, shading="flat")
    a2.set_xlim(*範囲[:2]); a2.set_ylim(*範囲[2:])
    仮 = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if 仮:
        f2.savefig(仮, dpi=576, transparent=True)
    print(f"枠の外 0曲、ます {np.diff(xe)[0]:.3f}×{np.diff(ye)[0]:.3f}、最も多います {H.max():.0f}曲")


if __name__ == "__main__":
    main()
