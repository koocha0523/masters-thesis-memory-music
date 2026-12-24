"""第4章 4.7.2節「対話の過程を観察する観点と、可視化の方法」の説明図4枚を書き出す。2026-12-22 作成。

  図21 動きの表し方              初めの2ターンの重心 → 終わりの2ターンの重心の矢印
  図22 分散の表し方              左：1ターンの5曲の散らばり（2つのターン）、右：ターンごとの折れ線
  図23 場面の表し方              ターンごとのプロンプトと、5曲のジャンル名のマス
  図24 対話全体をまとめた変化    左：重心の移動、右：ジャンルの割合

決まり
  - 体裁は第4章のほかの説明図（図の基準.md）に合わせる：幅425pt（図21だけ283pt）、黒い枠、Noto Sans JP、6pt 以上。
    見出しの文・凡例・ただし書きは図の中に置かず、名前は印のすぐ横に書く。
  - 印は第5章の図とそろえる（白い丸＝初めの2ターン、矢印の先＝終わりの2ターン、割合は濃いほど高い）。
  - 地図の下じきは全109,269曲の主成分分析の地図（本物）。点・矢印・折れ線・ジャンル名・割合は、どれも
    説明のために決めた例で、実験のデータではない。分散は、例の点から本文の定義どおりに計算する。
  - 読むのは分析の道具の `データ/` だけ。生データ・プロンプト・メモリの文は読まない。

使い方（研究フォルダの一番上で）:
    uv run --project 05_分析と結果/検討中/分析の道具 python tools/図_第4章_観点の表し方.py
書き出す先: 06_原稿/図表/第4章/観点の表し方/（PNG 6倍と PDF）
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

根 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(根 / "05_分析と結果/検討中/分析の道具"))
import 実験1_一人ずつPCAに描く as P1  # noqa: E402

先 = 根 / "06_原稿/図表/第4章/観点の表し方"
主, 主淡, 濃, 説明, 線, 面灰 = "#3A7D8C", "#DCEAED", "#333333", "#777777", "#888888", "#E3E3E3"
幅 = 425
範囲 = (-4.0, 3.4, -3.3, 3.5)              # 地図の見せる範囲（3枚とも同じ）
横の名, 縦の名 = "暗い・落ち着く ← → 明るい・踊れる", "遅い・穏やか ← → 速い・激しい"
矢 = {"arrowstyle": "-|>,head_length=0.42,head_width=0.2", "lw": 1.4, "shrinkA": 0, "shrinkB": 0}


def 台紙(高: float, w: float = 425) -> plt.Figure:
    """黒い枠だけの台紙。図の中に見出しの文は置かない（言いたいことは図の題で言う。2026-12-22 夜）。"""
    global 幅
    幅 = w
    fig = plt.figure(figsize=(幅 / 72, 高 / 72))
    x, y = 0.5 / 幅, 0.5 / 高                      # 線の太さの半分だけ内側に引く（端で切れて細くならないように）
    fig.add_artist(Rectangle((x, y), 1 - 2 * x, 1 - 2 * y, transform=fig.transFigure, fill=False, ec="black", lw=0.75))
    return fig


def 軸(fig: plt.Figure, x: float, y: float, w: float, h: float):
    """左下から数えた pt で軸を置く。"""
    H = fig.get_size_inches()[1] * 72
    return fig.add_axes((x / 幅, y / H, w / 幅, h / H))


def 字(fig: plt.Figure, x: float, y: float, s: str, **kw) -> None:
    H = fig.get_size_inches()[1] * 72
    fig.text(x / 幅, y / H, s, **{"fontsize": 6.5, "color": 濃, "ha": "center", "va": "center", **kw})


def 地図(ax, B: dict, 名前: bool = True) -> None:
    H, xe, ye = B["H"], B["xe"], B["ye"]
    ax.pcolormesh(xe, ye, H.T, cmap="Greys", norm=LogNorm(vmin=1, vmax=H.max()), alpha=0.22,
                  shading="auto", rasterized=True)
    ax.set_xlim(*範囲[:2]); ax.set_ylim(*範囲[2:]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    if 名前:
        ax.set_xlabel(横の名, fontsize=6.3, labelpad=3, color=濃)
        ax.set_ylabel(縦の名, fontsize=6.3, labelpad=3, color=濃)


def 保存(fig: plt.Figure, 番号: int, キー: str) -> None:
    小 = min(t.get_fontsize() for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible())
    字数 = sum(len("".join(t.get_text().split())) for t in fig.findobj(Text) if t.get_visible())
    先.mkdir(parents=True, exist_ok=True)
    p = 先 / f"図{番号}_{キー}"
    fig.savefig(p.with_suffix(".png"), dpi=432, facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), dpi=600, facecolor="white")
    print(p.name, f"文字 {字数}字、いちばん小さい文字 {小}pt")
    plt.close(fig)


def 分散(X: np.ndarray) -> float:
    return float(((X - X.mean(0)) ** 2).sum(1).mean())


# ── 説明のための例（実験のデータではない） ──
初め = np.array([[-2.5, 1.2], [-1.4, 1.9], [-0.6, 0.9], [-1.9, 0.3], [-1.1, 1.3],
               [-2.2, 1.8], [-0.4, 1.7], [-1.6, 0.8], [-0.9, 0.2], [-1.7, 2.3]])
終わり = np.array([[0.7, -1.4], [1.6, -0.7], [2.2, -1.2], [1.1, -2.0], [0.4, -0.6],
                [1.9, -1.8], [1.3, -1.2], [0.2, -1.7], [1.0, -0.3], [1.8, -0.2]])
広い5曲 = np.array([[-2.0, 0.9], [-0.3, 1.8], [1.0, 0.4], [-0.6, -1.4], [-1.6, -0.6]])
狭い5曲 = np.array([[-0.9, -0.5], [-0.1, -0.1], [0.3, -0.9], [-0.5, -1.4], [-1.2, -1.2]])


def 図21(B: dict) -> None:
    fig = 台紙(214, 283)
    ax = 軸(fig, 38, 26, 230, 175)
    地図(ax, B)
    a, b = 初め.mean(0), 終わり.mean(0)
    ax.plot(*初め.T, "o", ms=4, mfc="white", mec=線, mew=0.9, zorder=4)
    ax.plot(*終わり.T, "o", ms=4, mfc=線, mec="white", mew=0.4, zorder=4)
    ax.annotate("", xy=b, xytext=a, arrowprops={**矢, "color": 主, "lw": 1.8}, zorder=6)
    ax.plot(*a, "o", ms=6.4, mfc="white", mec=主, mew=1.6, zorder=7)
    ax.text(-1.45, 2.62, "初めの2ターン", fontsize=7.5, ha="center", color=濃)
    ax.text(1.25, -2.62, "終わりの2ターン", fontsize=7.5, ha="center", color=濃)
    ax.text(0.35, 0.62, "重心", fontsize=8, fontweight="bold", ha="center", color=主)
    保存(fig, 21, "動きの表し方")


def 図22(B: dict) -> None:
    広, 狭 = 分散(広い5曲), 分散(狭い5曲)
    fig = 台紙(156)
    for x, X, 題 in [(34, 広い5曲, "2ターン目"), (148, 狭い5曲, "5ターン目")]:
        ax = 軸(fig, x, 31, 106, 97)
        地図(ax, B, 名前=False)
        c = X.mean(0)
        for p in X:
            ax.plot(*zip(c, p), color=主, lw=0.6, zorder=4)
        ax.plot(*X.T, "o", ms=4.4, mfc=主, mec="white", mew=0.5, zorder=6)
        ax.plot(*c, "x", ms=6, color=濃, mew=1.5, zorder=7)
        if x == 34:
            ax.annotate("重心", c, xytext=(6, -7), textcoords="offset points", fontsize=6.5, ha="left", va="center", color=濃, zorder=8)
        字(fig, x + 53, 139, 題, fontsize=7.5, fontweight="bold")
    fig.text(22 / 幅, 79.5 / 156, 縦の名, rotation=90, fontsize=6, ha="center", va="center", color=濃)
    字(fig, 144, 20, 横の名, fontsize=6)
    ax = 軸(fig, 296, 31, 114, 97)
    ax.plot(range(1, 7), [1.7, 広, 1.6, 2.1, 狭, 1.3], "-o", color=線, lw=1.1, ms=3.4, zorder=3)
    ax.plot([2, 5], [広, 狭], "o", color=主, ms=6, zorder=4)
    ax.set_xlim(0.6, 6.4); ax.set_ylim(0, 3.2)
    ax.set_xticks(range(1, 7)); ax.set_yticks([0])
    ax.tick_params(labelsize=6.5, length=2, labelcolor=濃)
    ax.set_xlabel("ターン", fontsize=6.5, labelpad=1, color=濃)
    ax.spines[["top", "right"]].set_visible(False)
    字(fig, 353, 139, "分散", fontsize=7.5, fontweight="bold")
    保存(fig, 22, "分散の表し方")


def 図23() -> None:
    fig = 台紙(166)
    曲 = [["jazz", "folk", "jazz", "pop", "jazz"], ["folk", "pop", "folk", "soul", "jazz"], ["pop", "soul", "rock", "folk", "pop"],
         ["rock", "rock", "pop", "rock", "rock"], ["rock", "soul", "rock", "pop", "folk"]]
    ax = 軸(fig, 78, 10, 332, 146)
    ax.set_xlim(0, 332); ax.set_ylim(0, 146); ax.axis("off")
    for t, 五 in enumerate(曲):
        x, 注 = t * 66 + 4, t == 3
        ax.text(x + 25, 140, f"{t + 1}", fontsize=8, fontweight="bold", ha="center", va="center", color=主 if 注 else 濃)
        ax.add_patch(FancyBboxPatch((x + 2, 110), 46, 20, boxstyle="round,pad=0,rounding_size=4",
                                    fc=主淡 if 注 else 面灰, ec=主 if 注 else "none", lw=1.4))
        for j, 長 in enumerate((34, 22)):               # プロンプトの文を表す線（文は書かない）
            ax.plot([x + 9, x + 9 + 長], [123.5 - 7 * j] * 2, color=主 if 注 else "#ABABAB", lw=1.6, solid_capstyle="round")
        ax.annotate("", xy=(x + 25, 94), xytext=(x + 25, 108),
                    arrowprops={"arrowstyle": "-|>,head_length=0.3,head_width=0.13", "color": 主 if 注 else 線, "lw": 0.9, "shrinkA": 0, "shrinkB": 0})
        for j, g in enumerate(五):
            色 = g == "rock"
            ax.add_patch(Rectangle((x + 1, 75 - 18 * j), 48, 16.5, fc=主 if 色 else "white", ec="#999999", lw=0.5))
            ax.text(x + 25, 83 - 18 * j, g, fontsize=7, ha="center", va="center", color="white" if 色 else 濃)
    for y, s in [(150, "ターン"), (130, "プロンプト"), (57, "5曲の\nジャンル名")]:
        字(fig, 72, y, s, fontsize=7.5, fontweight="bold", ha="right", linespacing=1.4)
    保存(fig, 23, "場面の表し方")


def 図24(B: dict) -> None:
    fig = 台紙(188)
    字(fig, 121, 173, "重心の移動", fontsize=8, fontweight="bold")
    字(fig, 332, 173, "ジャンルの割合（%）", fontsize=8, fontweight="bold")
    ax = 軸(fig, 38, 24, 166, 138)
    地図(ax, B)
    なし = np.array([-1.5, -0.9])
    for 名, p, ずれ, 揃 in [("メモリA", (0.7, 0.9), (4, 3), "left"), ("メモリB", (0.9, -1.4), (4, -2), "left"), ("メモリC", (-2.3, 0.6), (0, 7), "center")]:
        ax.annotate("", xy=p, xytext=なし, arrowprops={**矢, "color": 主, "lw": 1.6}, zorder=6)
        ax.annotate(名, p, xytext=ずれ, textcoords="offset points", fontsize=7, ha=揃, va="center", color=濃, zorder=8)
    ax.plot(*なし, "*", ms=9, color="#888888", mec="black", mew=0.5, zorder=7)      # 第5・6章の図と同じ印（×は全曲の重心。2026-12-23）
    ax.annotate("メモリなし", なし, xytext=(0, -9), textcoords="offset points", fontsize=7, ha="center", va="center", color=濃, zorder=8)
    # 割合の表（色は第5章の図32と同じ、メモリなしとの差）
    値 = np.array([[40, 15, 10, 5], [15, 45, 20, 5], [35, 10, 5, 30], [20, 15, 50, 10]])
    色 = LinearSegmentedColormap.from_list("主", ["#C98A3C", "#F0DDC2", "#FFFFFF", "#CFE2E6", 主])
    bx = 軸(fig, 258, 32, 150, 116)
    差 = 値 - 値[0]
    bx.imshow(差, cmap=色, vmin=-40, vmax=40, aspect="auto")
    for (i, j), v in np.ndenumerate(値):
        bx.text(j, i, f"{v}", ha="center", va="center", fontsize=7.5, color="white" if 差[i, j] >= 35 else 濃)
    bx.set_xticks(range(4), ["jazz", "pop", "folk", "rock"], fontsize=7, color=濃, va="baseline")
    bx.xaxis.tick_top()
    bx.set_yticks(range(4), ["メモリなし", "メモリA", "メモリB", "メモリC"], fontsize=7, color=濃)
    bx.tick_params(length=0)
    bx.spines[:].set_visible(False)
    bx.axhline(0.5, color="black", lw=0.7)
    for y in (1.5, 2.5):
        bx.axhline(y, color="white", lw=1.2)
    kx = 軸(fig, 258, 13, 150, 12)
    kx.set_xlim(0, 150); kx.set_ylim(0, 12); kx.axis("off")
    for x, c, s in [(0, "#C98A3C", "減った"), (38, 主, "増えた")]:
        kx.add_patch(Rectangle((x, 3), 9, 6, fc=c, ec="none"))
        kx.text(x + 12, 6, s, fontsize=6.5, va="center", color=濃)
    kx.text(150, 6, "（メモリなしと比べて）", fontsize=6.5, va="center", ha="right", color=濃)
    保存(fig, 24, "対話全体の変化の表し方")


def main() -> None:
    B = P1.下じきを作る()
    assert len(B["Y"]) == 109_269
    plt.rcdefaults()
    plt.rcParams.update({"font.family": ["Noto Sans JP", "Hiragino Sans", "sans-serif"], "axes.unicode_minus": False,
                         "pdf.fonttype": 42})
    図21(B)
    図22(B)
    図23()
    図24(B)


if __name__ == "__main__":
    main()
