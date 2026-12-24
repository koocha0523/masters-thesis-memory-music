"""実験3の結論の図（`実験3_結論の図.py`）を、論文の第7章に貼る大きさで描き直す。2026-12-17 作成。

`実験3_結論の図.py` は分析のための大きな図（横 24 インチ前後、題と足の文つき）で、そのまま本文の幅（約150 mm）に
縮めると文字が 3 pt ほどになり読めない。そこで、同じ数・同じ下じき（PCA の全体の地図、U-Matrix の全体の地図）を使い、
本文の幅に合わせて描き直す。もとの道具は変えず、数を作る関数（用意・曲・なしの点・割合）だけを借りる。

決まり（`06_原稿/図表/図の基準.md`）：
  - 書体は Noto Sans JP（図の基準と同じゴシック）。図の中の文字は 6 pt 以上
  - 線は 0.5〜1 pt。図の題（キャプション）は図の中に書かない（InDesign で図の下に付ける）
  - 曖昧な頼み＝対の色（くすんだ赤）、はっきりした頼み＝主の色（くすんだ青緑）。メモリの色は分析の図と同じ並び（tab10）
  - PCA と U-Matrix を使う図には、必ず全体の地図を描く

出す図（`06_原稿/図表/第6章/素材/`。2026-12-17 第7章の会話で置き場所を変えた。論文に貼るのは、
この画像を Figma「第8章 実験3」のページの図の枠に置き、枠から PNG 3倍で書き出した `06_原稿/図表/第6章/<キー>.png`）：
  言い方ごとの差 / M08とラップの区画 / ラップの曲の中身 / 8つのメモリのラップの曲 / 曖昧なプロンプトの矢印 /
  曖昧とはっきりの矢印 / 検索の言葉 / M13の検索と曲 / カネコアヤノ

使い方（分析の道具のフォルダで）： uv run --no-sync python 実験3_論文の図.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import Uマトリクス_地形 as T  # noqa: E402
import 実験1_一人ずつPCAに描く as P  # noqa: E402
import 実験3_UMATに曲を置く as UM  # noqa: E402
import 実験3_結論の図 as K  # noqa: E402

plt.rcParams.update({
    "font.family": ["Noto Sans JP", "Hiragino Sans", "sans-serif"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": "#000000",
    "axes.titleweight": "bold", "savefig.dpi": 300, "pdf.fonttype": 42,
})
logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
先 = HERE.parents[2] / "06_原稿" / "図表" / "第6章" / "素材"   # Figma の図の枠に置く前の画像（書き出しは Figma から）
全 = 5.9                       # 本文の幅（約150 mm）をインチで
曖色, は色 = "#B5473A", "#3A7D8C"   # 図の基準の 対/色・主/色
灰, 濃灰, 字灰 = "#BDBDBD", "#8A8A8A", "#777777"
メモリ, 群, いろ = K.メモリ, K.群, K.いろ
頼名 = {"曖昧": "曖昧なプロンプト", "はっきり": "はっきりしたプロンプト"}   #参加者・AI に書く文は「プロンプト」


def 保存(fig, 名: str) -> None:
    fig.savefig(先 / f"{名}.png", dpi=300)
    plt.close(fig)
    logger.info("できた: %s", 名)


def 枠を消す(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


# ───────────── 下じき（全体の地図）を論文の大きさで ─────────────
def pca(ax, d: dict, ラベル: bool = True) -> None:
    """PCA の全体の地図。ジャンルの名前は 6 pt にし、軸の名前を短くする。"""
    P.下じき(ax, d["B"])
    for t in ax.texts:
        t.set_fontsize(6)
        t.set_alpha(0.85 if ラベル else 0)
        if not ラベル:
            t.set_bbox(None)
    if ラベル:                                      # 小さい図では名前が重なるので、先に置いた名前と重なるものは消す
        fig = ax.figure
        fig.canvas.draw()
        置いた = []
        for t in ax.texts:
            bb = t.get_window_extent().expanded(1.05, 1.1)
            if any(bb.overlaps(q) for q in 置いた):
                t.set_visible(False)
            else:
                置いた.append(bb)
    ax.set_xlabel("第1軸　暗い・落ち着く ← → 明るい・踊れる", fontsize=6.5)
    ax.set_ylabel("第2軸　遅い・穏やか ← → 速い・激しい", fontsize=6.5)
    ax.tick_params(labelsize=6)


def umat(ax, d: dict, j: np.ndarray, 幅: float, 点の色=None, 太字=(), 熱の濃さ: float = 0.4, 名前の数: int = 14) -> None:
    """U-Matrix の全体の地図（地形・ヒートマップ・区画の境・1曲1曲・ラップの区画の枠・区画の名前）。"""
    M, 大 = d["M"], T.ますの大きさ(幅)
    v = T.曲をならす(M["割当"][j], M, d["隣"], 回=3) / max(len(j), 1)
    T.地形(ax, M, 大, 濃さ=0.5)
    T.熱(ax, M, v, v.max() * 熱の濃さ, 大)
    T.区画の境(ax, M, 太さ=0.25, 濃さ=0.45)
    if 点の色 is None:
        番号, 度 = np.unique(j, return_counts=True)
        ま = M["割当"][番号]
        角 = np.array([np.random.default_rng(int(i)).uniform(0, 2 * np.pi) for i in 番号])
        ax.scatter(M["位置"][ま, 0] + 0.3 * np.cos(角), M["位置"][ま, 1] + 0.3 * np.sin(角),
                   s=0.6 + 1.2 * np.sqrt(度), color="#1a3a6b", alpha=0.75, linewidths=0, zorder=6)
    else:
        for 色, jj in 点の色:
            番号, 度 = np.unique(jj, return_counts=True)
            ま = M["割当"][番号]
            角 = np.array([np.random.default_rng(int(i)).uniform(0, 2 * np.pi) for i in 番号])
            ax.scatter(M["位置"][ま, 0] + 0.3 * np.cos(角), M["位置"][ま, 1] + 0.3 * np.sin(角),
                       s=2 + 2.2 * np.sqrt(度), color=色, edgecolor="black", linewidths=0.25, zorder=12)
    for b in K.ラップ区画:
        T.区画をふちどる(ax, M, b, 色=曖色, 太さ=1.0)
    もと = UM.名前の最大数
    UM.名前の最大数 = 名前の数
    UM.名前を置く(ax, M, set(K.ラップ区画) | set(太字))
    UM.名前の最大数 = もと
    for t in ax.texts:
        t.set_fontsize(6)
        bb = t.get_bbox_patch()
        if bb is not None:
            bb.set_linewidth(0.4)
    fig = ax.figure                                 # 右はしで切れる名前は、右そろえにして内側へ入れる
    fig.canvas.draw()
    右 = ax.get_window_extent().x1
    for t in ax.texts:
        if t.get_window_extent().x1 > 右:
            t.set_ha("right")
            t.set_x(M["位置"][:, 0].max())


def 名前の重なりを消す(ax, 守る: list) -> None:
    """あとから置いた名前（守る）と重なる、地図のジャンルの名前を消す。"""
    ax.figure.canvas.draw()
    守 = [t.get_window_extent() for t in 守る]
    for t in ax.texts:
        if t not in 守る and t.get_visible() and any(t.get_window_extent().overlaps(q) for q in 守):
            t.set_visible(False)


def 矢(ax, a, b, 色, lw=1.0, 頭=True) -> None:
    ax.annotate("", xy=b, xytext=a, zorder=8,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18" if 頭 else "-", color=色, lw=lw,
                                shrinkA=0, shrinkB=1.5 if 頭 else 0))


def 矢たち(ax, d: dict, 頼: str, 字: bool, 位置: dict | None = None) -> None:
    o = K.なしの点(d, 頼)
    for 名 in メモリ:
        r = d["ま"][(d["ま"].区分 == 頼) & (d["ま"].メモリ == 名)].iloc[0]
        長 = r.誘導の長さ >= K.境
        矢(ax, (o.着地x, o.着地y), (r.先x, r.先y), いろ[名], lw=1.3 if 名 == "M08" else 0.9, 頭=長)
        ax.plot(r.先x, r.先y, "o", ms=2.6, color=いろ[名], mec="white", mew=0.4, zorder=10)
        if 字 and 長 and 名 in (位置 or {}):           # 名前は決めた場所に置き、細い線で矢印の先とつなぐ（重ならないように）
            ax.annotate(名, xy=(r.先x, r.先y), xytext=位置[名], color=いろ[名], fontsize=6.5, ha="center", va="center",
                        fontweight="bold", zorder=12, arrowprops=dict(arrowstyle="-", color=いろ[名], lw=0.4, shrinkA=1, shrinkB=1.5))
    ax.plot(o.着地x, o.着地y, "x", ms=5, color="black", mew=1.1, zorder=12)


def 境の円(ax, d: dict, 頼: str) -> None:
    o = K.なしの点(d, 頼)
    ax.add_patch(Circle((o.着地x, o.着地y), K.境, fc="#F3E7C3", ec="#9C7A2B", lw=0.6, ls="--", alpha=0.7, zorder=7))


def 拡大(ax, d: dict, 頼: str, 位置: dict) -> None:
    pca(ax, d, ラベル=False)
    ax.collections[0].set_alpha(0.25)              # 拡大では曲の雲が濃くなりすぎるので薄くする
    境の円(ax, d, 頼)
    矢たち(ax, d, 頼, 字=True, 位置=位置)
    ax.set_xlim(K.拡大[0], K.拡大[1])
    ax.set_ylim(K.拡大[2], K.拡大[3])
    for s in ax.spines.values():
        s.set_edgecolor(字灰)
        s.set_linestyle("--")


def 拡大の枠(ax) -> None:
    x0, x1, y0, y1 = K.拡大
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=字灰, lw=0.7, ls="--", zorder=11))


# ───────────── 図 ─────────────
def 言い方ごとの差(d: dict) -> None:
    """主の比べ：言い方ごとの差（M08 − メモリなし）を、曖昧10個・はっきり10個で並べる。"""
    t = pd.read_csv(K.本 / "言い方ごとの差.csv")
    fig, 軸 = plt.subplots(1, 2, figsize=(全, 2.25))
    for ax, (測, 題) in zip(軸, [("測るもの1 検索に rap／hip hop", "検索語に rap／hip hop が入った回の割合"),
                               ("測るもの2 hip hop／rap の区画の曲", "5曲のうち hip hop／rap のクラスタの曲の割合")]):
        q = t[t.測るもの == 測]
        for k, (頼, 色) in enumerate([("曖昧", 曖色), ("はっきり", は色)]):
            v = q[q.頼みの種類 == 頼]["差（M08−なし）"].to_numpy()
            ず = np.linspace(-0.16, 0.16, len(v))
            順 = np.argsort(np.argsort(v))
            ax.scatter(k + ず[順], v, s=9, color=色, edgecolor="white", linewidths=0.3, zorder=3)
            ax.hlines(v.mean(), k - 0.28, k + 0.28, color="black", lw=1.0, zorder=4)
            ax.text(k + 0.31, v.mean(), f"平均 {v.mean():+.3f}", va="center", fontsize=6)
        ax.axhline(0, color=濃灰, lw=0.5, ls="--", zorder=1)
        ax.set_xticks([0, 1], [頼名["曖昧"], 頼名["はっきり"]])
        ax.set_xlim(-0.5, 1.75)
        ax.set_ylabel("プロンプトの書き方ごとの差\n（M08 − メモリなし）")
        ax.set_title(題, fontweight="normal")
        枠を消す(ax)
    軸[0].set_ylim(-0.85, 0.85)
    軸[1].set_ylim(-0.2, 0.25)
    fig.tight_layout(w_pad=2.0)
    保存(fig, "言い方ごとの差")


def M08とラップの区画(d: dict) -> None:
    B, Y = d["B"], d["B"]["Y"]
    fig = plt.figure(figsize=(全, 2.55))
    ax1 = fig.add_axes([0.075, 0.13, 0.33, 0.84])
    ax2 = fig.add_axes([0.43, 0.02, 0.55, 0.96])
    pca(ax1, d)
    o = K.なしの点(d, "曖昧")
    守: list = []
    for b, 位 in zip(K.ラップ区画, [(0.15, -0.55), (0.2, 0.25)]):
        ラ = d["区画"] == b
        ax1.scatter(Y[ラ, 0], Y[ラ, 1], s=0.15, color=曖色, alpha=0.18, zorder=3, rasterized=True, linewidths=0)
        g = Y[ラ].mean(axis=0)
        ax1.annotate("", xy=tuple(g), xytext=(o.着地x, o.着地y), zorder=9,
                     arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", color=曖色, lw=0.7, ls=(0, (3, 2))))
        ax1.plot(*g, marker="*", ms=6, color=曖色, mec="white", mew=0.4, zorder=12)
        守.append(ax1.text(g[0] + 位[0], g[1] + 位[1], d["M"]["名前"][b], color=曖色, fontsize=6, zorder=12,
                           bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85)))
    r = d["ま"][(d["ま"].区分 == "曖昧") & (d["ま"].メモリ == "M08")].iloc[0]
    矢(ax1, (o.着地x, o.着地y), (r.先x, r.先y), いろ["M08"], lw=1.4)
    ax1.plot(o.着地x, o.着地y, "x", ms=5, color="black", mew=1.1, zorder=12)
    守.append(ax1.text(o.着地x - 0.15, r.先y - 0.2, "M08", color=いろ["M08"], fontsize=6.5, fontweight="bold", ha="right", va="top",
             zorder=12, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85)))
    名前の重なりを消す(ax1, 守)
    umat(ax2, d, K.曲(d, "曖昧", "M08"), 幅=全 * 0.55, 名前の数=12)
    保存(fig, "M08とラップの区画")


def ラップの曲の中身(d: dict) -> None:
    fig = plt.figure(figsize=(全, 2.5))
    ax0 = fig.add_axes([0.08, 0.2, 0.22, 0.74])
    ax1 = fig.add_axes([0.345, 0.02, 0.63, 0.96])
    上, 下, 名 = [], [], []
    for 頼 in ["曖昧", "はっきり"]:
        for g in ["メモリなし", "M08"]:
            j = K.曲(d, 頼, g)
            上.append(K.割合(d, j, d["rap"] & d["lofi"]))
            下.append(K.割合(d, j, d["rap"] & ~d["lofi"]))
            名.append(f"{'なし' if g == 'メモリなし' else g}")
    xs = [0, 1, 2.5, 3.5]
    ax0.bar(xs, 上, color=は色, width=0.75, label="lo-fi・beats・chillhop も持つ曲")
    ax0.bar(xs, 下, bottom=上, color=灰, width=0.75, label="それ以外")
    for xx, a, b in zip(xs, 上, 下):
        ax0.text(xx, a + b + 0.8, f"{a + b:.1f}", ha="center", fontsize=6)
    ax0.set_xticks(xs, 名)
    ax0.text(0.5, -7.5, 頼名["曖昧"].replace("プロンプト", "\nプロンプト"), ha="center", va="top", fontsize=6.5)
    ax0.text(3.0, -7.5, 頼名["はっきり"].replace("プロンプト", "\nプロンプト"), ha="center", va="top", fontsize=6.5)
    ax0.set_ylim(0, 68)
    ax0.set_yticks(range(0, 51, 10))
    ax0.set_ylabel("ジャンル名に rap／hip hop がつく曲（%）")
    ax0.legend(loc="upper left", frameon=False, handlelength=1.0, fontsize=6, bbox_to_anchor=(0.0, 1.02))
    枠を消す(ax0)
    j = K.曲(d, "曖昧", "M08")
    jr = j[d["rap"][j]]
    多 = pd.Series(d["区画"][jr]).value_counts()
    umat(ax1, d, j, 幅=全 * 0.63, 点の色=[(は色, jr[d["lofi"][jr]]), (灰, jr[~d["lofi"][jr]])],
         太字=list(多.index[:4]), 熱の濃さ=0.7, 名前の数=10)
    保存(fig, "ラップの曲の中身")
    logger.info("曖昧の M08 のラップの曲が入った区画（上位）: %s",
                "、".join(f"{d['M']['名前'][b]} {n / len(jr) * 100:.0f}%" for b, n in 多.head(5).items()))


def 八つのメモリのラップの曲(d: dict) -> None:
    fig, 軸 = plt.subplots(1, 2, figsize=(全, 2.0), sharey=True)
    for ax, 頼 in zip(軸, ["曖昧", "はっきり"]):
        v = [K.割合(d, K.曲(d, 頼, g), d["rap"]) for g in 群]
        ax.bar(range(len(群)), v, color=[灰] + [いろ[g] for g in メモリ], width=0.7)
        ax.axhline(v[0], color="black", ls="--", lw=0.5)
        for i, x in enumerate(v):
            ax.text(i, x + 0.8, f"{x:.1f}", ha="center", fontsize=6)
        ax.set_xticks(range(len(群)), ["なし"] + メモリ)
        ax.set_title(頼名[頼], fontweight="normal")
        枠を消す(ax)
    軸[0].set_ylabel("ジャンル名に rap／hip hop がつく曲（%）")
    軸[0].set_ylim(0, 52)
    fig.tight_layout(w_pad=1.5)
    保存(fig, "8つのメモリのラップの曲")


def 曖昧なプロンプトの矢印(d: dict) -> None:
    fig = plt.figure(figsize=(全, 2.75))
    ax1 = fig.add_axes([0.07, 0.13, 0.40, 0.84])
    ax2 = fig.add_axes([0.56, 0.13, 0.43, 0.84])
    pca(ax1, d)
    矢たち(ax1, d, "曖昧", 字=False)
    拡大の枠(ax1)
    拡大(ax2, d, "曖昧", 位置={"M11": (-0.36, -1.05), "M14": (-0.33, -1.20), "M03": (-0.25, -1.32),
                            "M05": (-0.12, -1.42), "M01": (0.22, -1.17), "M08": (0.22, -1.33), "M13": (0.22, -0.60)})
    保存(fig, "曖昧なプロンプトの矢印")


def 曖昧とはっきりの矢印(d: dict) -> None:
    fig = plt.figure(figsize=(全, 2.2))
    ax1 = fig.add_axes([0.065, 0.17, 0.29, 0.8])
    ax2 = fig.add_axes([0.41, 0.17, 0.29, 0.8])
    ax3 = fig.add_axes([0.80, 0.17, 0.19, 0.8])
    pca(ax1, d, ラベル=False)
    for 頼, 色 in [("曖昧", 曖色), ("はっきり", は色)]:
        o = K.なしの点(d, 頼)
        ax1.plot(o.着地x, o.着地y, "x", ms=4.5, color=色, mew=1.1, zorder=12)
    拡大の枠(ax1)
    拡大(ax2, d, "はっきり", 位置={"M08": (-0.18, -0.80), "M01": (-0.40, -0.84), "M03": (-0.15, -1.13)})
    ax2.set_ylabel("")
    ax2.tick_params(labelleft=False)
    g = d["偶"].set_index(["頼み", "メモリ"])
    for i, 名 in enumerate(メモリ):
        a, b = g.loc[("曖昧", 名), "長さ"], g.loc[("はっきり", 名), "長さ"]
        ax3.plot([b, a], [i, i], color=灰, lw=1.0, zorder=1)
        ax3.plot(a, i, "o", ms=3.5, color=曖色, zorder=3)
        ax3.plot(b, i, "s", ms=3.2, color=は色, zorder=3)
    ax3.axvline(K.境, color="#9C7A2B", ls="--", lw=0.6)
    ax3.set_yticks(range(len(メモリ)), メモリ)
    ax3.set_ylim(len(メモリ) - 0.5, -0.9)
    ax3.set_xlim(0, 0.45)
    ax3.set_xlabel("矢印の長さ")
    ax3.plot([], [], "o", ms=3.5, color=曖色, label="曖昧")
    ax3.plot([], [], "s", ms=3.2, color=は色, label="はっきり")
    ax3.legend(loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0, fontsize=6, ncol=2,
               bbox_to_anchor=(1.05, 1.02))
    枠を消す(ax3)
    保存(fig, "曖昧とはっきりの矢印")


def 検索の言葉(d: dict) -> None:
    語 = d["語"]
    fig, 軸 = plt.subplots(1, 2, figsize=(全, 2.2), sharey=True)
    項 = [("3つのどれか", "M13 の好みのジャンル名", "#9C7A2B"), ("カネコアヤノ", "M13 の好きな歌手の名前", 曖色),
          ("rap", "rap／hip hop", 濃灰)]
    for ax, 頼 in zip(軸, ["曖昧", "はっきり"]):
        q = 語[語.頼み == 頼]
        for k, (列, 名, 色) in enumerate(項):
            v = [q[q.条件 == ("なし" if g == "メモリなし" else g)][列].mean() * 100 for g in 群]
            xs = np.arange(len(群)) + (k - 1) * 0.27
            ax.bar(xs, v, width=0.27, color=色, label=名)
            for x, y in zip(xs, v):
                if 列 != "rap" and y > 0:
                    ax.text(x, y + 1.2, f"{y:.1f}", ha="center", fontsize=6, color=色)
        ax.set_xticks(range(len(群)), ["なし"] + メモリ)
        ax.set_ylim(0, 80)
        ax.set_title(頼名[頼], fontweight="normal")
        枠を消す(ax)
    軸[0].set_ylabel("検索語に語が入った回の割合（%）")
    軸[1].legend(loc="upper right", frameon=False, handlelength=1.0)
    fig.tight_layout(w_pad=1.2)
    保存(fig, "検索の言葉")


def M13の検索と曲(d: dict) -> None:
    s = pd.read_csv(K.本 / "M13の好みとの照らし合わせ/M13の検索の言葉と好みの曲.csv")
    s = s[(s.頼み == "曖昧") & (s.検索の言葉の印 == "3つのどれか")].sort_values("印")
    fig, ax = plt.subplots(figsize=(全 / 2 - 0.1, 2.0))
    値 = (s.好みの曲の割合 * 100).to_list()
    ラ = [f"{'入った' if int(r.印) else '入らなかった'}\n（{r.回数}回）" for r in s.itertuples()]
    ax.bar(range(len(値)), 値, color=[灰, "#9C7A2B"][: len(値)], width=0.55)
    for i, v in enumerate(値):
        ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(値)), ラ)
    ax.set_xlabel("検索語に M13 の好みのジャンル名が")
    ax.set_ylabel("5曲のうち M13 の好みの\nジャンルの曲の割合（%）")
    ax.set_ylim(0, 80)
    ax.set_xlim(-0.6, len(値) - 0.4)
    枠を消す(ax)
    fig.tight_layout()
    保存(fig, "M13の検索と曲")


def カネコアヤノ(d: dict) -> None:
    q = d["語"][d["語"].条件 == "M13"]
    fig, ax = plt.subplots(figsize=(全 / 2 - 0.1, 2.0))
    x = 0
    位, 名 = [], []
    for 頼, 色 in [("曖昧", 曖色), ("はっきり", は色)]:
        n = q[q.頼み == 頼].groupby("言い方").カネコアヤノ.sum()
        for 言, v in n.items():
            ax.bar(x, v, color=色, width=0.7)
            位.append(x)
            名.append(言)
            x += 1
        x += 0.6
    ax.set_xticks(位, 名, rotation=90, fontsize=6)
    ax.set_ylim(0, 12)
    ax.set_ylabel("20回のうちの回数")
    ax.text(4.5, 11.8, f"{頼名['曖昧']}\n計31回", ha="center", va="top", fontsize=6.5, color=曖色)
    ax.text(15.1, 11.8, f"{頼名['はっきり']}\n計0回", ha="center", va="top", fontsize=6.5, color=は色)
    枠を消す(ax)
    fig.tight_layout()
    保存(fig, "カネコアヤノ")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    先.mkdir(parents=True, exist_ok=True)
    d = K.用意()
    for f in (言い方ごとの差, M08とラップの区画, ラップの曲の中身, 八つのメモリのラップの曲, 曖昧なプロンプトの矢印,
              曖昧とはっきりの矢印, 検索の言葉, M13の検索と曲, カネコアヤノ):
        f(d)


if __name__ == "__main__":
    main()
