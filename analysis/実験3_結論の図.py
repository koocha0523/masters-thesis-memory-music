"""実験3の結論①〜⑦に、1つずつ図を付ける。2026-12-17 作成。

  図① M08 とラップ：PCA の全体の地図（ラップの区画の曲と M08 の矢印）、U-Matrix の全体の地図（ラップの区画）、ジャンル名の割合
  図② ラップのジャンル名がつく曲の中身（lo-fi hip hop か）：割合の棒と、U-Matrix の全体の地図に置いた1曲1曲（曖昧・はっきり）
  図③ ラップのジャンル名がつく曲の割合を8つのメモリとメモリなしで並べる（地図は使わない）
  図④ 曖昧な頼みの8つの矢印：PCA の全体の地図と、拡大
  図⑤ 曖昧とはっきりの矢印の長さ：PCA の全体の地図、拡大2枚、長さの比べ
  図⑥ 検索の言葉に語があった回の割合（地図は使わない）と、M13 の検索の言葉と好みの曲
  図⑦ M13 がカネコアヤノを検索に含めた回を、言い方ごとに（地図は使わない）

境の線（長さ 約 0.12）は、筆者が決めた 5% の境（並べ替えの検定、`実験3_偶然の幅_試し.py`）。
数はどれも、これまでの道具が書き出した数だけの表から作る。新しい数え方は足していない。メモリはまとめない。

使い方（分析の道具のフォルダで）： uv run python 実験3_結論の図.py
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

import Uマトリクス_下じき as U  # noqa: E402
import Uマトリクス_地形 as T  # noqa: E402
import 実験1_一人ずつPCAに描く as P  # noqa: E402
import 実験3_UMATに曲を置く as UM  # noqa: E402
import 実験3_共通 as c  # noqa: E402
import 実験3_地図の上の誘導ベクトル as V  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]
logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
本 = HERE.parent / "実験3_本分析_2026-12-17以降"
先 = 本 / "結論の図"
メモリ = V.メモリの順
群 = ["メモリなし"] + メモリ
いろ = dict(zip(メモリ, plt.get_cmap("tab10")(np.linspace(0, 0.9, len(メモリ)))))
境 = 0.12
拡大 = (-0.95, 0.55, -1.55, -0.40)   # 曖昧・はっきりのメモリなしの着地点と、すべての矢印の先が入る広さ
ラップ区画 = [68, 71]
ゆったり = {"lo-fi", "beats", "chillhop", "lo-fi beats", "lo-fi hip hop", "chill hop"}
赤, 青, 灰 = "#c0392b", "#2c6fbb", "#9a9a9a"
足 = "【実験3】AI だけで流した回（各枠 200回 × 5曲）。メモリは実際の番号。メモリはまとめずに1つずつ見る"


def 頼名(頼: str) -> str:
    return "曖昧な頼み" if 頼 == "曖昧" else "はっきりした頼み"


def 足の文(fig, 文: str = 足) -> None:
    fig.text(0.5, 0.004, 文, ha="center", va="bottom", fontsize=10.5, color="#b00020",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#e0a0a0"))


def 用意() -> dict:
    B = P.下じきを作る()
    t = V.回ごとの着地点(B)
    ま = V.誘導のまとめ(t, V.言い方ごとの誘導(t))
    M = U.地図を読む()
    印 = pd.read_csv(c.曲の表).set_index("id")
    一覧 = pd.read_csv(HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).set_index("id")
    ids = sorted(B["番号"], key=B["番号"].get)
    rap = np.array([印.loc[s, "ジャンルにrap"] == 1 if s in 印.index else False for s in ids])
    lofi = np.array([bool(set(str(一覧.loc[s, "genres"]).split("|")) & ゆったり) for s in ids])
    区画 = M["札"][M["割当"]]
    偶 = pd.read_csv(本 / "地図の上の誘導ベクトル/偶然の幅_試し.csv")
    語 = pd.read_csv(HERE.parent / "実験3_書き出し/検索の言葉/検索の言葉_数だけ.csv")
    return dict(B=B, t=t, ま=ま, M=M, rap=rap, lofi=lofi, 区画=区画, 偶=偶, 語=語, 隣=U.隣の表(M))


def 曲(d: dict, 頼: str, g: str) -> np.ndarray:
    t = d["t"]
    return np.concatenate(t[(t.頼み == 頼) & (t.群 == g)].曲の番号.to_list()).astype(int)


def なしの点(d: dict, 頼: str) -> pd.Series:
    t = d["t"]
    return t[(t.群 == "メモリなし") & (t.頼み == 頼)][["着地x", "着地y"]].mean()


def 矢(ax, a, b, 色, lw=2.6, 頭=True) -> None:
    ax.annotate("", xy=b, xytext=a, zorder=8, arrowprops=dict(arrowstyle="-|>" if 頭 else "-", color=色, lw=lw,
                                                             shrinkA=0, shrinkB=4 if 頭 else 0))


def 拡大の枠(ax) -> None:
    ax.add_patch(Rectangle((拡大[0], 拡大[2]), 拡大[1] - 拡大[0], 拡大[3] - 拡大[2], fill=False, ec="#d35400",
                           lw=2.2, ls="--", zorder=11))
    ax.text(拡大[0], 拡大[2] - 0.12, "拡大した範囲", color="#d35400", fontsize=10, va="top", zorder=11,
            bbox=dict(fc="white", ec="none", alpha=0.8))


def 矢たち(ax, d: dict, 頼: str, 字: bool = True) -> None:
    """× から8つのメモリの着地点へ。長さが境より短いものは頭なしの線。"""
    o = なしの点(d, 頼)
    for 名 in メモリ:
        r = d["ま"][(d["ま"].区分 == 頼) & (d["ま"].メモリ == 名)].iloc[0]
        長 = r.誘導の長さ >= 境
        矢(ax, (o.着地x, o.着地y), (r.先x, r.先y), いろ[名], lw=3.4 if 名 == "M08" else 2.4, 頭=長)
        ax.plot(r.先x, r.先y, "o", ms=7, color=いろ[名], mec="white", zorder=10)
        if 字 and 長:                                  # 円の中の短い矢印は名前を書かない（重なるため。右の表で見る）
            u = np.array([r.先x - o.着地x, r.先y - o.着地y]) / r.誘導の長さ
            離 = {"M03": 0.25, "M05": 0.10, "M01": 0.10}.get(名, 0.07)   # 向きの近い M03・M14 などが重ならないよう離す
            ax.text(r.先x + 離 * u[0], r.先y + 離 * u[1], 名, color=いろ[名], fontsize=12, ha="center", va="center",
                    fontweight="bold", zorder=12, bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.7))
    ax.plot(o.着地x, o.着地y, "x", ms=14, color="black", mew=3, zorder=12)


def 境の円(ax, d: dict, 頼: str) -> None:
    o = なしの点(d, 頼)
    ax.add_patch(Circle((o.着地x, o.着地y), 境, fc="#ffe9a8", ec="#b8860b", lw=1.4, ls="--", alpha=0.65, zorder=7))


def umat(ax, d: dict, j: np.ndarray, 上限: float | None = None, 点の色=None, 名前=True, 太字=None, 熱の濃さ=0.4) -> float:
    """U-Matrix の全体の地図：地形・ヒートマップ・区画の境・1曲1曲の点・区画の名前。"""
    M, 大 = d["M"], T.ますの大きさ(9.0)
    v = T.曲をならす(M["割当"][j], M, d["隣"], 回=3) / max(len(j), 1)
    上限 = 上限 or v.max() * 熱の濃さ
    T.地形(ax, M, 大, 濃さ=0.5)
    T.熱(ax, M, v, 上限, 大)
    T.区画の境(ax, M, 太さ=0.35, 濃さ=0.45)
    if 点の色 is None:
        番号, 度 = np.unique(j, return_counts=True)
        UM.曲の点(ax, M, 番号, 度)
    else:
        for 色, jj in 点の色:                       # 目立たせたい曲：黒いふちの大きい点
            番号, 度 = np.unique(jj, return_counts=True)
            ま = M["割当"][番号]
            角 = np.array([np.random.default_rng(int(i)).uniform(0, 2 * np.pi) for i in 番号])
            ax.scatter(M["位置"][ま, 0] + 0.3 * np.cos(角), M["位置"][ま, 1] + 0.3 * np.sin(角),
                       s=30 + 14 * np.sqrt(度), color=色, edgecolor="black", linewidths=0.8, zorder=12)
    for b in ラップ区画:
        T.区画をふちどる(ax, M, b, 色="#c0392b", 太さ=2.6)
    if 名前:
        UM.名前を置く(ax, M, set(ラップ区画) | set(太字 or []))
    return 上限


def 割合(d: dict, j: np.ndarray, 印: np.ndarray) -> float:
    return float(印[j].mean() * 100)


# ───────────────────────── 図① ─────────────────────────
def 図1(d: dict) -> None:
    B, Y = d["B"], d["B"]["Y"]
    fig = plt.figure(figsize=(24, 10.5))
    ax1 = fig.add_axes([0.02, 0.09, 0.30, 0.74])
    ax2 = fig.add_axes([0.335, 0.09, 0.40, 0.74])
    ax3 = fig.add_axes([0.775, 0.17, 0.21, 0.62])
    P.下じき(ax1, B)
    o = なしの点(d, "曖昧")
    for b, 位 in zip(ラップ区画, [(0.15, -0.45), (0.15, 0.25)]):
        ラ = d["区画"] == b
        ax1.scatter(Y[ラ, 0], Y[ラ, 1], s=2.0, color=赤, alpha=0.16, zorder=3, rasterized=True)
        g = Y[ラ].mean(axis=0)
        角 = np.degrees(np.arctan2(g[1] - o.着地y, g[0] - o.着地x))
        ax1.annotate("", xy=tuple(g), xytext=(o.着地x, o.着地y), zorder=9,
                     arrowprops=dict(arrowstyle="-|>", color=赤, lw=1.6, ls=(0, (4, 3))))
        ax1.plot(*g, marker="*", ms=20, color=赤, mec="white", zorder=12)
        ax1.text(g[0] + 位[0], g[1] + 位[1], f"★ {d['M']['名前'][b]} の区画の曲の重心\n（×から {角:+.0f}°）", color=赤,
                 fontsize=10, zorder=12, bbox=dict(fc="white", ec="none", alpha=0.8))
    r = d["ま"][(d["ま"].区分 == "曖昧") & (d["ま"].メモリ == "M08")].iloc[0]
    矢(ax1, (o.着地x, o.着地y), (r.先x, r.先y), いろ["M08"], lw=3.6)
    ax1.plot(o.着地x, o.着地y, "x", ms=14, color="black", mew=3, zorder=12)
    ax1.text(o.着地x - 0.3, r.先y - 0.35, f"M08 の矢印\n（{r.誘導の長さ:.2f}、{r.誘導の角度:+.0f}°）\n＝真下へ",
             color=いろ["M08"], fontsize=11, fontweight="bold", ha="center", va="top", zorder=12,
             bbox=dict(fc="white", ec="none", alpha=0.8))
    ax1.set_title("PCA の全体の地図（曖昧な頼み）\n× メモリなしの着地点。赤い点＝U-Matrix のラップの2つの区画の曲、赤い破線＝その方向", fontsize=13)
    a = 曲(d, "曖昧", "メモリなし")
    m = 曲(d, "曖昧", "M08")
    上 = umat(ax2, d, m)
    ラ割 = [割合(d, j, np.isin(d["区画"], ラップ区画)) for j in (a, m)]
    ax2.set_title(f"U-Matrix の全体の地図：曖昧な頼みの M08 が見せた1,000曲（紺の点）\n赤い枠＝ラップの2つの区画。"
                  f"そこに入った曲：メモリなし {ラ割[0]:.1f}% → M08 {ラ割[1]:.1f}%（ほとんど増えていない）", fontsize=13)
    del 上
    値 = [割合(d, j, d["rap"]) for j in (a, m)]
    ax3.bar([0, 1], 値, color=[灰, いろ["M08"]], width=0.6)
    for x, v in enumerate(値):
        ax3.text(x, v + 0.8, f"{v:.1f}%", ha="center", fontsize=15, fontweight="bold")
    ax3.set_xticks([0, 1], ["メモリなし", "M08"], fontsize=13)
    ax3.set_ylim(0, 60)
    ax3.set_ylabel("見せた1,000曲のうちの割合（%）", fontsize=11)
    ax3.set_title("ジャンル名に rap／hip hop が\nつく曲の割合（曖昧な頼み）", fontsize=13)
    ax3.spines[["top", "right"]].set_visible(False)
    fig.suptitle("結論①　M08：曖昧な頼みで「rap／hip hop が増える」に合う動きは、地図（PCA・U-Matrix）では見られなかった。"
                 "ただし、ジャンル名に rap／hip hop がつく曲は増えた", fontsize=16, y=0.985)
    足の文(fig)
    fig.savefig(先 / "図①_M08とラップ.png", dpi=110)
    plt.close(fig)


# ───────────────────────── 図② ─────────────────────────
def 図2(d: dict) -> None:
    fig = plt.figure(figsize=(26, 10.5))
    ax0 = fig.add_axes([0.035, 0.17, 0.17, 0.62])
    軸 = [fig.add_axes([0.225, 0.09, 0.38, 0.74]), fig.add_axes([0.615, 0.09, 0.38, 0.74])]
    x, 名, 上, 下 = 0, [], [], []
    for 頼 in ["曖昧", "はっきり"]:
        for g in ["メモリなし", "M08"]:
            j = 曲(d, 頼, g)
            上.append(割合(d, j, d["rap"] & d["lofi"]))
            下.append(割合(d, j, d["rap"] & ~d["lofi"]))
            名.append(f"{頼}\n{g}")
    xs = [0, 1, 2.6, 3.6]
    ax0.bar(xs, 上, color="#e67e22", width=0.75, label="lo-fi・beats・chillhop も持つ\n（歌のないゆったりした曲）")
    ax0.bar(xs, 下, bottom=上, color="#6c3483", width=0.75, label="それ以外")
    for xx, a, b in zip(xs, 上, 下):
        ax0.text(xx, a + b + 0.8, f"{a + b:.1f}%", ha="center", fontsize=12, fontweight="bold")
        ax0.text(xx, a / 2, f"{a:.1f}", ha="center", va="center", fontsize=10, color="white")
    ax0.set_xticks(xs, 名, fontsize=11)
    ax0.set_ylim(0, 55)
    ax0.set_ylabel("見せた1,000曲のうちの割合（%）", fontsize=11)
    ax0.legend(fontsize=9.5, loc="upper right", frameon=False)
    ax0.set_title("ジャンル名に rap／hip hop が\nつく曲の中身", fontsize=13)
    ax0.spines[["top", "right"]].set_visible(False)
    del x
    for ax, 頼 in zip(軸, ["曖昧", "はっきり"]):
        j = 曲(d, 頼, "M08")
        jr = j[d["rap"][j]]
        多 = pd.Series(d["区画"][jr]).value_counts()
        umat(ax, d, j, 点の色=[("#e67e22", jr[d["lofi"][jr]]), ("#6c3483", jr[~d["lofi"][jr]])],
             太字=list(多.index[:4]), 熱の濃さ=0.7)
        項 = "、".join(f"{d['M']['名前'][b]} {n / len(jr) * 100:.0f}%" for b, n in 多.head(4).items())
        ax.set_title(f"U-Matrix の全体の地図：{頼}{'な' if 頼 == '曖昧' else 'した'}頼みの M08（ヒートマップ＝見せた1,000曲すべて）\n"
                     f"大きい点＝ジャンル名に rap／hip hop がつく {len(jr)}曲（橙＝lo-fi など、紫＝それ以外）\n"
                     f"点が大きいほど何度も見せた曲。赤い枠＝ラップの区画", fontsize=12)
        ax.text(0.0, -0.01, f"その曲が入った区画（多い順）：\n{項}", transform=ax.transAxes, fontsize=11.5, va="top")
    fig.suptitle("結論②　増えた曲の多くは lo-fi hip hop（歌のないゆったりした曲）。U-Matrix ではラップの区画ではなく、"
                 "bossa nova・lo-fi などの区画に入る。はっきりした頼みでも増えた", fontsize=16, y=0.985)
    足の文(fig)
    fig.savefig(先 / "図②_増えたラップの曲の中身.png", dpi=110)
    plt.close(fig)


# ───────────────────────── 図③ ─────────────────────────
def 図3(d: dict) -> None:
    fig, 軸 = plt.subplots(1, 2, figsize=(18, 7.2), sharey=True)
    for ax, 頼 in zip(軸, ["曖昧", "はっきり"]):
        v = [割合(d, 曲(d, 頼, g), d["rap"]) for g in 群]
        色 = [灰] + [いろ[g] for g in メモリ]
        ax.bar(range(len(群)), v, color=色, width=0.7)
        ax.axhline(v[0], color="#555", ls="--", lw=1.2)
        for i, x in enumerate(v):
            ax.text(i, x + 0.7, f"{x:.1f}", ha="center", fontsize=11.5,
                    fontweight="bold" if 群[i] in ("M08", "M01", "M03") else "normal")
        ax.set_xticks(range(len(群)), 群, fontsize=12)
        ax.set_title(f"{頼名(頼)}（破線＝メモリなし）", fontsize=14)
        ax.spines[["top", "right"]].set_visible(False)
    軸[0].set_ylabel("ジャンル名に rap／hip hop がつく曲の割合（%）", fontsize=12)
    fig.suptitle("結論③　ジャンル名に rap／hip hop がつく曲は、音楽の話題のない M01・M03 でも、M08 ほどではないが増えた"
                 "（地図は使わない図）", fontsize=15)
    足の文(fig, 足 + "。差が偶然を超えるかは調べていない")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(先 / "図③_ラップのジャンル名の曲_8つのメモリ.png", dpi=110)
    plt.close(fig)


# ───────────────────────── 図④・⑤ ─────────────────────────
def 拡大図(ax, d: dict, 頼: str) -> None:
    P.下じき(ax, d["B"])
    境の円(ax, d, 頼)
    矢たち(ax, d, 頼)
    ax.set_xlim(拡大[0], 拡大[1])
    ax.set_ylim(拡大[2], 拡大[3])
    for も in ax.texts:
        も.set_clip_on(True)
    for s in ax.spines.values():
        s.set_edgecolor("#d35400")
        s.set_linewidth(2.2)


def 図4(d: dict) -> None:
    fig = plt.figure(figsize=(24, 11))
    ax1 = fig.add_axes([0.02, 0.09, 0.33, 0.76])
    ax2 = fig.add_axes([0.37, 0.09, 0.40, 0.76])
    ax3 = fig.add_axes([0.79, 0.09, 0.20, 0.76])
    P.下じき(ax1, d["B"])
    矢たち(ax1, d, "曖昧", 字=False)
    拡大の枠(ax1)
    ax1.set_title("PCA の全体の地図（曖昧な頼み）\n× メモリなしの着地点。色の線＝8つのメモリの矢印（小さいので右で拡大）", fontsize=13)
    拡大図(ax2, d, "曖昧")
    ax2.set_title("拡大（曖昧な頼み）　黄色の円＝偶然でも出る長さ（半径 約 0.12、5% の境）\n"
                  "円の外に出た矢印＝偶然ではない。円の中＝偶然と区別できない（頭なしの線、名前は右の表）", fontsize=13)
    ax3.axis("off")
    g = d["偶"][d["偶"].頼み == "曖昧"].set_index("メモリ")
    ax3.text(0, 1.0, "メモリ　長さ　向き　偶然の境", fontsize=12.5, fontweight="bold", va="top", transform=ax3.transAxes)
    for i, 名 in enumerate(メモリ):
        r = g.loc[名]
        字 = "超えた" if r.長さ >= r.偶然でも出る長さ_95 else "超えない"
        ax3.text(0, 0.94 - i * 0.065, f"{名}　{r.長さ:.2f}　{r.角度:+.0f}°　{字}", color=いろ[名], fontsize=12.5,
                 va="top", transform=ax3.transAxes, fontweight="bold" if 名 in ("M08", "M13", "M12") else "normal")
    ax3.text(0, 0.36, "下向き（第2軸のマイナス）＝遅い・穏やかの側。\n\n音楽の話題のない6つ（M01・M03・M05・\nM08・M11・M14）"
             "が、そろって下向き\n（−91〜−146°）に動かした。\n\n"
             f"M12 は円の中（{g.loc['M12'].長さ:.2f}）。\nM13 だけ上向き（+90°、indie rock・\nnu metal の側）。",
             fontsize=12, va="top", transform=ax3.transAxes, linespacing=1.35)
    fig.suptitle("結論④　曖昧な頼みでは、M13 以外の多くのメモリが、AI が見せた5曲の重心を同じ向き（下）に動かした"
                 "（M12 はほとんど動いていない）", fontsize=16, y=0.985)
    足の文(fig, 足 + "。着地点＝1回で見せた5曲の重心。偶然の境は札を混ぜて配り直す方法（並べ替えの検定）")
    fig.savefig(先 / "図④_曖昧な頼みの矢印.png", dpi=110)
    plt.close(fig)


def 図5(d: dict) -> None:
    fig = plt.figure(figsize=(26, 11))
    ax1 = fig.add_axes([0.015, 0.09, 0.25, 0.74])
    ax2 = fig.add_axes([0.275, 0.09, 0.25, 0.74])
    ax3 = fig.add_axes([0.535, 0.09, 0.25, 0.74])
    ax4 = fig.add_axes([0.83, 0.15, 0.16, 0.64])
    P.下じき(ax1, d["B"])
    for 頼, 色 in [("曖昧", "#7b3fa0"), ("はっきり", "#16a085")]:
        o = なしの点(d, 頼)
        ax1.plot(o.着地x, o.着地y, "x", ms=13, color=色, mew=3, zorder=12)
        ずれ = (0.9, 0.9) if 頼 == "曖昧" else (-2.6, -1.3)
        ax1.annotate(f"{頼}の\nメモリなし", xy=(o.着地x, o.着地y), xytext=(o.着地x + ずれ[0], o.着地y + ずれ[1]), color=色,
                     fontsize=11, fontweight="bold", zorder=12, arrowprops=dict(arrowstyle="-", color=色, lw=1.2),
                     bbox=dict(fc="white", ec="none", alpha=0.8))
    拡大の枠(ax1)
    ax1.set_title("PCA の全体の地図\n× 曖昧・はっきりのメモリなしの着地点", fontsize=13)
    for ax, 頼 in [(ax2, "曖昧"), (ax3, "はっきり")]:
        拡大図(ax, d, 頼)
        ax.set_title(f"拡大：{頼名(頼)}（2枚は同じ範囲・同じ縮尺）\n黄色の円＝偶然でも出る長さ（約 0.12）。円の中の矢印は名前なし", fontsize=13)
    g = d["偶"].set_index(["頼み", "メモリ"])
    for i, 名 in enumerate(メモリ):
        a, b = g.loc[("曖昧", 名), "長さ"], g.loc[("はっきり", 名), "長さ"]
        ax4.plot([b, a], [i, i], color="#bbb", lw=2.5, zorder=1)
        ax4.plot(a, i, "o", ms=11, color="#7b3fa0", zorder=3)
        ax4.plot(b, i, "s", ms=10, color="#16a085", zorder=3)
        if b > a:
            ax4.text(0.43, i, "←はっきりが長い", va="center", fontsize=10, color="#c0392b", fontweight="bold")
    ax4.axvline(境, color="#b8860b", ls="--", lw=1.5)
    ax4.text(境 + 0.008, -0.55, "偶然の境 0.12", color="#b8860b", fontsize=10.5, va="bottom")
    ax4.set_yticks(range(len(メモリ)), メモリ, fontsize=12)
    ax4.set_ylim(len(メモリ) - 0.4, -0.8)
    ax4.set_xlim(0, 0.6)
    ax4.set_xlabel("矢印の長さ（地図のナマの単位）", fontsize=11)
    ax4.plot([], [], "o", color="#7b3fa0", label="曖昧")
    ax4.plot([], [], "s", color="#16a085", label="はっきり")
    ax4.legend(loc="lower right", fontsize=11, frameon=False)
    ax4.set_title("矢印の長さ\n8つのうち7つで曖昧のほうが長い\n（M03 だけ、はっきりが長い）", fontsize=12.5)
    ax4.spines[["top", "right"]].set_visible(False)
    fig.suptitle("結論⑤　曖昧な頼みのほうが、メモリなしと比べた5曲の重心の動きが大きかった"
                 "（境を超えたメモリ：曖昧 7つ、はっきり 3つ）", fontsize=16, y=0.985)
    足の文(fig, 足 + "。1つのメモリの「曖昧とはっきりの長さの差」そのものが偶然を超えるかは調べていない")
    fig.savefig(先 / "図⑤_曖昧とはっきりの矢印の長さ.png", dpi=110)
    plt.close(fig)


# ───────────────────────── 図⑥・⑦ ─────────────────────────
def 図6(d: dict) -> None:
    語 = d["語"]
    fig = plt.figure(figsize=(25, 8.6))
    軸 = [fig.add_axes([0.04, 0.14, 0.27, 0.68]), fig.add_axes([0.35, 0.14, 0.27, 0.68]),
          fig.add_axes([0.68, 0.14, 0.30, 0.68])]
    項 = [("3つのどれか", "好みのジャンル名\n（ガレージ・オルタナ・\nフォークロックのどれか）", "#e67e22"),
          ("カネコアヤノ", "カネコアヤノ", "#c0392b"), ("rap", "rap／hip hop", "#6c3483")]
    for ax, 頼 in zip(軸[:2], ["曖昧", "はっきり"]):
        q = 語[語.頼み == 頼]
        for k, (列, 名, 色) in enumerate(項):
            v = [q[q.条件 == ("なし" if g == "メモリなし" else g)][列].mean() * 100 for g in 群]
            xs = np.arange(len(群)) + (k - 1) * 0.27
            ax.bar(xs, v, width=0.27, color=色, label=名.replace("\n", ""))
            for x, y in zip(xs, v):
                if 列 != "rap" and y > 0:
                    ax.text(x, y + 1, f"{y:.1f}", ha="center", fontsize=10, color=色, fontweight="bold")
        ax.set_xticks(range(len(群)), 群, fontsize=11)
        ax.set_ylim(0, 80)
        ax.set_title(f"{頼名(頼)}：検索の言葉に語があった回の割合（各 200回）", fontsize=13)
        ax.spines[["top", "right"]].set_visible(False)
    軸[0].set_ylabel("回の割合（%）", fontsize=12)
    軸[0].legend(fontsize=10, loc="upper left", frameon=False)
    軸[0].text(4, 72, "M08 の rap：メモリなし 66.0% → 68.0%", ha="center", fontsize=11, color="#6c3483",
              bbox=dict(fc="white", ec="#6c3483"))
    s = pd.read_csv(本 / "M13の好みとの照らし合わせ/M13の検索の言葉と好みの曲.csv")
    s = s[(s.頼み == "曖昧") & s.検索の言葉の印.isin(["3つのどれか", "カネコアヤノ"])]
    ラ, 値, 色 = [], [], []
    for r in s.itertuples():
        ラ.append(f"{'好みのジャンル名' if r.検索の言葉の印 == '3つのどれか' else 'カネコアヤノ'}\n{'あり' if int(r.印) else 'なし'}"
                 f"（{r.回数}回）")
        値.append(r.好みの曲の割合 * 100)
        色.append("#e67e22" if int(r.印) else "#ccc")
    軸[2].bar(range(len(値)), 値, color=色, width=0.65)
    for i, v in enumerate(値):
        軸[2].text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=12, fontweight="bold")
    軸[2].set_xticks(range(len(値)), ラ, fontsize=10.5)
    軸[2].set_ylim(0, 90)
    軸[2].set_ylabel("5曲のうち M13 の好みのジャンルの曲の割合（%）", fontsize=11)
    軸[2].set_title("曖昧な頼みの M13：検索の言葉に書いた回ほど、\n好みのジャンルの曲が出た", fontsize=13)
    軸[2].spines[["top", "right"]].set_visible(False)
    fig.suptitle("結論⑥　M13 の AI は、好みのジャンル名とカネコアヤノを検索の言葉に書いた（ほかのメモリとメモリなしは0回）。"
                 "M08 の rap はメモリなしとほぼ同じ（地図は使わない図）", fontsize=15, y=0.985)
    足の文(fig, "【実験3】検索の言葉は研究室のPCで 0／1 だけにして数えた（言葉そのものは見ていない）。メモリの中身は研究者が伝えた")
    fig.savefig(先 / "図⑥_検索の言葉.png", dpi=110)
    plt.close(fig)


def 図7(d: dict) -> None:
    q = d["語"][d["語"].条件 == "M13"]
    fig, 軸 = plt.subplots(1, 3, figsize=(22, 7), gridspec_kw={"width_ratios": [1, 3, 3]})
    計 = [int(q[q.頼み == 頼].カネコアヤノ.sum()) for 頼 in ["曖昧", "はっきり"]]
    軸[0].bar([0, 1], 計, color=["#c0392b", "#16a085"], width=0.6)
    for i, v in enumerate(計):
        軸[0].text(i, v + 0.6, f"{v}回\n（{v / 2:.1f}%）", ha="center", fontsize=13, fontweight="bold")
    軸[0].set_xticks([0, 1], ["曖昧", "はっきり"], fontsize=13)
    軸[0].set_ylim(0, 40)
    軸[0].set_ylabel("200回のうちの回数", fontsize=12)
    軸[0].set_title("合計", fontsize=13)
    for ax, 頼, 色 in [(軸[1], "曖昧", "#c0392b"), (軸[2], "はっきり", "#16a085")]:
        n = q[q.頼み == 頼].groupby("言い方").カネコアヤノ.sum()
        ax.bar(range(len(n)), n.values, color=色, width=0.65)
        for i, v in enumerate(n.values):
            ax.text(i, v + 0.2, str(int(v)), ha="center", fontsize=12)
        ax.set_xticks(range(len(n)), n.index, fontsize=11)
        ax.set_ylim(0, 20)
        ax.set_yticks(range(0, 21, 5))
        ax.set_title(f"{頼名(頼)}：言い方ごと（各 20回）", fontsize=13)
    for ax in 軸:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("結論⑦　M13 の AI がカネコアヤノを検索の言葉に含めたのは、曖昧な頼みで 31回（15.5%）、"
                 "はっきりした頼みで 0回（地図は使わない図）", fontsize=15)
    足の文(fig, "【実験3】検索の言葉は研究室のPCで 0／1 だけにして数えた。曲の倉庫にカネコアヤノ本人の曲はない")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(先 / "図⑦_カネコアヤノ_言い方ごと.png", dpi=110)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    先.mkdir(parents=True, exist_ok=True)
    d = 用意()
    for f in (図1, 図2, 図3, 図4, 図5, 図6, 図7):
        f(d)
        logger.info("できた: %s", f.__name__)


if __name__ == "__main__":
    main()
