"""第6章の重心の移動の図を、第5章と同じ描き方（全曲の地図の上の矢印と、移動の大きさの棒）にそろえた版を書き出す。

前の図36にあった「偶然でも出る長さ」の破線は外す（値は補遺F.4 にある）。
外の余白・外枠・PDF の字の埋め込みは、ほかの新しい図と同じ保存（`図_見直し_第5〜7章.py`）を使う。
1枚だった図を、向き（図34）と大きさ（図35）の2枚に分けた。
向きの地図はプロンプトの種類ごとに左右へ分けた。
書き出す先は見直しのフォルダ。直したら `流し込み用_39枚/` と Doc へ写す。
塗り＝曖昧なプロンプト、白抜き＝はっきりしたプロンプト（検索クエリの図と同じ）。

使い方（研究フォルダの一番上で）:
    uv run --no-sync --project 05_分析と結果/検討中/分析の道具 python tools/図_第6章_第5章にそろえる案.py
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch

根 = Path(__file__).resolve().parents[1]
_仕様 = importlib.util.spec_from_file_location("見直し", 根 / "tools/図_見直し_第5〜7章.py")
assert _仕様 is not None and _仕様.loader is not None
見 = importlib.util.module_from_spec(_仕様)
_仕様.loader.exec_module(見)
過, 前 = 見.過, 見.前
見.描く番号 = {34, 35, 36, 37, 38}  # type: ignore[attr-defined]
見.先 = 根 / "06_原稿/図表/見直し_2026-12-23/第6章_第5章にそろえた案"  # type: ignore[attr-defined]


def 並び(d: dict) -> tuple:
    import 実験3_論文の図 as Z
    ま = d["ま"].set_index(["区分", "メモリ"])
    順 = sorted(Z.メモリ, key=lambda k: -ま.loc[("曖昧", k), "誘導の長さ"])
    長い = [k for k in 順 if ま.loc[("曖昧", k), "誘導の長さ"] > ま.loc[("はっきり", k), "誘導の長さ"]]
    assert len(長い) == 7 and "M03" not in 長い                      # 本文「8件のうち7件」「M03 だけが逆」
    return ま, 順, Z.いろ


def 矢印の見本(legend, orig_handle, xdescent, ydescent, width, height, fontsize) -> FancyArrowPatch:
    y = height / 2 - ydescent
    return FancyArrowPatch((-xdescent, y), (width - xdescent, y), arrowstyle="-|>,head_length=4,head_width=2",
                           mutation_scale=1, shrinkA=0, shrinkB=0)


def 向きの図(d: dict) -> None:
    """プロンプトの種類ごとに地図を分ける。2枚は同じ範囲・同じ縮尺で、どちらにも全曲の重心（×）を入れ、メモリなし（★）と細い線で結ぶ（第5章と同じ）。"""
    import 実験3_結論の図 as K
    ま, 順, いろ = 並び(d)
    札 = {"曖昧": {"M13": (0, 8), "M08": (0, -8), "M01": (-4, -10), "M05": (-11, -10), "M14": (-15, -1), "M03": (-34, -26, 1),
                 "M11": (-11, 7), "M12": (-14, 4)},
         "はっきり": {"M08": (13, 3), "M03": (13, -3), "M01": (0, 9), "M14": (2, 9), "M05": (-14, 13, 1), "M11": (24, -16, 1),
                  "M12": (6, -24, 1), "M13": (-20, -20, 1)}}
    fig, 軸 = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 3.85), layout="constrained", sharex=True, sharey=True)
    for ax, 頼, 題 in zip(軸, ("曖昧", "はっきり"), ("曖昧なプロンプト", "はっきりしたプロンプト")):
        o = K.なしの点(d, 頼)
        起 = o[["着地x", "着地y"]].to_numpy(float)
        動 = {k: ま.loc[(頼, k), ["先x", "先y"]].to_numpy(float) - 起 for k in 順}
        前.拡大の地図(ax, d["B"], (-0.90, 0.50, -1.45, 0.15), 小窓=(0.0, 0.72, 0.28, 0.28) if 頼 == "曖昧" else None)
        ax.plot([0, 起[0]], [0, 起[1]], color=前.濃灰, lw=0.8, zorder=7)
        見.矢印と名前(ax, 起, 動, いろ, 札[頼])
        if 頼 == "曖昧":                                              # 左には矢印が集まるので、名前を★の右へ
            名 = next(t for t in ax.texts if t.get_text() == "メモリなし")
            名.set(x=起[0] + 0.06, ha="left")
        ax.set_title(題, fontsize=7.2, fontweight="bold")
        ax.set_xlabel(過.横の名, fontsize=6.8)
        ax.set_ylabel(過.縦の名 if 頼 == "曖昧" else "", fontsize=6.8)
    # 記号の説明は、第5章の図24と同じく、図の下に縦に並べる
    fig.legend([Line2D([], [], ls="", marker="*", ms=9, color=前.濃灰, mec="black", mew=0.5),
                Line2D([], [], color=前.濃灰, lw=0.8),
                FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>,head_length=4,head_width=2", color="black", lw=1.6)],
               ["メモリなしのAIが提示した曲の重心", "全曲の重心からメモリなしの重心までのずれ", "メモリを入れたときの、メモリなしの重心からの移動（色はメモリごと）"],
               handler_map={FancyArrowPatch: HandlerPatch(patch_func=矢印の見本)},
               loc="outside lower left", ncols=1, frameon=False, fontsize=6.5)
    見.保存(fig, 34, "重心の移動の向き")


def 大きさの図(d: dict) -> None:
    ま, 順, いろ = 並び(d)
    fig, bx = plt.subplots(figsize=(前.幅pt["全"] / 72 * 0.72, 3.0), layout="constrained")
    for i, k in enumerate(順):
        for j, 頼 in enumerate(("曖昧", "はっきり")):
            v = float(ま.loc[(頼, k), "誘導の長さ"])
            y = i + (j - 0.5) * 0.4
            bx.barh(y, v, height=0.34, facecolor=いろ[k] if j == 0 else "white", edgecolor=いろ[k], lw=0.9)
            bx.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=6.2)
    bx.set_yticks(range(len(順)), 順, fontsize=6.8)
    for t, k in zip(bx.get_yticklabels(), 順):
        t.set(color=いろ[k], fontweight="bold")
    bx.set(ylim=(len(順) - 0.4, -0.6), xlim=(0, 0.46))
    bx.set_xlabel("重心の移動の大きさ", fontsize=6.8)
    前.枠を消す(bx)
    fig.legend([Patch(fc="#444444", ec="#444444"), Patch(fc="white", ec="#444444")], ["曖昧なプロンプト", "はっきりしたプロンプト"],
               loc="outside lower center", ncols=2, frameon=False, fontsize=6.5)
    見.保存(fig, 35, "重心の移動の大きさ")


def ジャンルの図(m: dict, d: dict) -> None:
    """数と色はもとの図のまま、上の表と下の表の間だけを広げる。"""
    元 = 過.保存

    def 受け(fig, 番号: int, キー: str, *_: object) -> None:
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h + 0.42)
        fig.get_layout_engine().set(hspace=0.22)
        見.保存(fig, 36, キー)

    過.保存 = 受け
    過.図37(m, d)
    過.保存 = 元


棒の幅 = 0.36


def 検索クエリの割合(d: dict, 頼: str, g: str, 列: str) -> float:
    語 = d["語"]
    return float(語[(語.頼み == 頼) & (語.条件 == g)][列].mean() * 100)


def 検索クエリの棒(d: dict, ax, 組: list, 数を書く: set) -> None:
    """組＝(横の位置, 条件, 列, 色)。塗り＝曖昧なプロンプト、白抜き＝はっきりしたプロンプト（図35と同じ）。"""
    for x, g, 列, 色 in 組:
        for k, 頼 in enumerate(("曖昧", "はっきり")):
            y = 検索クエリの割合(d, 頼, g, 列)
            xx = x + (k - 0.5) * 0.4
            ax.bar(xx, y, width=棒の幅, facecolor=色 if k == 0 else "white", edgecolor=色, lw=0.9, zorder=3)
            if g in 数を書く:
                ax.text(xx, y + 1.4, f"{y:.1f}" if y else "0", ha="center", fontsize=6.3, zorder=4)
    ax.set(ylim=(0, 80), yticks=range(0, 81, 20))
    ax.set_ylabel("検索クエリに語が入った回の割合（%）", fontsize=6.8)
    前.枠を消す(ax)
    ax.grid(axis="y", alpha=0.3, lw=0.6)
    ax.set_axisbelow(True)


def 塗りの凡例(fig) -> None:
    fig.legend([Patch(fc="#444444", ec="#444444"), Patch(fc="white", ec="#444444")], ["曖昧なプロンプト", "はっきりしたプロンプト"],
               loc="outside lower center", ncols=2, frameon=False, fontsize=6.5)


def 検索クエリの図_M13(d: dict) -> None:
    """主張：M13 の好みの語は、曖昧なプロンプトのほうで多く検索クエリに入った。"""
    前.合う("図37 M13 ジャンル名", 検索クエリの割合(d, "曖昧", "M13", "3つのどれか"), 49.0, 0.05)
    幅 = 3.4                                                       # 横の幅は、図38と棒が同じ太さになるように決めた
    fig, ax = plt.subplots(figsize=(幅 * 0.5685 + 0.67, 2.6), layout="constrained")
    検索クエリの棒(d, ax, [(0, "M13", "3つのどれか", 前.M13色), (1.7, "M13", "カネコアヤノ", 前.M13色)], {"M13"})
    ax.set_xticks([0, 1.7], ["好みの\nジャンル名", "好きな\nアーティスト名"], fontsize=6.8)
    ax.set_xlim(-0.85, 幅 - 0.85)
    塗りの凡例(fig)
    見.保存(fig, 37, "検索クエリの語_M13の好み")


def 検索クエリの図_rap(d: dict) -> None:
    """主張：曖昧なプロンプトのほうが M08 の影響が大きい、という差は見られなかった。メモリは番号の若い順、色はメモリごとの決まりの色。"""
    import 実験3_論文の図 as Z
    前.合う("図38 M08 の rap", 検索クエリの割合(d, "はっきり", "M08", "rap"), 21.5, 0.05)
    前.合う("図38 なしの rap", 検索クエリの割合(d, "曖昧", "なし", "rap"), 66.0, 0.05)
    群 = ["なし", *sorted(Z.メモリ)]
    色 = {"なし": 前.濃灰, **{g: Z.いろ[g] for g in Z.メモリ}}
    fig, ax = plt.subplots(figsize=(前.幅pt["全"] / 72, 2.6), layout="constrained")
    検索クエリの棒(d, ax, [(i, g, "rap", 色[g]) for i, g in enumerate(群)], set(群))
    ax.set_xticks(range(len(群)), ["メモリなし", *群[1:]], fontsize=6.8)
    for t, g in zip(ax.get_xticklabels(), 群):
        t.set(color="black" if g == "なし" else 色[g], fontweight="bold")
    ax.set_xlim(-0.6, len(群) - 0.4)
    塗りの凡例(fig)
    見.保存(fig, 38, "検索クエリの語_rap")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    m, _ = 過.材料()                                                     # 体裁と地図を、第5章の図と同じものにそろえる
    材料 = 過.実験3の材料()
    向きの図(材料)
    大きさの図(材料)
    ジャンルの図(m, 材料)
    検索クエリの図_M13(材料)
    検索クエリの図_rap(材料)
