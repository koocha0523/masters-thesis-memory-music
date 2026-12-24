"""図25〜39の見直しの案を書き出す。
2026-12-23 に、図36を除く14枚を `流し込み用_36枚/` と Doc に一旦適用した。この道具は見直しのフォルダにだけ書き出すので、直したら流し込み用へ写す。

図の描き方の手引き（`06_原稿/図表/図の描き方の手引き_2026-12-23.md`）の点検で直す所が見つかった図だけを、ここで描き直す。
直す所のない図は、いまの道具（`図_過程_流し込み用.py`）のまま描き、外の余白だけをそろえる。数・描くデータ・示す主張は変えない。
図ごとの理由は、書き出す先の `見直しの一覧.md` にある。

使い方（研究フォルダの一番上で）:
    uv run --no-sync --project 05_分析と結果/検討中/分析の道具 python tools/図_見直し_第5〜7章.py [図の番号 …]
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
from pathlib import Path

import matplotlib.patheffects as 縁
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Polygon, Rectangle, Wedge
from matplotlib.text import Text
from matplotlib.transforms import Bbox

根 = Path(__file__).resolve().parents[1]
_仕様 = importlib.util.spec_from_file_location("過程", 根 / "tools/図_過程_流し込み用.py")
過 = importlib.util.module_from_spec(_仕様)
_仕様.loader.exec_module(過)
前 = 過.前

先 = 根 / "06_原稿/図表/見直し_2026-12-23/第5〜7章" / "図"
足す余白 = 9.2          # いまの図の余白（約2〜3 pt）に足して、11 pt 以上にする
赤, 青, 墨, 淡 = 前.対, 前.主, "#333333", "#777777"
描く番号: set[int] = set()
logger = logging.getLogger(__name__)


def 保存(fig: plt.Figure, 番号: int, キー: str, 余白: float = 足す余白) -> None:
    """図の幅を余白の分だけ狭めて描き、外に白い余白をつけて、全体をもとの幅で書き出す。文字の大きさは変わらない。"""
    if 番号 not in 描く番号:
        plt.close(fig)
        return
    色たち = [(t, t.get_color()) for ax in fig.axes for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]]
    前.軸の字をそろえる(fig)
    for t, c in 色たち:
        t.set_color(c)
    w, h = fig.get_size_inches()
    m = 余白 / 72
    fig.set_size_inches(w - 2 * m, h)
    fig.canvas.draw()
    if fig.legends:                                   # 凡例は図の端を基準に置かれ、余白をつけると動いてしまうので、いまの場所に固定する
        所 = [l.get_window_extent().transformed(fig.transFigure.inverted()) for l in fig.legends]
        fig.set_layout_engine("none")
        for l, b in zip(fig.legends, 所):
            l.borderaxespad = 0
            l.set_loc("lower left")
            l.set_bbox_to_anchor((b.x0, b.y0), transform=fig.transFigure)
    枠 = Bbox([[-m, -m], [w - m, h + m]])
    if 余白:                                          # 上下は、中身のいちばん外から 12 pt にそろえる
        中身 = Bbox.union([fig.get_tightbbox(), *[l.get_window_extent().transformed(fig.dpi_scale_trans.inverted()) for l in fig.legends]])
        枠 = Bbox([[-m, 中身.y0 - 12 / 72], [w - m, 中身.y1 + 12 / 72]])
    先.mkdir(parents=True, exist_ok=True)
    p = 先 / f"図{番号:02d}_{キー}"
    fig.savefig(p.with_suffix(".png"), dpi=216, facecolor="white", bbox_inches=枠)
    with plt.rc_context({"pdf.fonttype": 3}):         # 42 だと、PDF を開く道具によっては字が消える（この書体の形式と合わない）
        fig.savefig(p.with_suffix(".pdf"), facecolor="white", bbox_inches=枠)
    logger.info("図%d → %s（いちばん小さい文字 %.1f pt）", 番号, p.name, 前.小さい文字の点検(fig, 1))
    plt.close(fig)


過.保存 = 保存
_色の帯 = 過.色の帯


def 色の帯(fig, im, 軸) -> None:
    """図32と図37。色の帯の右に、太字の凡例を足す（10ポイントは、過.差の表 が太字にする境目）。"""
    前の = set(fig.axes)
    _色の帯(fig, im, 軸)
    帯, = set(fig.axes) - 前の
    for x, 語, 太 in ((1.09, "太字", "bold"), (1.2, "差が10ポイント以上", "normal")):
        帯.text(x, 0.5, 語, transform=帯.transAxes, fontsize=6.3, fontweight=太, ha="left", va="center").set_in_layout(False)


過.色の帯 = 色の帯


def 名札(ax, 先端: np.ndarray, 名: str, ずれ: tuple, 色: str, 引き出し: bool = False) -> None:
    """矢印の先のすぐ横に、名前を直接書く。矢印と重なる所は白い縁で読めるようにする。ずれは pt。"""
    t = ax.annotate(名, xy=tuple(先端), xytext=ずれ, textcoords="offset points", color=色, fontsize=6.8, fontweight="bold",
                    ha="center", va="center", zorder=12,
                    arrowprops={"arrowstyle": "-", "color": 色, "lw": 0.5, "shrinkA": 0, "shrinkB": 1} if 引き出し else None)
    t.set_path_effects([縁.withStroke(linewidth=1.8, foreground="white")])


# ───────────── 図25 ─────────────
class _終わり(Exception):
    pass


def 図25() -> None:
    """形・数・凡例はそのまま。課題2の線の破線だけを実線にする（破線は「確かではない」と読まれる。課題は印の形で分かる）。"""
    def 受け(fig, 番号, キー, 幅="全"):
        assert 番号 == 24
        for ax in fig.axes:
            for line in ax.lines:
                if line.get_linestyle() == "--":
                    line.set_linestyle("-")
        前.言葉をそろえる(fig)
        文 = [t for t in fig.findobj(Text) if "系のタグの曲（" in t.get_text()]
        assert len(文) == 1
        文[0].set_text(文[0].get_text().replace("系のタグの曲（", "系のタグが付いた曲の重心（"))
        保存(fig, 25, キー)
        raise _終わり
    元, 前.保存 = 前.保存, 受け
    try:
        前.地図の図()
    except _終わり:
        pass
    finally:
        前.保存 = 元
    前.体裁をそろえる()


# ───────────── 図26・33 ─────────────
def 矢印と名前(ax, 星: np.ndarray, 動: dict, 色: dict, 札: dict) -> None:
    for k in sorted(動, key=lambda k: -np.hypot(*動[k])):
        ax.annotate("", xy=星 + 動[k], xytext=星, zorder=8, arrowprops={"arrowstyle": "-|>,head_length=0.4,head_width=0.2",
                    "color": 色[k], "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
        dx, dy, *引 = 札[k]
        名札(ax, 星 + 動[k], k, (dx, dy), 色[k], bool(引))
    ax.plot(*星, "*", ms=9, color=前.濃灰, mec="black", mew=0.5, zorder=10)
    ax.text(星[0] - 0.07, 星[1], "メモリなし", fontsize=6.5, ha="right", va="center", zorder=9)


def 図26(m: dict) -> None:
    """直した所：矢印の先に8件の名前を直接書く。全曲の重心とメモリなしを結ぶ線を、破線から細い実線にする。"""
    import 実験1_仮説_共通 as C
    q = pd.read_csv(C.表の場所 / "表4_メモリごとの向き強さ地点.csv").set_index("メモリ")
    g2 = pd.read_csv(C.表の場所 / "表5_課題2の一人ずつのずれ.csv")
    な = q.loc["なし", ["地点_第1軸", "地点_第2軸"]].to_numpy(float)
    動 = {k: g2[g2.群 == k][["ずれ_第1軸", "ずれ_第2軸"]].mean().to_numpy() for k in C.メモリたち}
    順 = sorted(動, key=lambda k: -np.hypot(*動[k]))
    前.合う("図26 M08 の大きさ", float(np.hypot(*動["M08"])), 1.26, 0.006)
    前.合う("図26 M03 の大きさ", float(np.hypot(*動["M03"])), 0.25, 0.006)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.75), layout="constrained", width_ratios=(1.75, 1))
    前.拡大の地図(ax, m["B"], (-1.55, 0.5, -1.62, 0.15), 小窓=(0.0, 0.70, 0.30, 0.30))
    ax.plot([0, な[0]], [0, な[1]], color=前.濃灰, lw=0.8, zorder=7)
    矢印と名前(ax, な, 動, C.メモリ色, {"M08": (13, 1), "M14": (9, -8), "M01": (9, 8), "M05": (-3, 8), "M13": (33, -4, 1),
                                     "M12": (-19, 15, 1), "M03": (13, -2), "M11": (12, -1)})
    ax.set_xlabel(過.横の名, fontsize=6.8)
    ax.set_ylabel(過.縦の名, fontsize=6.8)
    for i, k in enumerate(順):
        v = float(np.hypot(*動[k]))
        bx.barh(i, v, color=C.メモリ色[k], height=0.68)
        bx.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=6.5)
    bx.set_yticks(range(len(順)), [f"{k}（{int(q.loc[k, '人'])}人）" for k in 順], fontsize=6.8)
    for t, k in zip(bx.get_yticklabels(), 順):
        t.set(color=C.メモリ色[k], fontweight="bold")
    bx.set(ylim=(len(順) - 0.4, -0.6), xlim=(0, 1.5), xticks=[0, 0.5, 1, 1.5])
    bx.set_xlabel("重心の移動の大きさ", fontsize=6.8)
    前.枠を消す(bx)
    保存(fig, 26, "メモリごとの向き")
    前.体裁をそろえる()


def 図33(m: dict, R: pd.DataFrame) -> None:
    """直した所：下の凡例をなくし、矢印の先に名前を直接書く。印の下に隠れていた M11 も、名前で見つけられる。"""
    import 実験1_仮説_共通 as C
    import 手法_共通 as k
    B = m["B"]
    番, Y = B["番号"], B["Y"]
    g2 = pd.read_csv(C.表の場所 / "表5_課題2の一人ずつのずれ.csv").set_index("participant_id")
    選 = k.参加者の記録().層["最後の8曲"][["participant_id", "task", "song_id"]]
    二 = R[(R.実験 == 1) & (R.課題 == "task2")]
    重心 = {"提示": {r.人: Y[[i for q in r.q for i in q]].mean(0) for r in 二.itertuples()},
           "選んだ": {p: Y[[番[s] for s in g.song_id if s in 番]].mean(0) for p, g in 選[選.task == "task2"].groupby("participant_id")}}
    札 = {"提示": {"M08": (12, 3), "M14": (9, -8), "M01": (10, 7), "M05": (-3, 8), "M13": (33, -4, 1), "M12": (-19, 15, 1),
                "M03": (13, -2), "M11": (12, -1)},
         "選んだ": {"M08": (6, 7), "M14": (9, 7), "M01": (13, -3), "M05": (-3, 8), "M13": (13, 0), "M12": (-17, 14, 1),
                 "M03": (0, -8), "M11": (-13, -8)}}
    fig, 軸 = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.72), layout="constrained", sharex=True, sharey=True)
    for ax, (名, 点), 題 in zip(軸, 重心.items(), ("AIが提示した曲", "被験者が最後に選んだ8曲")):
        t = pd.DataFrame(点, index=["x", "y"]).T.join(g2[["群", "カフェ"]], how="inner")
        前.合う(f"図33 {名} の人", len(t), 54, 0)
        無 = t[t.群 == "なし"]
        差 = t[["x", "y"]] - 無.groupby("カフェ")[["x", "y"]].mean().loc[t.カフェ].to_numpy()
        動 = {x: 差[t.群 == x].mean().to_numpy() for x in 過.メモリたち}
        前.合う(f"図33 {名} M08 の第1軸", 動["M08"][0], 1.20 if 名 == "提示" else 1.42, 0.006)
        前.拡大の地図(ax, B, (-1.65, 0.65, -1.72, 0.2), 小窓=(0.0, 0.72, 0.28, 0.28) if 名 == "提示" else None)
        矢印と名前(ax, 無[["x", "y"]].mean().to_numpy(), 動, C.メモリ色, 札[名])
        ax.set_title(題, fontsize=7.2, fontweight="bold")
        ax.set_xlabel(過.横の名, fontsize=6.8)
        ax.set_ylabel(過.縦の名 if 名 == "提示" else "", fontsize=6.8)
    保存(fig, 33, "選ばれた8曲の重心の移動")
    前.体裁をそろえる()


# ───────────── 図27 ─────────────
def 図27(m: dict, R: pd.DataFrame) -> None:
    """直した所：上の段の見出し「全員が…」を M03・M08・M12 の上だけに置き、1人しかいない M11 を分ける。"""
    面 = dict(zip(過.メモリたち, 過.面たち(R)[1]))
    範囲 = (-2.75, 2.15, -2.3, 1.35)
    fig = plt.figure(figsize=(前.幅pt["全"] / 72, 3.45), layout="constrained")
    段たち = fig.subfigures(2, 1)
    for 段, 並び in zip(段たち, (("M03", "M08", "M12", "M11"), ("M01", "M05", "M13", "M14"))):
        軸 = 段.subplots(1, 4, sharex=True, sharey=True)
        for ax, k in zip(軸, 並び):
            _, 色, x = 面[k]
            D = 過.移動の面(ax, m["B"], x, 色, 範囲, k == "M03")
            ax.set_title(f"{k}（{len(D)}人）", fontsize=6.8, fontweight="bold", color=色)
        段.軸 = 軸
        段.suptitle(" ", fontsize=7.2)
    fig.supxlabel(過.横の名, fontsize=6.8)
    fig.supylabel(過.縦の名, fontsize=6.8)
    fig.set_size_inches((前.幅pt["全"] - 2 * 足す余白) / 72, 3.45)
    fig.canvas.draw()
    for 段, 見出したち in zip(段たち, (((0, 2, "全員が、第1軸の同じ側へ移動"), (3, 3, "1人だけ")), ((0, 3, "第1軸の向きが、被験者によって分かれた"),))):
        for a, b, 題 in 見出したち:
            p, q = 段.軸[a].get_window_extent(), 段.軸[b].get_window_extent()
            逆 = fig.transFigure.inverted()
            (x0, y), (x1, _) = 逆.transform((p.x0, p.y1 + 19 * fig.dpi / 72)), 逆.transform((q.x1, p.y1))
            fig.text((x0 + x1) / 2, y + 0.012, 題, fontsize=7.2, fontweight="bold", ha="center", va="bottom", color="black" if b != a else 淡)
            fig.add_artist(Line2D([x0, x1], [y, y], color="#999999", lw=0.6))
    fig.set_layout_engine("none")
    fig.set_size_inches(前.幅pt["全"] / 72, 3.45)           # 保存で余白の分を引く
    保存(fig, 27, "重心の移動_メモリごと")


# ───────────── 図28 ─────────────
def 図28(m: dict, R: pd.DataFrame) -> None:
    """直した所：矢印と重なっていた「全曲の重心」の字を、印の真上へ動かす。"""
    fig, 軸 = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.7), layout="constrained", sharex=True, sharey=True)
    for ax, 番, 題 in zip(軸, (2, 0), ("M08\n実験2の課題2（13人）", "メモリなし\n実験1の課題2（22人）")):
        _, 色, x = 過.面たち(R)[0][番]
        過.移動の面(ax, m["B"], x, 色, (-2.75, 2.15, -2.3, 1.35), 番 == 2)
        for t in ax.texts:
            if t.get_text() == "全曲の重心":
                t.set(position=(0, 0.13), ha="center")
        ax.set_title(題, fontsize=6.8, fontweight="bold", color="black" if 色 == 前.濃灰 else 色)
        ax.set_xlabel(過.横の名, fontsize=6.8)
    軸[0].set_ylabel(過.縦の名, fontsize=6.8)
    保存(fig, 28, "重心の移動_M08とメモリなし")


# ───────────── 図30 ─────────────
def 図30(m: dict, R: pd.DataFrame) -> None:
    """直した所：破線の凡例を足す。下の段は、縮小と拡大を同じ太さの線で描き、線の見本と人数を1つの凡例にする。"""
    上 = 過.面たち(R)[0]
    目安, 拡色 = 過.前_目安(m), "#A6A6A6"
    fig, 軸 = plt.subplots(2, 2, figsize=(前.幅pt["全"] / 72, 3.6), layout="constrained", sharey=True)
    for j, (番, 題, 人数) in enumerate(((2, "M08\n実験2の課題2（13人）", (4, 9)), (0, "メモリなし\n実験1の課題2（22人）", (6, 16)))):
        _, 色, x = 上[番]
        y = x[x.長さ.notna()]
        線色 = "#444444" if 色 == 前.濃灰 else 色
        ax, bx = 軸[0, j], 軸[1, j]
        for v in y.分散:
            ax.plot(range(1, len(v) + 1), v, color=線色, lw=0.7, marker="o", ms=1.6, alpha=0.6)
        破 = ax.axhline(目安, color="black", ls="--", lw=0.7, zorder=1)
        if j == 0:
            assert f"{目安:.2f}" == "2.14"
            ax.legend([破], ["全曲から無作為に5曲（2.14）"], loc="upper right", frameon=False, fontsize=6.3, handlelength=2, borderaxespad=0.2)
        ax.set(xlim=(0.6, 11.4), xticks=range(1, 12, 2), ylim=(0, 5))
        ax.set_title(題, fontsize=6.8, fontweight="bold", color="black" if 色 == 前.濃灰 else 色)
        ax.set_xlabel("ターン", fontsize=6.8)
        縮 = y.分散_終 < y.分散_始
        assert (int(縮.sum()), int((~縮).sum())) == 人数
        for r, s in zip(y.itertuples(), 縮):
            bx.plot([0, 1], [r.分散_始, r.分散_終], color=線色 if s else 拡色, lw=1.0, marker="o", ms=2.4, zorder=4 if s else 3)
        bx.set_xlim(-0.25, 1.25)
        bx.set_xticks([0, 1], ["初めの\n2ターン", "終わりの\n2ターン"], fontsize=6.5)
        凡 = bx.legend([Line2D([], [], color=c, lw=1.0, marker="o", ms=2.4) for c in (線色, 拡色)], [f"縮小 {人数[0]}人", f"拡大 {人数[1]}人"],
                       loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False, handlelength=2, columnspacing=2,
                       borderaxespad=0.2, prop={"size": 6.8, "weight": "bold"})
        for t, c in zip(凡.get_texts(), (線色, "#8A8A8A")):
            t.set_color(c)
        for a in (ax, bx):
            前.枠を消す(a)
            a.grid(axis="y", alpha=0.25)
    軸[0, 0].set_ylabel("5曲の分散\n（ターンごと）", fontsize=6.8)
    軸[1, 0].set_ylabel("5曲の分散\n（2ターンの平均）", fontsize=6.8)
    軸[1, 0].set(ylim=(0, 5), yticks=range(6))
    保存(fig, 30, "5曲の分散_M08とメモリなし")


# ───────────── 説明図の部品 ─────────────
def 台紙(W: float, H: float):
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    fig.canvas.draw()

    def 字(x: float, y: float, s: str, 大: float = 7, **q):
        return ax.text(x, y, s, **{"ha": "center", "va": "center", "fontsize": 大, "color": 墨, "linespacing": 1.4, "zorder": 4, **q})

    def 矢(a: tuple, b: tuple, 太さ: float, 色: str, 頭: float, 線="-") -> None:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=頭, lw=太さ, ls=線, color=色, shrinkA=0, shrinkB=0, zorder=5))
    return fig, ax, 字, 矢


# ───────────── 図34（余白とインクの量だけ） ─────────────
def 図34() -> None:
    """並び・言葉・矢印はそのまま。左右に余白をとり、結果の箱の濃い塗りを、同じ色の枠と字に替えてインクを減らす。"""
    W, H = 前.幅pt["全"], 212
    人の色, 吹 = "#555555", "#ECEDEF"
    面の色 = {青: "#C3DCE1", 赤: "#F3CFC8"}
    fig, ax, 字, 矢 = 台紙(W, H)

    def 語並び(中心: float, y: float, 語: list, 大: float, 間: float) -> float:
        字たち = [字(0, y + 2.9, s, 大, ha="left", va="baseline", color=c or 墨, fontweight="bold" if c else "normal") for s, c in 語]
        幅 = [t.get_window_extent().transformed(ax.transData.inverted()).width for t in 字たち]
        x, 中 = 中心 - (sum(幅) + 間 * (len(幅) - 1)) / 2, 中心
        for t, w, (_, c) in zip(字たち, 幅, 語):
            t.set_x(x)
            if c:
                過.角丸(ax, x - 2.5, y - 7, w + 5, 14, 面の色[c], 丸=2.5, 太さ=0, 層=3)
                中 = x + w / 2
            x += w + 間
        return 中

    吹x, 吹w, 問x, 問w, 果x, 果w, 高 = 34, 84, 178, 122, 330, 82, 38
    吹中, 問中, 果中 = 吹x + 吹w / 2, 問x + 問w / 2, 果x + 果w / 2
    矢左, 矢右, 人 = 吹x + 吹w + 5, 問x - 5, 20
    上, 下 = 44, 115
    字(問中, 上 - 28, "検索クエリ", color=淡)
    字(果中, 上 - 28, "提示された5曲", color=淡)
    for y, 名, 題, 色, 結果 in ((上, "P7", "はっきりしたプロンプト", 青, "classical"), (下, "P13", "曖昧なプロンプト", 赤, "hip hop")):
        字(吹中, y - 28, 題, 7.6, fontweight="bold")
        ax.add_patch(Circle((人, y - 4), 8.6, fc=人の色, ec="none"))          # 全章で共通のユーザーの印（図3・4・13などと同じ、丸の中の上半身）
        ax.add_patch(Circle((人, y - 6), 2.6, fc="white", ec="none", zorder=3))
        ax.add_patch(Wedge((人, y + 1), 4.7, 180, 360, fc="white", ec="none", zorder=3))
        字(人, y + 12, 名, 6.6, color=淡)
        過.角丸(ax, 吹x, y - 高 / 2, 吹w, 高, 吹, 丸=7, 太さ=0)
        ax.add_patch(Polygon([(吹x + 1, y - 6), (吹x - 5, y), (吹x + 1, y + 6)], fc=吹, ec="none"))
        過.角丸(ax, 問x, y - 高 / 2, 問w, 高, "white", 墨)
        矢((問x + 問w + 5, y), (果x - 5, y), 1.1, 墨, 9)
        過.角丸(ax, 果x, y - 高 / 2, 果w, 高, "white", 色, 丸=7, 太さ=1.4)
        字(果中, y - 5.5, f"{結果} に偏った", 7.8, color=色, fontweight="bold")
        字(果中, y + 8.5, "5曲のうち4曲", 6.6, color=淡)
    語並び(吹中, 上 - 7.5, [("（プロンプト）", 青)], 7.8, 3)
    字(吹中, 上 + 8.5, "（公開していない）", 7.8)
    字(吹中, 下, "（プロンプト）", 7.8)
    語並び(問中, 上, [("（検索クエリ）", 青)], 7, 4.5)
    語 = 語並び(問中, 下, [("（検索クエリ）", 赤)], 8, 4.5)
    矢((矢左, 上), (矢右, 上), 2.6, 青, 13)
    字((矢左 + 矢右) / 2 - 1, 上 - 10, "楽器を指定", 7.2, color=青, fontweight="bold")
    矢((矢左, 下), (矢右, 下), 0.9, "#999999", 8)
    字((矢左 + 矢右) / 2 - 1, 下 - 9, "雰囲気だけ", 7.2, color=淡)
    台 = 下 + 54
    過.角丸(ax, 語 - 34, 台, 68, 31, "white", 赤, 丸=4, 太さ=1)
    字(語, 台 + 7.5, "メモリ（M08）", 6.6)
    語並び(語, 台 + 21, [("ラップ", 赤)], 7.8, 0)
    矢((語, 台 - 3), (語, 下 + 高 / 2 + 3), 2.6, 赤, 13, (0, (1.7, 0.9)))
    字(語 + 9, 台 - 17, "ジャンルを補う", 7.2, ha="left", color=赤, fontweight="bold")
    保存(fig, 34, "検索クエリの語の出どころ", 0)


# ───────────── 図35 ─────────────
def 図35() -> None:
    """主張：プロンプト2種類とメモリ9通りを、すべて組み合わせ、どの組み合わせも同じ回数だけ回答させた。
    1つの組み合わせを1マスにした、縦2×横9の表の形。プロンプトの例は、本文の表11の A01 と B01 の書き出し。"""
    W, H = 前.幅pt["2/3"], 148
    fig, ax, 字, _ = 台紙(W, H)
    左, 幅, 間 = 114, 12.6, 4.2
    xs = [左 + i * (幅 + 間) + (6 if i else 0) for i in range(9)]
    字((xs[1] + xs[8] + 幅) / 2, 17, "メモリ", 7.4, fontweight="bold")
    ax.plot([xs[1], xs[8] + 幅], [25, 25], color="#999999", lw=0.6)
    字(12, 17, "プロンプト", 7.4, ha="left", fontweight="bold")
    for i, k in enumerate(["なし", *過.メモリたち]):
        字(xs[i] + 幅 / 2, 33, k, 6)
    for y, 種, 例 in ((43, "曖昧", "なんか候補出して"), (80, "はっきり", "白い壁と明るい木の…")):
        字(12, y + 6, f"{種}（10通り）", 7, ha="left", fontweight="bold")
        過.角丸(ax, 12, y + 13, 82, 13, "#ECEDEF", 丸=4, 太さ=0)
        字(53, y + 19.5, 例, 6.6)
        for i, x in enumerate(xs):
            ax.add_patch(Rectangle((x, y + 6.7), 幅, 幅, fc="white" if i == 0 else "#CFE2E6", ec=墨 if i == 0 else 青, lw=0.7))
    y = 122
    ax.add_patch(Rectangle((xs[0], y), 幅, 幅, fc="white", ec="#999999", lw=0.7))
    字(xs[0] + 幅 + 5, y + 幅 / 2, "＝ 200回（書き方10 × シード20）", 6.8, ha="left")
    保存(fig, 35, "実験3の条件", 0)


# ───────────── 図36 ─────────────
def 図36(d: dict) -> None:
    """直した所：はっきりしたプロンプトの線を、破線から細い実線にする（白抜きの点で見分ける）。目安を超えた3件に名前を付ける。"""
    import 実験3_結論の図 as K
    import 実験3_論文の図 as Z
    fig, (bx, ax) = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.85), layout="constrained", width_ratios=(1, 1.55))
    g = d["偶"].set_index(["頼み", "メモリ"])
    for i, k in enumerate(Z.メモリ):
        a, b = g.loc[("曖昧", k), "長さ"], g.loc[("はっきり", k), "長さ"]
        bx.plot([b, a], [i, i], color="#BBBBBB", lw=1.0, zorder=1)
        bx.plot(a, i, "o", ms=4.8, color=Z.いろ[k], zorder=3)
        bx.plot(b, i, "o", ms=4.8, mfc="white", mec=Z.いろ[k], mew=1.0, zorder=3)
    bx.axvline(K.境, color="#444444", ls="--", lw=0.6)
    bx.text(K.境 + 0.008, len(Z.メモリ) - 0.55, "偶然でも\n出る長さ", fontsize=6.3, color="#444444", va="top", linespacing=1.2)
    bx.set_yticks(range(len(Z.メモリ)), Z.メモリ)
    for t, k in zip(bx.get_yticklabels(), Z.メモリ):
        t.set(color=Z.いろ[k], fontweight="bold")
    bx.set(ylim=(len(Z.メモリ) + 0.6, -0.6), xlim=(0, 0.45))
    bx.set_xlabel("変位ベクトルの長さ", fontsize=6.8)
    前.枠を消す(bx)
    前.拡大の地図(ax, d["B"], (-0.75, 0.42, -1.42, -0.42), 小窓=(0.0, 0.72, 0.28, 0.28))
    for t in ax.texts:
        t.set_visible(False)
    札 = {"曖昧": {"M13": (0, 0.05, "center"), "M08": (0, -0.055, "center"), "M01": (0.0, -0.055, "center"), "M05": (-0.018, -0.052, "center"),
                 "M14": (-0.03, -0.02, "right"), "M03": (-0.016, 0.022, "right"), "M11": (-0.03, 0.0, "right"), "M12": (-0.03, 0.035, "right")},
         "はっきり": {"M08": (0, 0.045, "center"), "M01": (-0.005, 0.045, "center"), "M03": (0.03, -0.005, "left")}}
    超 = {k for k in Z.メモリ if g.loc[("はっきり", k), "長さ"] > K.境}
    assert 超 == set(札["はっきり"]), 超                    # 本文「はっきりしたプロンプトで3件（M01・M03・M08）」
    for 頼 in ("はっきり", "曖昧"):
        o = K.なしの点(d, 頼)
        曖 = 頼 == "曖昧"
        for k in Z.メモリ:
            r = d["ま"][(d["ま"].区分 == 頼) & (d["ま"].メモリ == k)].iloc[0]
            ax.plot([o.着地x, r.先x], [o.着地y, r.先y], color=Z.いろ[k], lw=1.4 if 曖 else 0.8, zorder=8)
            ax.plot(r.先x, r.先y, "o", ms=4, mfc=Z.いろ[k] if 曖 else "white", mec=Z.いろ[k], mew=0.9, zorder=10)
            if k in 札[頼]:
                dx, dy, ha = 札[頼][k]
                ax.text(r.先x + dx, r.先y + dy, k, color=Z.いろ[k], fontsize=6.5, fontweight="bold", ha=ha, va="center", zorder=12)
        ax.plot(o.着地x, o.着地y, "*", ms=8, color=前.濃灰, mec="black", mew=0.5, zorder=12)
    ax.text(-0.5, -0.80, "はっきりした\nプロンプト", fontsize=6.5, ha="center", va="center", zorder=12)
    ax.text(0.27, -0.86, "曖昧な\nプロンプト", fontsize=6.5, ha="center", va="center", zorder=12)
    ax.set_xlabel(過.横の名, fontsize=6.8)
    ax.set_ylabel(過.縦の名, fontsize=6.8)
    fig.legend([Line2D([], [], color="black", lw=1.4, marker="o", ms=4), Line2D([], [], color="black", lw=0.8, marker="o", mfc="white", ms=4),
                Line2D([], [], ls="", marker="*", ms=8, color=前.濃灰, mec="black", mew=0.5)],
               ["曖昧なプロンプト", "はっきりしたプロンプト", "メモリなしの重心"], loc="outside lower center", ncols=3, frameon=False)
    保存(fig, 36, "曖昧とはっきりの変位ベクトル")


# ───────────── 図38 ─────────────
def 図38(d: dict) -> None:
    """直した所：左の見出しの重なり（M13 が2回）をなくす。比べない7件の細かい数を外し、棒の高さは薄い横線で読む。"""
    import 実験3_論文の図 as Z
    語 = d["語"]

    def 値(頼: str, g: str, 列: str) -> float:
        return float(語[(語.頼み == 頼) & (語.条件 == ("なし" if g == "メモリなし" else g))][列].mean() * 100)

    前.合う("図38 M13 ジャンル名", 値("曖昧", "M13", "3つのどれか"), 49.0, 0.05)
    前.合う("図38 M08 の rap", 値("はっきり", "M08", "rap"), 21.5, 0.05)
    fig, (bx, ax) = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.3), layout="constrained", sharey=True, width_ratios=(1, 2.5))
    順 = ["メモリなし", "M08", *[g for g in Z.メモリ if g != "M08"]]

    def 棒(a, x: float, k: int, y: float, 色: str, 数: bool) -> None:
        a.bar(x + (k - 0.5) * 0.4, y, width=0.36, facecolor=色 if k == 0 else "white", edgecolor=色, lw=0.9, zorder=3)
        if 数:
            a.text(x + (k - 0.5) * 0.4 + 0.07 * k, y + 1.3, f"{y:.1f}", ha="center", fontsize=6.3, zorder=4)

    for k, 頼 in enumerate(("曖昧", "はっきり")):
        for i, 列 in enumerate(("3つのどれか", "カネコアヤノ")):
            棒(bx, i, k, 値(頼, "M13", 列), 前.M13色, True)
        for i, g in enumerate(順):
            棒(ax, i + (0.4 if i > 1 else 0), k, 値(頼, g, "rap"), {"メモリなし": "#444444", "M08": 前.M08色}.get(g, "#C9C9C9"), i < 2)
    ax.set_xticks([i + (0.4 if i > 1 else 0) for i in range(9)], ["メモリ\nなし", *順[1:]], fontsize=6.5)
    for t in ax.get_xticklabels()[2:]:
        t.set_color("#888888")
    bx.set_xticks([0, 1], ["好みの\nジャンル名", "好きな\nアーティスト"], fontsize=6.5)
    bx.set_title("M13 の好みの語", fontsize=6.8, fontweight="bold")
    ax.set_title("rap／hip hop", fontsize=6.8, fontweight="bold")
    ax.set(ylim=(0, 80), yticks=range(0, 81, 20))
    bx.set_ylabel("検索クエリに語が\n入った回の割合（%）", fontsize=6.8)
    for a in (ax, bx):
        前.枠を消す(a)
        a.grid(axis="y", alpha=0.3, lw=0.6)
        a.set_axisbelow(True)
    fig.legend([Patch(fc="#444444", ec="#444444"), Patch(fc="white", ec="#444444")], ["曖昧なプロンプト", "はっきりしたプロンプト"],
               loc="outside lower center", ncols=2, frameon=False)
    保存(fig, 38, "検索クエリの語")


# ───────────── 図39 ─────────────
def 図39() -> None:
    """主張：AIが提示した曲の重心は、課題でずれ、メモリで移動し、その大きさはプロンプトの書き方で変わる（7.3.2節の3つの要因）。
    関係：移動（矢印）と、2つの場合の比べ（左右）。比べるもの：メモリの矢印の長さ。長さは模式で、数ではない。
    外すもの：外枠、結論の文、ユーザーとAIの絵、作りものの曲の点、小さい説明。印はほかの図と同じ（×＝全曲の重心、★＝メモリなし）。
    メモリの矢印を上下の2本にしたのは、移動の向きがメモリや実験によって違い、1つに決まらないため。"""
    W, H = 前.幅pt["全"], 180
    fig, ax, 字, 矢 = 台紙(W, H)
    y, 列 = 116, ((52, "曖昧", 46), (262, "はっきり", 16))
    字(W / 2, 17, "プロンプトの書き方", 8, fontweight="bold")
    ax.plot([24, W - 24], [27, 27], color="#999999", lw=0.6)
    for 左, 題, 長 in 列:
        星 = 左 + 78
        字(星, 38, 題, 7.4)
        矢((左 + 6, y), (星 - 8, y), 1.8, "#8A8A8A", 11)
        字((左 + 星) / 2 - 1, y - 9, "課題", 8, color="#555555", fontweight="bold")
        for 向 in (-1, 1):
            矢((星, y + 向 * 5), (星, y + 向 * (5 + 長)), 2.6, 赤, 13)
        字(星 + 10, y - 5 - 長 / 2 - 2, "メモリ", 8, ha="left", color=赤, fontweight="bold")
        ax.plot(左, y, "x", ms=5, color="black", mew=1.1, zorder=9)
        ax.plot(星, y, "*", ms=9, color=前.濃灰, mec="black", mew=0.5, zorder=10)
        字(左, y + 12, "全曲の重心", 6.6)
        字(星 + 10, y, "メモリなし", 6.6, ha="left")
    保存(fig, 39, "重心の要因", 0)


def 図31(m: dict, R: pd.DataFrame) -> None:
    """略した名前の凡例を、P13 の右の空いた所に足す。余白で狭くなる分、マスの幅を少し広げて、ジャンル名がマスに収まるようにする。"""
    def 受け(fig, 番号, キー):
        for ax in fig.axes:
            for r in ax.patches:
                r.set_x(r.get_x() - 0.015)
                r.set_width(r.get_width() + 0.03)
        ax = fig.axes[-1]
        右 = max(r.get_x() + r.get_width() for a in fig.axes for r in a.patches)
        ax.text(右, 0.5, "cont. classical ＝ contemporary classical", fontsize=6.3, ha="right", va="center", color="#555555")
        保存(fig, 番号, キー)
    過.保存 = 受け
    過.図31(m, R)
    過.保存 = 保存


def main(番号: list[int]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    描く番号.update(番号 or range(25, 40))
    要る = 描く番号.__contains__
    m, R = 過.材料()
    前.体裁をそろえる()
    for n, f in ((26, lambda: 図26(m)), (27, lambda: 図27(m, R)), (28, lambda: 図28(m, R)), (29, lambda: 図29(m, R)),
                 (30, lambda: 図30(m, R)), (31, lambda: 図31(m, R)), (32, lambda: 過.図32(m, R)), (33, lambda: 図33(m, R)),
                 (34, 図34), (35, 図35), (39, 図39), (25, 図25)):
        if 要る(n):
            f()
    if 描く番号 & {36, 37, 38}:
        d = 過.実験3の材料()
        for n, f in ((36, lambda: 図36(d)), (37, lambda: 過.図37(m, d)), (38, lambda: 図38(d))):
            if 要る(n):
                f()


def 図29(m: dict, R: pd.DataFrame) -> None:
    """そのまま（余白だけ）。いまの道具は図30も一緒に描くので、図30は書き出さない。"""
    残 = 30 in 描く番号
    描く番号.discard(30)
    過.図29と30(m, R)
    if 残:
        描く番号.add(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("番号", nargs="*", type=int)
    main(p.parse_args().番号)
