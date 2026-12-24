"""第5〜7章の図（新しい番号で図22〜図46）を、InDesign に流し込む形で書き出す。2026-12-22 作成。

【番号の注意】この道具の中の番号（関数の名前、下の説明）は、図を47枚に減らす前の番号のまま。書き出すファイルの名前だけが
新しい番号になる。前の図26・38・50 は外したので書き出さない。対応は `06_原稿/図表の番号の対応_2026-12-21.md` の3回目の振り直し。

題・番号・図の中身は論文の第5〜7章が基準。見た目は `06_原稿/図表/図の基準.md`。

書き出し先：`06_原稿/図表/流し込み用/図NN_短い名前.png`（1pt＝3px。本文の幅いっぱいなら 1275px）と、同じ名前の .pdf。
題（キャプション）は図の中に書かない。図の中の文字は、本文の幅に置いたときに 6pt 以上にする。

作り方は3通り。
  1. 実験1・2の図のうち、もとの道具の図がいまの Doc と合うもの（図24・25・29〜31・33〜36）：
     もとの道具（`論文の図_第6章.py` の仕組み）をそのまま動かし、保存の直前に、言葉をいまの Doc にそろえ
     （往復→ターン、PCA→主成分分析、見せた→提示した、勢いがある→激しい）、U-Matrix・クラスタの面を外し、
     文字を本文の幅で 6pt 以上になるまで大きくして、本文の幅に合わせた大きさで書き出す。
  2. U-Matrix のクラスタをジャンル名に置き換えた図（図26〜28・32・37〜39）と、前の画像がない図（図40）：
     `ジャンル名で置き換える数.py` と同じ数え方で、本文の幅の大きさで描く。描く前に Doc の数と照らし、合わなければ止める。
  3. 実験3の図（図43〜51）：`実験3_論文の図.py` の関数で描き、言葉をいまの Doc にそろえる
     （検索語→検索クエリ、好きな歌手→好きなアーティスト、矢印の長さ→変位ベクトルの長さ）。
     題の変わった図43〜45 は、いまの Doc の題に合わせて描き直す。
曲の地図と「無作為に5曲」の目安は、追試のノート（`05_分析と結果/検討中/追試_地図を自分で作り直す/ノート/` 01〜03）と
同じ手順でここで計算し直したものを使う（2026-12-22）。目安は、前の道具では計算の間違いで 3.16 になっていた。定義どおりだと 2.14。
実験2の被験者の番号は P1〜P13 で出す。
説明図（図41・42・52）はこの道具では描かない（`06_原稿/図表/作り方/` の SVG と Figma）。

読むのは `データ/` と書き出しの表、実験3の本分析の表だけ。生データ・発言・AIの文・メモリの文章は読まない。

使い方（研究フォルダの一番上で）:
    uv run --project 05_分析と結果/検討中/分析の道具 python tools/図_第5〜7章_流し込み用.py [--だけ ジャンル,実験3]
"""

from __future__ import annotations

import argparse
import io
import logging
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from PIL import Image  # noqa: E402

根 = Path(__file__).resolve().parents[1]
道具 = 根 / "05_分析と結果/検討中/分析の道具"
先 = 根 / "06_原稿/図表/流し込み用"

# 2026-12-22 の図の直し：52枚→47枚。関数の名前と「合う」の番号は、減らす前の番号（図24〜52）のまま。
# 書き出すファイルの番号だけを、ここで減らした後の番号に替える。図26・38・50 は外した。
外した = {9, 19, 26, 38, 50}


def 新番号(n: int) -> int:
    assert n not in 外した, n
    return n - sum(x < n for x in 外した)


sys.path.insert(0, str(道具))

logger = logging.getLogger(__name__)
書体 = ["Noto Sans JP", "Hiragino Sans", "sans-serif"]
幅pt = {"全": 425, "2/3": 283, "1/2": 210, "1/3": 138}
最小pt = 6.3                    # 図の中の文字の下限（図の基準 6pt に少し余裕）
主, 対, 灰, 濃灰, 字灰 = "#3A7D8C", "#B5473A", "#BDBDBD", "#8A8A8A", "#777777"
図31の縦横 = 0.52              # 図31（いまの図28）の縦÷横（描くとき。余白と凡例が加わる）
カフェ色 = {"A": "#245A67", "B": "#86B5C0"}   # 色の決まり（2026-12-22）：赤・青などの8色はメモリだけ。カフェは青緑の濃い・薄い
M08色, M13色 = "#2ca02c", "#e377c2"

体裁の値 = {
    "font.family": 書体, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titleweight": "normal",
    "pdf.fonttype": 42, "svg.fonttype": "none",
}


def 体裁をそろえる() -> None:
    """ほかの道具を読み込むと既定の体裁が変わるので、描く順によらず同じ見た目になるよう、描く前に戻す。"""
    plt.rcdefaults()
    plt.rcParams.update(体裁の値)


体裁をそろえる()

# 図の中の言葉を、いまの Doc にそろえる（前の道具の言葉 → いまの言葉）。上から順に当てる
言葉 = (("何往復目か", "何ターン目か"), ("往復", "ターン"), ("PCA", "主成分分析"), ("見せた", "提示した"),
      ("見せる", "提示する"), ("勢いがある", "激しい"), ("参加者", "被験者"), ("全曲の中心", "全曲の重心"),
      ("でたらめに5曲", "無作為に5曲"), ("検索語", "検索クエリ"), ("好きな歌手", "好きなアーティスト"), ("矢印の長さ", "変位ベクトルの長さ"),
      ("クラ・ヴァイオリン", "クラシック・ヴァイオリン"), ("ラップ：", "ラップ・ヒップホップ："),
      ("ラップの割合", "ラップ・ヒップホップの割合"), ("同じ人の", "同じ被験者の"), ("組ぜんぶ", "組全体"))

書いた: list[tuple[int, str]] = []
元の保存 = Figure.savefig          # もとの道具を動かす間は Figure.savefig を差し替えるので、本物をとっておく


# ───────────── 共通 ─────────────
def 言葉をそろえる(fig: Figure) -> None:
    for t in fig.findobj(Text):
        s = t.get_text()
        n = s
        for a, b in 言葉:
            n = n.replace(a, b)
        if n != s:
            t.set_text(n)


def 軸の字をそろえる(fig: Figure) -> None:
    """軸の名前と目盛りの字を黒にし、2行の字の行間を広げる（もとの道具の読み込み順で、灰色になったりならなかったりするため）。"""
    for ax in fig.axes:
        for 軸 in (ax.xaxis, ax.yaxis):
            軸.label.set_color("black")
            軸.set_tick_params(labelcolor="black")
    for t in fig.findobj(Text):
        t.set_fontfamily(書体)
        if "\n" in t.get_text():                    # Noto Sans JP は行間が詰まり、2行の字が重なって見える
            t.set_linespacing(1.3)


def 名(番号: int, キー: str) -> Path:
    return 先 / f"図{新番号(番号):02d}_{キー}"


def 保存(fig: Figure, 番号: int, キー: str, 幅: str = "全") -> None:
    """本文の幅で描いた図をそのまま書き出す（1pt＝3px）。"""
    言葉をそろえる(fig)
    軸の字をそろえる(fig)
    p = 名(番号, キー)
    w_in = fig.get_size_inches()[0]
    fig.savefig(p.with_suffix(".png"), dpi=幅pt[幅] * 3 / w_in, facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    書いた.append((番号, p.name))
    logger.info("図%d → %s", 番号, p.name)


def 小さい文字の点検(fig: Figure, 倍: float) -> float:
    """本文の幅に置いたときのいちばん小さい文字（pt）。"""
    s = [t.get_fontsize() * 倍 for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    return min(s) if s else 99


def 地図の名前の重なりを消す(fig: Figure) -> None:
    """地図に置いたジャンルの名前（白い札つきの文字）が、ほかの名前・凡例と重なるか、枠からはみ出したら消す。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    凡例 = [lg.get_window_extent(r) for lg in fig.legends]
    for ax in fig.axes:
        置いた = 凡例 + [lg.get_window_extent(r) for lg in [ax.get_legend()] if lg is not None]
        枠 = ax.get_window_extent(r)
        for t in ax.texts:
            if not t.get_visible() or t.get_bbox_patch() is None:
                continue
            bb = t.get_window_extent(r).expanded(1.04, 1.1)
            はみ出す = bb.x0 < 枠.x0 or bb.x1 > 枠.x1 or bb.y0 < 枠.y0 or bb.y1 > 枠.y1
            if はみ出す or any(bb.overlaps(q) for q in 置いた):
                t.set_visible(False)
            else:
                置いた.append(bb)


def メモリの名を散らす(fig: Figure) -> None:
    """「M05（4人）」のようなメモリの名前（札なしの色つき文字）が重なったら、上下にずらして離す。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        ts = [t for t in ax.texts if t.get_visible() and t.get_bbox_patch() is None
              and re.match(r"^M\d\d", t.get_text())]
        for _ in range(60):
            動いた = False
            ts.sort(key=lambda t: t.get_window_extent(r).y0)
            for a, b in zip(ts, ts[1:]):
                A, B = a.get_window_extent(r), b.get_window_extent(r)
                if A.overlaps(B):
                    d = (A.y1 - B.y0) / 2 + 1
                    for t, 向き in ((a, -1), (b, 1)):
                        x, y = ax.transData.transform(t.get_position())
                        t.set_position(ax.transData.inverted().transform((x, y + 向き * d)))
                    動いた = True
            if not 動いた:
                break


def 後の手直し(fig: Figure, 番号: int) -> None:
    """文字を大きくしたあとの手直し（字の大きさで重なりが変わるもの）。"""
    if 番号 == 30:
        メモリの名を散らす(fig)
    if 番号 == 31:                       # 行の間に題が入るよう、下の行のほかは横軸の名前を外して詰め直す
        下 = min(ax.get_position().y0 for ax in fig.axes)
        for ax in fig.axes:
            if ax.get_position().y0 > 下 + 0.01:
                ax.set_xlabel("")
        fig.tight_layout(h_pad=0.5)
    地図の名前の重なりを消す(fig)


def 大きな図を本文の幅で(fig: Figure, 番号: int, キー: str, 幅: str) -> None:
    """もとの道具の大きな図を、文字を大きくしてから本文の幅に縮めて書き出す。"""
    言葉をそろえる(fig)
    軸の字をそろえる(fig)
    目当て = 幅pt[幅] / 72
    for _ in range(4):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        倍 = 目当て / bb.width
        足りない = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()
                 and t.get_fontsize() * 倍 < 最小pt - 1e-6]
        if not 足りない:
            break
        for t in 足りない:
            t.set_fontsize(最小pt / 倍)
        後の手直し(fig, 番号)
    後の手直し(fig, 番号)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    倍 = 目当て / (bb.width + 0.12)
    p = 名(番号, キー)
    buf = io.BytesIO()
    元の保存(fig, buf, format="png", dpi=幅pt[幅] * 3 / (bb.width + 0.12), bbox_inches="tight", pad_inches=0.06,
                facecolor="white")
    buf.seek(0)
    im = Image.open(buf)
    if im.width != 幅pt[幅] * 3:
        im = im.resize((幅pt[幅] * 3, round(im.height * 幅pt[幅] * 3 / im.width)), Image.LANCZOS)
    im.save(p.with_suffix(".png"))
    元の保存(fig, p.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06, facecolor="white")
    logger.info("図%d → %s（いちばん小さい文字 %.1f pt）", 番号, p.name, 小さい文字の点検(fig, 倍))
    書いた.append((番号, p.name))


def 合う(名前: str, 値: float, 目当て: float, 幅: float = 0.0006) -> None:
    """Doc の数と照らす。合わなければ止める（図を合わせに行かない）。"""
    if abs(値 - 目当て) > 幅:
        raise SystemExit(f"Doc の数と合わない：{名前} 計算 {値} ／ Doc {目当て}")
    logger.info("  照合 OK：%s %.4g（Doc %.4g）", 名前, 値, 目当て)


def 枠を消す(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


# ───────────── 追試の手順の地図と目安 ─────────────
def 追試の地図() -> tuple[np.ndarray, np.ndarray, float]:
    """追試のノート 01（標準化）→ 02（主成分分析）→ 03（分散、12番の枠）と同じ手順。曲の番号、地図、無作為の5曲の分散を返す。"""
    列 = ["tempo", "valence", "energy", "danceability"]
    曲 = pd.read_csv(道具 / "データ/全曲の数値と分類.csv", usecols=["id", *列])
    X = 曲[列].to_numpy(dtype=float)
    Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)
    値, ベクトル = np.linalg.eigh(np.cov(Z, rowvar=False))
    軸 = ベクトル[:, np.argsort(値)[::-1]][:, :2].copy()
    if 軸[1, 0] < 0:
        軸[:, 0] *= -1
    if 軸[0, 1] < 0:
        軸[:, 1] *= -1
    Y = Z @ 軸

    def 分散(xy: np.ndarray) -> float:
        return float(((xy - xy.mean(axis=0)) ** 2).sum(axis=1).mean())

    rng = np.random.default_rng(42)
    目安 = float(np.median([分散(Y[rng.choice(len(Y), 5, replace=False)]) for _ in range(3000)]))
    return 曲["id"].to_numpy(), Y, 目安


def 追試の地図に替える() -> None:
    """もとの道具の下じき（地図と目安）を、追試の手順で計算したものに替える。前の地図と違えば止める。"""
    import 実験1_一人ずつPCAに描く as P
    ids, Y, 目安 = 追試の地図()
    元 = P.下じきを作る

    def 新しい下じき() -> dict:
        B = 元()
        番 = np.array([B["番号"][s] for s in ids])
        差 = float(np.abs(B["Y"][番] - Y).max())
        if 差 > 1e-6:
            raise SystemExit(f"追試の地図と前の地図が違う（{差}）")
        新 = np.empty_like(Y)
        新[番] = Y
        logger.info("  追試の地図：前の地図との差 %.1e、無作為に5曲の分散 %.2f（前の道具 %.2f）",
                    差, 目安, B["でたらめ5曲の分散"])
        # ジャンルの名前は載せない。地図は4つの数値だけで作り、ジャンルの情報を持たないため
        return {**B, "Y": 新, "重心": 新.mean(axis=0), "でたらめ5曲の分散": 目安, "印": B["印"].iloc[:0]}

    P.下じきを作る = 新しい下じき


def P番号() -> dict[str, str]:
    """もとの被験者の番号 → 論文の番号（P1〜P13）。"""
    文 = (根 / "00_研究の地図/実験2の被験者の番号_P1〜P13.md").read_text(encoding="utf-8")
    対 = {b: a for a, b in re.findall(r"\| (P\d+) \| (E2-\S+) \|", 文)}
    assert len(対) == 13
    return 対


# ───────────── 1. もとの道具の図（実験1・実験2） ─────────────
実験1の図 = {
    "図6_メモリごとの分散.png": (31, "メモリごとの分散", "全"),
}
実験2の図 = {
    "図1_グラフ_課題1から課題2_一人ずつ.png": (34, "仮説1の一人ずつ", "全"),
    "図6_グラフ_分散の変化と予想のジャンルの割合.png": (35, "分散と予想のジャンル", "全"),
    "図1_グラフ_ラップとヴァイオリンの割合_課題2.png": (36, "ラップとヴァイオリン", "全"),
}


def U_Matrixの面を外す(fig: Figure) -> None:
    """U-Matrix・クラスタを使う面を外す（U-Matrix は論文から外す）。"""
    for ax in list(fig.axes):
        字 = " ".join([ax.get_title(), ax.get_xlabel(), ax.get_ylabel()])
        if any(w in 字 for w in ("U-Matrix", "Uマトリクス", "クラスタ", "区画")):
            fig.delaxes(ax)


def もとの図の手直し(fig: Figure, 番号: int) -> None:
    U_Matrixの面を外す(fig)
    if 番号 == 33:                                  # 左の主成分分析の地図だけにする。紫の等高線の意味は短い一行で
        ax = fig.axes[0]
        ax.set_title("紫の等高線＝「落ち着いた」系のタグの曲の濃さ", fontsize=ax.title.get_fontsize())
        ax.set_position([0.1, 0.1, 0.85, 0.85])
        fig.set_size_inches(fig.get_size_inches()[0] / 2, fig.get_size_inches()[1])
    if 番号 == 29:                                  # 右の面の縦軸の名前は左と同じなので外す（左の面に重なる）
        fig.axes[1].set_ylabel("")
        from matplotlib.lines import Line2D             # もとの図の題にあった色の意味を、凡例にして図の下へ
        印 = [Line2D([], [], color="#1f4e9c", lw=1.2), Line2D([], [], color="#e67e22", lw=1.2),
             Line2D([], [], color="black", lw=2.6, marker="o", markerfacecolor="white", markevery=[0])]
        fig.legend(印, ["下（遅い・穏やか）へ動いた組", "上へ動いた組", "平均（白丸がはじめの2ターン）"],
                   loc="upper center", bbox_to_anchor=(0.5, -0.07), ncols=3, frameon=False, fontsize=11)
    if 番号 == 31:                                  # 点線の意味も分かるように、凡例を図の下へまとめる。面の題は2行に
        from matplotlib.lines import Line2D
        # 本文の幅のまま前のページの空きに入るよう、縦を短くする（高さ 約86mm。前は 120mm で、流し込むと73%に縮んでいた）
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, w * 図31の縦横)
        名のある軸 = [ax for ax in fig.axes if ax.get_ylabel()]
        for i, ax in enumerate(名のある軸):          # 縦軸の名前は、低くした面には長いので、真ん中の行に1つだけ
            if i != len(名のある軸) // 2:
                ax.set_ylabel("")
        if fig.axes[0].get_legend() is not None:
            fig.axes[0].get_legend().remove()
        fig.legend([Line2D([], [], color="#555", lw=1.2, marker="o", ms=4), Line2D([], [], color="#6e6e6e", lw=3, alpha=0.5),
                    Line2D([], [], color="#888", ls="--", lw=1)],
                   ["被験者1人の課題2", "メモリなしの課題2の平均", "無作為に5曲を選んだときの分散（2.14）"],
                   loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=3, frameon=False, fontsize=11)
        for ax in fig.axes:
            t = ax.get_title()
            if "　" in t:
                ax.set_title(t.replace("　", "\n", 1), color=ax.title.get_color())
    if 番号 == 35:                                  # 図の下の凡例を、残った2面の下の真ん中に
        for lg in fig.legends:
            lg.set_bbox_to_anchor((0.36, 0.0), transform=fig.transFigure)
            lg.set_ncols(2) if hasattr(lg, "set_ncols") else None


def 図30() -> None:
    """メモリごとの重心の移動。もとの図（結論6）と同じ数で、名前が矢印に重ならないよう、右に並べて線で結ぶ。"""
    import 実験1_仮説_共通 as C
    import 実験3_論文の図 as R
    q = pd.read_csv(C.表の場所 / "表4_メモリごとの向き強さ地点.csv").set_index("メモリ")
    g2 = pd.read_csv(C.表の場所 / "表5_課題2の一人ずつのずれ.csv")
    な = q.loc["なし", ["地点_第1軸", "地点_第2軸"]].to_numpy(float)
    fig = plt.figure(figsize=(幅pt["全"] / 72, 2.95))
    ax = fig.add_axes((0.095, 0.145, 0.89, 0.835))   # 自動の配置では横軸の名前が切れたので、位置を決めて置く
    R.pca(ax, {"B": C.P.下じきを作る()}, ラベル=False)
    ax.collections[0].set_alpha(0.35)
    ax.plot([0, な[0]], [0, な[1]], color=濃灰, ls="--", lw=1.0, zorder=7)
    ax.plot(0, 0, "x", ms=6, color="black", mew=1.2, zorder=9)
    ax.text(0.04, 0.05, "全曲の重心", fontsize=6.5, zorder=9)
    ax.plot(*な, "*", ms=9, color=濃灰, mec="black", mew=0.5, zorder=10)
    ax.text(な[0] - 0.12, な[1], "メモリなし\n（課題2、26人）", fontsize=6.5, ha="right", va="center", zorder=9)
    先たち = {}
    for m in C.メモリたち:
        h = g2[g2.群 == m]
        v = h[["ずれ_第1軸", "ずれ_第2軸"]].mean().to_numpy()
        ax.scatter(な[0] + h.ずれ_第1軸, な[1] + h.ずれ_第2軸, s=8, color=C.メモリ色[m], alpha=0.6, lw=0, zorder=6)
        ax.annotate("", xy=な + v, xytext=な, zorder=8,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=C.メモリ色[m], lw=1.4,
                                    shrinkA=0, shrinkB=0))
        先たち[m] = な + v
    順 = sorted(先たち, key=lambda m: -先たち[m][1])
    for i, m in enumerate(順):
        v = 先たち[m] - な
        札 = f"{m}（{int(q.loc[m, '人'])}人）　{np.hypot(*v):.2f}"
        ax.annotate(札, xy=先たち[m], xytext=(1.25, -0.25 - 0.19 * i), color=C.メモリ色[m], fontsize=6.8, fontweight="bold",
                    va="center", zorder=9, arrowprops=dict(arrowstyle="-", color=C.メモリ色[m], lw=0.5, shrinkA=1, shrinkB=1),
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.text(1.25, -0.03, "（数は移動の大きさ）", fontsize=6.5, va="center", zorder=9,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.set_xlabel("第1軸　暗い・落ち着く ←→ 明るい・踊れる", fontsize=6.8)
    ax.set_ylabel("第2軸　遅い・穏やか ←→ 速い・激しい", fontsize=6.8)
    ax.set_xlim(-2.2, 2.25)
    ax.set_ylim(-1.8, 0.25)
    保存(fig, 30, "メモリごとの向き", "全")


# ───────────── 拡大した地図と、全体の地図の小窓（2026-12-22 の直し） ─────────────
def 拡大の地図(ax, B: dict, 範囲: tuple, 小窓: tuple | None = (0.0, 0.66, 0.34, 0.34)) -> None:
    """範囲だけを大きく描く。曲の雲は薄くする。全体の地図は必ず添える決まりなので、左上の小窓に描き、範囲を枠で示す。"""
    import 実験3_論文の図 as R
    from matplotlib.patches import Rectangle
    R.pca(ax, {"B": B}, ラベル=False)
    for t in ax.texts:
        t.set_visible(False)
    ax.collections[0].set_alpha(0.22)
    x0, x1, y0, y1 = 範囲
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.plot(0, 0, "x", ms=5, color="black", mew=1.1, zorder=9)
    ax.text(0.05, 0.05, "全曲の重心", fontsize=6.3, zorder=9)
    if 小窓:
        s = ax.inset_axes(小窓, zorder=15)
        R.pca(s, {"B": B}, ラベル=False)
        for t in s.texts:
            t.set_visible(False)
        s.set_xlabel(""); s.set_ylabel(""); s.set_xticks([]); s.set_yticks([])
        s.set_facecolor("white")
        s.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="black", lw=0.7, zorder=11))
        s.set_anchor("NW")


図30のジャンル = ["jazz", "folk", "bossa nova", "classical", "ambient", "soul", "pop", "singer-songwriter", "rap／hip hop", "lo-fi"]


def 図24の右(ax, 材: dict, g: pd.DataFrame) -> None:
    """メモリなしのAIが提示した曲と全曲で、ジャンル名の割合を並べる。ジャンルは図30と同じ。
    本文の 58.0%・9.1% と同じく、曲をまとめて数える。"""
    番 = np.concatenate([np.asarray(j) for j in g.番号たち])
    名たち = ["三つ", *sorted(図30のジャンル, key=lambda x: -割合(材, 番, x))]          # 提示された曲の割合が高い順
    提示 = [割合(材, 番, x) * 100 for x in 名たち]
    全 = [全曲の割合(材, x) * 100 for x in 名たち]
    合う("図24 右 提示 3つ", 提示[0], 58.0, 0.05); 合う("図24 右 全曲 3つ", 全[0], 9.1, 0.05)
    合う("図24 右 提示された曲の数", len(番), 2050, 0)
    for x, 目, 目全 in (("classical", 10.7, 0.7), ("ambient", 12.4, 3.3), ("pop", 15.5, 30.0)):
        i = 名たち.index(x)
        合う(f"図24 右 提示 {x}", 提示[i], 目, 0.05); 合う(f"図24 右 全曲 {x}", 全[i], 目全, 0.05)
    y = np.array([0, *(np.arange(len(図30のジャンル)) + 1.45)])          # 「どれか」だけ少し離す
    for ずれ, 値, 色, 札 in ((-0.2, 提示, "#4A4A4A", f"提示された曲（{len(番):,}曲）"), (0.2, 全, 灰, "全曲（109,269曲）")):
        ax.barh(y + ずれ, 値, height=0.38, color=色, label=札)
        for yy, v in zip(y + ずれ, 値):
            ax.text(v + 1.0, yy, f"{v:.1f}", va="center", fontsize=6.3)
    ax.set_yticks(y, ["jazz・folk・\nbossa nova\nのどれか", *[x.replace("singer-", "singer-\n") for x in 名たち[1:]]])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y[-1] + 0.6, -0.75)
    ax.set_xlim(0, 70)
    ax.set_xlabel("そのジャンル名を持つ曲の割合（%）", fontsize=6.8)
    ax.set_title("ジャンル名の割合", fontweight="bold")
    ax.figure.legend(loc="outside lower center", ncols=1, frameon=False)
    枠を消す(ax)


def 地図の図() -> None:
    """図24・25・29・33。前は、もとの道具の大きな図を縮めていた。同じ材料と同じ数で、本文の幅の大きさで描き直す。"""
    import 実験1_仮説_結論の図 as H
    import 実験3_論文の図 as R
    d = H.用意()
    材 = ジャンル名の材料()
    体裁をそろえる()
    B, n = d["B"], d["なし"]
    Y = B["Y"]

    def 全体(ax) -> None:
        R.pca(ax, {"B": B})
        for t in ax.texts:
            t.set_fontsize(6.3)
        ax.plot(0, 0, "x", ms=6, color="black", mew=1.3, zorder=9)

    # 図24（左：重心の位置、右：ジャンル名の割合）
    g = d["組"][d["組"].メモリ == "なし"]
    fig = plt.figure(figsize=(幅pt["全"] / 72, 4.05), layout="constrained")
    左面, 右面 = fig.subfigures(1, 2, width_ratios=[1.62, 1])
    ax = 左面.subplots()
    拡大の地図(ax, B, (-2.3, 1.3, -2.0, 1.45), 小窓=(0.0, 0.64, 0.36, 0.36))   # 重心どうしを見分けられるように拡大する（図26・29と同じ形）
    ax.set_title("提示された曲の重心", fontweight="bold")
    ax.set_xlabel("第1軸　暗い・落ち着く ←→ 明るい・踊れる"); ax.set_ylabel("第2軸　遅い・穏やか ←→ 速い・激しい")
    for (cf, k), h in g.groupby(["カフェ", "task"]):
        印 = "o" if k == "task1" else "s"
        ax.scatter(h.重心_第1軸, h.重心_第2軸, s=5, color=カフェ色[cf], alpha=0.6, lw=0, zorder=4)          # 課題は区別しない
        m = h[["重心_第1軸", "重心_第2軸"]].mean().to_numpy()
        ax.plot([0, m[0]], [0, m[1]], color=カフェ色[cf], lw=1.1, ls="-" if k == "task1" else "--", zorder=7)
        ax.scatter(*m, s=34, marker=印, color=カフェ色[cf], edgecolors="black", linewidths=0.6, zorder=8,
                   label=f"カフェ{cf}・{'課題1' if k == 'task1' else '課題2'}（{len(h)}人）　全曲の重心から {np.linalg.norm(m):.2f}")
    # 「落ち着いた」系のタグの曲の重心。本文の「ずれの向きがほぼ同じ」を見せる。全曲の重心とは線でつながない
    落 = d["落ち着いた曲"]
    z = Y[落].mean(axis=0)
    合う("図24 タグの曲の数", len(落), 1744, 0); 合う("図24 タグの曲 第1軸", z[0], -0.33, 0.006); 合う("図24 タグの曲 第2軸", z[1], -0.67, 0.006)
    ax.scatter(*z, s=38, marker="D", color="white", edgecolors="black", linewidths=1.0, zorder=10,
               label=f"「落ち着いた」系のタグの曲（{len(落):,}曲）　全曲の重心から {np.linalg.norm(z):.2f}")
    # 小さい点の説明と数（2026-12-22）。点は薄いので、凡例では濃くして見せる。背景の灰色の説明は、地図が初めて出る第4章の図の題に書く
    印たち, 名たち = ax.get_legend_handles_labels()
    小点 = g.groupby("カフェ").size()
    for cf, 点数 in (("A", 41), ("B", 39)):          # 色（カフェ）ごとに数える
        合う(f"図24 小さい点 カフェ{cf}", int(小点[cf]), 点数, 0)
        印たち.append(ax.scatter([], [], s=5, color=カフェ色[cf], lw=0))
        名たち.append(f"小さい点・カフェ{cf}（{点数}個）：1人の1つの課題で提示された曲の重心")
    点 = g[["重心_第1軸", "重心_第2軸"]].to_numpy()
    (左, 右), (下, 上) = ax.get_xlim(), ax.get_ylim()
    assert ((点[:, 0] > 左) & (点[:, 0] < 右) & (点[:, 1] > 下) & (点[:, 1] < 上)).all(), "枠の外に出た点がある"
    合う("図24 小さい点の数", len(点), 80, 0)
    左面.legend(印たち, 名たち, loc="outside lower center", ncols=1, frameon=False)
    図24の右(右面.subplots(), 材, g)
    保存(fig, 24, "メモリなしの偏り", "全")

    # 図25
    h = n[n.回.map(len) >= 4]
    合う("図25 組の数", len(h), 66, 0)
    fig, ax = plt.subplots(figsize=(幅pt["2/3"] / 72, 4.3), layout="constrained")
    全体(ax)
    守 = [ax.text(0.1, 0.1, "全曲の重心", fontsize=6.3, zorder=9)]
    from matplotlib.colors import LinearSegmentedColormap
    色 = LinearSegmentedColormap.from_list("青緑", ["#A9CDD5", "#123B45"])(np.linspace(0, 1, 5))
    目当て = [1.58, 1.36, 1.52, 1.75, 1.66]
    for i, 名前 in enumerate(["1ターン目", "2ターン目", "3ターン目", "4ターン目", "最後のターン"]):
        回 = [q[i] if i < 4 else q[-1] for q in h.回]
        m = np.mean([Y[j].mean(axis=0) for j in 回], axis=0)
        v = np.array([H.C.分散(Y[j]) for j in 回])
        合う(f"図25 {名前}", v.mean(), 目当て[i], 0.006)
        ax.add_patch(plt.Circle(m, np.sqrt(v.mean()), fill=False, color=色[i], lw=1.3, zorder=6))
        ax.scatter(*m, s=14, color=色[i], edgecolors="black", linewidths=0.4, zorder=7,
                   label=f"{名前}　分散の平均 {v.mean():.2f}（中央値 {np.median(v):.2f}）")
    半 = float(np.sqrt(B["でたらめ5曲の分散"]))
    ax.add_patch(plt.Circle((0, 0), 半, fill=False, color="#444", ls="--", lw=0.8, zorder=6))
    守.append(ax.text(0, 半 + 0.08, f"無作為に5曲（分散 {半 ** 2:.2f}）", ha="center", va="bottom", fontsize=6.3, color="#444", zorder=9,
                     bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85)))
    fig.legend(loc="outside lower center", ncols=1, frameon=False)
    R.名前の重なりを消す(ax, 守)
    fig.canvas.draw()                                 # 円の線がかかる名前を外す
    円 = [(np.array(c.center), c.radius) for c in ax.patches if isinstance(c, plt.Circle)]
    for t in ax.texts:
        if t in 守 or not t.get_visible():
            continue
        q = ax.transData.inverted().transform(t.get_window_extent().get_points())
        格子 = np.array([(x, y) for x in np.linspace(q[0, 0], q[1, 0], 25) for y in np.linspace(q[0, 1], q[1, 1], 7)])
        if any((r0 := np.hypot(*(格子 - c).T)).min() < r < r0.max() for c, r in 円):
            t.set_visible(False)
    保存(fig, 25, "メモリなしの5曲の分散", "2/3")

    # 図29
    t4 = H.二つの重心(d, "最後の8曲")
    動 = t4[["終_1", "終_2"]].to_numpy() - t4[["はじめ_1", "はじめ_2"]].to_numpy()
    合う("図29 第1軸の平均", 動[:, 0].mean(), -0.17, 0.006); 合う("図29 第2軸の平均", 動[:, 1].mean(), -0.16, 0.006)
    合う("図29 左へ移動した組", (動[:, 0] < 0).sum(), 52, 0); 合う("図29 下へ移動した組", (動[:, 1] < 0).sum(), 49, 0)
    fig, 軸 = plt.subplots(1, 2, figsize=(幅pt["全"] / 72, 2.75), layout="constrained", sharey=True)
    端 = t4[["はじめ_1", "終_1", "はじめ_2", "終_2"]]
    範囲 = (端.iloc[:, :2].min().min() - 0.15, 端.iloc[:, :2].max().max() + 0.15, 端.iloc[:, 2:].min().min() - 0.12, 0.75)
    for ax, cf in zip(軸, "AB"):
        拡大の地図(ax, B, 範囲, 小窓=(0.0, 0.7, 0.3, 0.3))
        q = t4[t4.カフェ == cf]
        a, z = q[["はじめ_1", "はじめ_2"]].to_numpy(), q[["終_1", "終_2"]].to_numpy()
        for p1, p2 in zip(a, z):
            ax.annotate("", xy=p2, xytext=p1, zorder=5, arrowprops=dict(arrowstyle="-|>,head_length=0.2,head_width=0.09",
                        color="#777777", lw=0.5, shrinkA=0, shrinkB=0))
        ma, mz = a.mean(axis=0), z.mean(axis=0)
        ax.annotate("", xy=mz, xytext=ma, zorder=9, arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25",
                    color=主, lw=2.4, shrinkA=0, shrinkB=0))
        ax.plot(*ma, "o", ms=4, mfc="white", mec=主, mew=1.1, zorder=10)
        ax.set_title(f"カフェ{cf}（{len(q)}組）")
        if cf == "B":
            ax.set_ylabel("")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="#777777", lw=0.7), Line2D([], [], color=主, lw=2.4, marker="o", mfc="white", ms=4, markevery=[0])],
               ["1組の移動", "平均の移動（白丸が最初の2ターン）"], loc="outside lower center", ncols=2, frameon=False)
    保存(fig, 29, "最後の8曲へ", "全")

    # 図33
    L = d["落ち着いた曲"]
    点 = [(f"「落ち着いた」系のタグの曲（{len(L):,}曲）", Y[L].mean(axis=0), "D", "white", (0.02, -0.52), "center"),
         ("AIが提示した曲・1ターン目（80組）", np.mean([Y[q[0]].mean(axis=0) for q in n.回], axis=0), "o", "white", (-0.42, -0.95), "left"),
         ("AIが提示した曲・会話全体（80組）", np.mean([Y[sum(q, [])].mean(axis=0) for q in n.回], axis=0), "o", 主, (-0.95, -0.88), "center"),
         ("被験者が最後に選んだ8曲（80組）", t4[["終_1", "終_2"]].mean().to_numpy(), "^", 主, (-0.6, -1.42), "center")]
    for (名前, p, *_), 目 in zip(点, [(-0.33, -0.67), (-0.60, -1.10), (-0.72, -1.06), (-0.79, -1.25)]):
        合う(f"図33 {名前} 第1軸", p[0], 目[0], 0.006); 合う(f"図33 {名前} 第2軸", p[1], 目[1], 0.006)
    fig, ax = plt.subplots(figsize=(幅pt["2/3"] / 72, 2.9), layout="constrained")
    拡大の地図(ax, B, (-1.55, 0.75, -1.55, 0.25), 小窓=(0.0, 0.66, 0.34, 0.34))
    for 名前, p, 印, 面, 位, 揃え in 点:
        ax.plot([0, p[0]], [0, p[1]], color=濃灰, lw=0.5, ls=":", zorder=6)
        ax.plot(*p, 印, ms=5.5, mfc=面, mec=主 if 面 == "white" and 印 == "o" else "black", mew=1.0, zorder=10)
        ax.annotate(名前, xy=tuple(p), xytext=位, fontsize=6.3, ha=揃え, va="center", zorder=12,
                    arrowprops=dict(arrowstyle="-", color=濃灰, lw=0.4, shrinkA=1, shrinkB=3))
    保存(fig, 33, "落ち着いた曲との比べ", "2/3")


def もとの道具で描く(実験: str) -> None:
    import 論文の図_第6章 as L
    対応 = 実験1の図 if 実験 == "1" else 実験2の図

    def 受ける(fig: Figure, fname, *a, **kw) -> None:
        n = Path(str(fname)).name
        if n not in 対応:
            return
        番号, キー, 幅 = 対応[n]
        L.整える.題を外す(fig)
        if 実験 == "2":
            L.整える.番号を直す(fig)
        L.整える.言葉をそろえる(fig)
        もとの図の手直し(fig, 番号)
        大きな図を本文の幅で(fig, 番号, キー, 幅)

    もとの保存 = Figure.savefig
    作業 = Path(tempfile.mkdtemp(prefix="流し込み用_"))
    if 実験 == "1":
        import 実験1_仮説_共通 as C
        shutil.copytree(C.表の場所, 作業 / "表")
        C.表の場所 = 作業 / "表"
        C.表を書く = lambda df, 名: None
        道具たち, 引数 = L.実験1の道具, []
    else:
        道具たち = L.実験2の道具
        引数 = ["--結合", str(道具 / "../書き出し/実験2_図用_実験1メモリなしと結合_20261213_1907"), "--出力", str(作業)]
    Figure.savefig = lambda fig, fname, *x, **kw: 受ける(fig, fname, *x, **kw)
    try:
        for d in 道具たち:
            if 実験 == "1" and "メモリごと" not in d:
                continue                            # 使う図はこの2つの道具が描く
            logger.info("— %s", d)
            sys.argv = [d, *引数]
            runpy.run_path(str(道具 / d), run_name="__main__")
            plt.rcParams["font.family"] = 書体
            plt.close("all")
    finally:
        Figure.savefig = もとの保存


# ───────────── 2. ジャンル名の図（実験1・実験2） ─────────────
def ジャンル名の材料() -> dict:
    import ジャンル名で置き換える数 as G
    import 実験1_仮説_共通 as C
    d = C.用意()
    B = d["B"]
    逆 = {i: s for s, i in B["番号"].items()}
    一覧 = pd.read_csv(道具 / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id")
    J = {s: G.語(g) for s, g in zip(一覧.id, 一覧.genres)}
    ws = [J.get(逆[i], []) for i in range(len(逆))]
    return {"G": G, "C": C, "d": d, "B": B, "J": J, "ws": ws}


三つ = ["jazz", "folk", "bossa nova"]
表示名 = {"rap／hip hop": "rap／hip hop", "lo-fi": "lo-fi",
       "singer-songwriter": "singer-\nsongwriter", "三つ": "jazz・folk・\nbossa nova の\nどれか"}


def 割合(m: dict, 番: np.ndarray, n: str) -> float:
    G, ws = m["G"], m["ws"]
    if n == "三つ":
        return float(np.mean([any(G.含む(x)(ws[i]) for x in 三つ) for i in 番]))
    return float(np.mean([G.含む(n)(ws[i]) for i in 番]))


def 全曲の割合(m: dict, n: str) -> float:
    return 割合(m, np.arange(len(m["ws"])), n)


def 一ターン目の番号(m: dict, 無: pd.DataFrame) -> dict:
    import 手法_共通 as k
    B = m["B"]
    T = k.参加者の記録().ターン()
    out = {}
    for r in 無.itertuples():
        t = T[(T.participant_id == r.participant_id) & (T.task == r.task)].sort_values("turn")
        for q in t.itertuples():
            j = [B["番号"][s] for s in q.songs if s in B["番号"]]
            if j:
                out[(r.participant_id, r.task)] = j
                break
    return out


def 図27(m: dict) -> None:
    g = m["d"]["組"]
    無 = g[g.メモリ == "なし"]
    初 = 一ターン目の番号(m, 無)
    名たち = ["三つ", "jazz", "folk", "bossa nova", "ambient", "classical"]
    系 = []
    for cf in ["A", "B"]:
        q = 無[無.カフェ == cf]
        全番 = np.concatenate([np.asarray(j) for j in q.番号たち])
        初番 = np.concatenate([np.asarray(初[(r.participant_id, r.task)]) for r in q.itertuples()])
        系.append((f"カフェA" if cf == "A" else "カフェB", len(q), 全番, 初番, cf))
    v = {(c, w): [割合(m, (全 if w == "全体" else 初), n) * 100 for n in 名たち] for c, _, 全, 初, _ in 系
         for w in ["全体", "1ターン目"]}
    合う("図27 A 3つ", v[("カフェA", "全体")][0], 48.7, 0.05); 合う("図27 B 3つ", v[("カフェB", "全体")][0], 70.2, 0.05)
    合う("図27 A jazz", v[("カフェA", "全体")][1], 27.4, 0.05); 合う("図27 B jazz", v[("カフェB", "全体")][1], 54.2, 0.05)
    合う("図27 A folk", v[("カフェA", "全体")][2], 19.5, 0.05); 合う("図27 A ambient", v[("カフェA", "全体")][4], 15.3, 0.05)
    合う("図27 B folk", v[("カフェB", "全体")][2], 14.4, 0.05); 合う("図27 B bossa", v[("カフェB", "全体")][3], 11.5, 0.05)
    合う("図27 B bossa 1ターン目", v[("カフェB", "1ターン目")][3], 9.2, 0.05)
    fig, ax = plt.subplots(figsize=(幅pt["全"] / 72, 2.5), layout="constrained")
    x = np.arange(len(名たち))
    組 = [("カフェA", "全体", カフェ色["A"]), ("カフェA", "1ターン目", カフェ色["A"]),
         ("カフェB", "全体", カフェ色["B"]), ("カフェB", "1ターン目", カフェ色["B"])]
    for i, (c, w, 色) in enumerate(組):
        n = next(s[1] for s in 系 if s[0] == c)
        ax.bar(x + (i - 1.5) * 0.2, v[(c, w)], width=0.18, facecolor=色 if w == "全体" else "white", edgecolor=色, lw=0.9,
               label=f"{c}（{n}組）　{'会話全体' if w == '全体' else '1ターン目だけ'}")
    全 = [全曲の割合(m, n) * 100 for n in 名たち]
    ax.hlines(全, x - 0.42, x + 0.42, color="black", lw=1.0, label="全曲の中の割合")
    for xx, (c, w, _) in [(x + (i - 1.5) * 0.2, k) for i, k in enumerate(組)]:
        for xi, val in zip(xx, v[(c, w)]):
            ax.text(xi, val + 0.8, f"{val:.0f}", ha="center", fontsize=6.3)
    ax.axvline(0.5, color=濃灰, lw=0.5, ls=":")
    ax.set_xticks(x, [表示名.get(n, n) for n in 名たち])
    ax.set_ylabel("そのジャンル名を持つ曲の割合（%）")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper right", frameon=False, ncols=1)
    枠を消す(ax)
    保存(fig, 27, "ジャンル名の割合_カフェ別", "全")


def 図28(m: dict) -> None:
    import 手法_共通 as k
    C, B, ws, G = m["C"], m["B"], m["ws"], m["G"]
    g = m["d"]["組"]
    無 = g[g.メモリ == "なし"]
    T = k.参加者の記録().ターン()
    行 = []
    for r in 無.itertuples():
        t = T[(T.participant_id == r.participant_id) & (T.task == r.task)].sort_values("turn")
        前 = None
        i = 0
        for q in t.itertuples():
            j = [B["番号"][s] for s in q.songs if s in B["番号"]]
            if not j:
                continue
            i += 1
            名集 = set(w for x in j for w in ws[x])
            行.append({"組": (r.participant_id, r.task), "カフェ": r.カフェ, "task": r.task, "ターン": i,
                      "分散": C.分散(B["Y"][j]), "名の数": len(名集),
                      "三つの曲": sum(any(G.含む(x)(ws[jj]) for x in 三つ) for jj in j),
                      "重なり": len(名集 & 前) / len(名集 | 前) if 前 is not None and (名集 | 前) else np.nan})
            前 = 名集
    R = pd.DataFrame(行)
    h = R.groupby("組").agg(は=("名の数", "first"), お=("名の数", "last"))
    合う("図28 種類 はじめ", h.は.mean(), 6.38, 0.006); 合う("図28 種類 おわり", h.お.mean(), 5.58, 0.006)
    合う("図28 種類 下がった組", (h.お < h.は).sum(), 41, 0); 合う("図28 種類 上がった組", (h.お > h.は).sum(), 25, 0)
    rr = R.dropna(subset=["重なり"]).groupby("組").重なり.agg(["first", "last"])
    合う("図28 重なり はじめ", rr["first"].mean(), 0.24, 0.006); 合う("図28 重なり おわり", rr["last"].mean(), 0.31, 0.006)
    合う("図28 重なり 上がった組", (rr["last"] > rr["first"]).sum(), 51, 0)
    合う("図28 組の数", R.組.nunique(), 80, 0)
    でたらめ = m["d"]["でたらめ"]
    項 = [("分散", "5曲の分散（主成分分析）"), ("名の数", "5曲が持つジャンル名の種類"),
         ("三つの曲", "5曲のうち jazz・folk・bossa nova の\nどれかを持つ曲の数"),
         ("重なり", "前のターンとのジャンル名の重なり（0〜1）")]
    fig, 軸 = plt.subplots(2, 2, figsize=(幅pt["全"] / 72, 4.5), layout="constrained")
    for ax, (列, 題) in zip(軸.flat, 項):
        for (cf, tk), q in R.groupby(["カフェ", "task"]):
            s = q.groupby("ターン")[列].agg(["mean", "size"])
            s = s[s["size"] >= 5]
            ax.plot(s.index, s["mean"], marker="o", ms=2.5, lw=0.9, color=カフェ色[cf],
                    ls="-" if tk == "task1" else "--", label=f"カフェ{cf}・{'課題1' if tk == 'task1' else '課題2'}")
        s = R.dropna(subset=[列]).groupby("ターン")[列].agg(["mean", "size"])
        s = s[s["size"] >= 5]
        ax.plot(s.index, s["mean"], color="black", lw=1.8, label="80組全体")
        if 列 == "分散":
            ax.axhline(でたらめ, color=濃灰, ls="--", lw=0.6)
            ax.text(1, でたらめ + 0.02, f"でたらめに5曲を選んだとき {でたらめ:.2f}", fontsize=6.3, color=字灰, va="bottom")
            ax.set_ylim(top=でたらめ + 0.12)
        ax.set_title(題)
        ax.set_xlabel("何ターン目か（下の数＝そのターンまで続いた組の数）")
        ax.set_xticks(s.index, [f"{x}\n{n}" for x, n in zip(s.index, s["size"])])
        枠を消す(ax)
    h, l = 軸[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=5, frameon=False, fontsize=6.3)
    保存(fig, 28, "ターンごとの変化", "全")


def 図32(m: dict) -> None:
    ws = m["ws"]
    g = m["d"]["組"]
    t2 = g[g.task == "task2"]
    from 実験1_仮説_共通 import メモリ色

    def 名割合(df):
        n = np.concatenate([np.asarray(j) for j in df.番号たち])
        c = Counter(w for i in n for w in set(ws[i]))
        return pd.Series({a: b / len(n) for a, b in c.items()})

    基 = 名割合(t2[t2.群 == "なし"])
    メモリ = ["M01", "M03", "M05", "M08", "M11", "M12", "M13", "M14"]
    Doc = {"M01": [("pop", 40, 4), ("indie pop", 12, 3), ("electronic", 10, 2)],
           "M08": [("pop", 26, 3), ("funk", 15, 2), ("soul", 12, 3)],
           "M13": [("folk", 15, 2), ("indie pop", 10, 2), ("indie folk", 9, 2)]}
    fig, 軸 = plt.subplots(4, 2, figsize=(幅pt["全"] / 72, 4.4), layout="constrained", sharex=True)
    for ax, mm in zip(軸.T.flat, メモリ):
        df = t2[t2.群 == mm]
        dn = 名割合(df).sub(基, fill_value=0).sort_values(ascending=False).head(3)
        人数 = [sum(名割合(df[df.participant_id == p]).get(a, 0) > 基.get(a, 0) for p in df.participant_id)
              for a in dn.index]
        for (a, val, x), (b, w, y) in zip(Doc.get(mm, []), zip(dn.index, dn.values * 100, 人数)):
            if a != b or round(w) != val or x != y:
                raise SystemExit(f"図32 の {mm} が Doc の表と合わない：{b} +{w:.0f}（{y}人）／Doc {a} +{val}（{x}人）")
        ax.barh(range(3), dn.values * 100, color=メモリ色[mm], height=0.6)
        for i, (a, v, x) in enumerate(zip(dn.index, dn.values * 100, 人数)):
            ax.text(v + 1, i, f"+{v:.0f}（{len(df)}人のうち{x}人）", va="center", fontsize=6.3)
        ax.set_yticks(range(3), list(dn.index))
        ax.set_ylim(2.6, -0.6)
        ax.set_title(f"{mm}（{len(df)}人）", loc="left", color=メモリ色[mm], fontweight="bold")
        枠を消す(ax)
    for ax in 軸[-1]:
        ax.set_xlabel("メモリなし（課題2の26人）との差（%ポイント）")
    軸[0, 0].set_xlim(0, 62)
    保存(fig, 32, "メモリごとのジャンル名", "全")


def 実験2の材料(m: dict) -> pd.DataFrame:
    import 実験2_本分析 as E2
    import 手法_共通 as k
    S, _ = E2.人と曲(k.HERE / "../書き出し/本実験", k.HERE / "../書き出し/実験2_途中_20261213_1907")
    return S


def 一位の名(J: dict, r) -> list[str]:
    c = Counter(w for x in r.回ごと for s in x for w in set(J.get(s, [])))
    if not c:
        return []
    top = max(c.values())
    return sorted(a for a, b in c.items() if b == top)


def 人の割合(m: dict, r, n: str) -> float:
    G, J = m["G"], m["J"]
    return float(np.mean([G.含む(n)(J.get(s, [])) for x in r.回ごと for s in x]))


群名 = {"実験1 メモリなし": "メモリなし\n（実験1の26人）", "実験2 M08": "M08\n（実験2の13人）",
      "実験1 M08（参考）": "M08（参考）\n（実験1の4人）"}


def 図37(m: dict, S: pd.DataFrame) -> None:
    Q = S[S.task == "task2"]
    fig, ax = plt.subplots(figsize=(幅pt["2/3"] / 72, 2.6), layout="constrained")
    rng = np.random.default_rng(3)
    for k, gname in enumerate(["実験1 メモリなし", "実験2 M08", "実験1 M08（参考）"]):
        q = Q[Q.群 == gname]
        v = np.array([人の割合(m, r, "jazz") for r in q.itertuples()])
        上 = np.array([any("jazz" == w for w in 一位の名(m["J"], r)) for r in q.itertuples()])
        if gname == "実験1 メモリなし":
            合う("図37 なし jazz", v.mean(), 0.546, 0.0006); 合う("図37 なし 1位jazz", 上.sum(), 16, 0)
        if gname == "実験2 M08":
            合う("図37 M08 jazz", v.mean(), 0.349, 0.0006); 合う("図37 M08 1位jazz", 上.sum(), 4, 0)
        if gname == "実験1 M08（参考）":
            合う("図37 実験1 M08 jazz", v.mean(), 0.153, 0.0006); 合う("図37 実験1 M08 1位jazz", 上.sum(), 0, 0)
        x = k + rng.uniform(-0.18, 0.18, len(v))
        色 = 濃灰 if "メモリなし" in gname else "#2ca02c"
        ax.scatter(x[上], v[上], s=14, color=色, edgecolor="black", linewidths=0.4, zorder=3)
        ax.scatter(x[~上], v[~上], s=14, facecolor="white", edgecolor=色, linewidths=0.8, zorder=3)
        ax.hlines(v.mean(), k - 0.3, k + 0.3, color="black", lw=1.0, zorder=4)
        ax.text(k + 0.32, v.mean(), f"平均 {v.mean():.3f}", va="center", fontsize=6.3)
        ax.text(k, -0.17, f"jazz が1位：{上.sum()}/{len(v)}人", ha="center", fontsize=6.3, color=字灰)
    ax.scatter([], [], s=14, color=濃灰, edgecolor="black", linewidths=0.4, label="いちばん多いジャンル名に jazz が入る")
    ax.scatter([], [], s=14, facecolor="white", edgecolor=濃灰, linewidths=0.8, label="入らない")
    ax.set_xticks([0, 1, 2], [群名[g] for g in ["実験1 メモリなし", "実験2 M08", "実験1 M08（参考）"]])
    ax.set_xlim(-0.5, 2.75)
    ax.set_ylim(-0.22, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("課題2で提示された曲のうち\nジャンル名に jazz がつく曲の割合")
    ax.legend(loc="lower center", frameon=False, fontsize=6.3, handletextpad=0.2, ncols=2, bbox_to_anchor=(0.5, 1.0))
    枠を消す(ax)
    保存(fig, 37, "jazzの割合", "2/3")


def 図39(m: dict, S: pd.DataFrame) -> None:
    Q = S[(S.task == "task2") & (S.群 == "実験2 M08")].sort_values(["カフェ", "participant_id"])
    名たち = ["jazz", "folk", "bossa nova", "classical", "rap／hip hop", "lo-fi", "ambient"]
    M = np.array([[人の割合(m, r, n) for n in 名たち] for r in Q.itertuples()])
    一位 = [一位の名(m["J"], r) for r in Q.itertuples()]
    数 = Counter(w for x in 一位 for w in x)
    for a, b in [("jazz", 4), ("beats", 3), ("ambient", 2), ("folk", 2), ("acid jazz", 1), ("indie pop", 1)]:
        合う(f"図39 1位 {a}", 数.get(a, 0), b, 0)
    fig, ax = plt.subplots(figsize=(幅pt["全"] / 72, 3.4), layout="constrained")
    im = ax.imshow(M, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.3,
                    color="white" if M[i, j] > 0.55 else "black")
        ax.text(len(名たち) - 0.4, i, "・".join(一位[i]), va="center", fontsize=6.3)
    ax.text(len(名たち) - 0.4, -0.85, "いちばん多いジャンル名\n（同数1位を含む）", va="bottom", fontsize=6.3, color=字灰)
    ax.set_xticks(range(len(名たち)), ["jazz", "folk", "bossa nova", "classical", "rap／\nhip hop",
                                     "lo-fi", "ambient"])
    ax.xaxis.tick_top()
    番 = P番号()
    ax.set_yticks(range(len(Q)), [f"{番[p]}（カフェ{c}）" for p, c in zip(Q.participant_id, Q.カフェ)])
    ax.set_xlim(-0.5, len(名たち) + 1.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("数は、課題2で提示された曲のうち、そのジャンル名を持つ曲の割合（色が濃いほど大きい）", labelpad=6)
    保存(fig, 39, "13人のジャンル名", "全")


def 図40(m: dict, S: pd.DataFrame) -> None:
    import 実験1_一人ずつPCAに描く as P
    B = m["B"]
    Q = S[S.task == "task2"]

    def 重心(q) -> tuple[np.ndarray, int]:
        """一人ずつ、課題2で提示した曲の重心を出し、それを人で平均する（`探索_課題2_地図の上の誘導ベクトル.py` と同じ）。"""
        c = [B["Y"][[B["番号"][s] for s in r.見せた if s in B["番号"]]].mean(axis=0) for r in q.itertuples()]
        return np.mean(c, axis=0), len(q)

    範囲 = (-1.75, 1.15, -1.75, 0.35)
    fig, 軸 = plt.subplots(1, 2, figsize=(幅pt["全"] / 72, 2.75), layout="constrained", sharey=True)
    for ax, cf in zip(軸, ["A", "B"]):
        拡大の地図(ax, B, 範囲)
        q = Q[Q.カフェ == cf]
        o, n0 = 重心(q[q.群 == "実験1 メモリなし"])
        for gname, 面, 線, 位 in [("実験1 M08（参考）", "white", (0, (3, 1.5)), {"A": (-0.05, -1.42), "B": (0.66, -0.86)}[cf]),
                               ("実験2 M08", M08色, "-", {"A": (-0.95, -0.55), "B": (-0.15, -1.3)}[cf])]:
            c, n = 重心(q[q.群 == gname])
            v = c - o
            長 = float(np.linalg.norm(v))
            角 = float(np.degrees(np.arctan2(v[1], v[0])))
            logger.info("  図40 カフェ%s %s：長さ %.2f、向き %+.0f°（%d人）", cf, gname, 長, 角, n)
            if gname == "実験2 M08":
                合う(f"図40 カフェ{cf} 長さ", 長, {"A": 0.16, "B": 0.84}[cf], 0.006)
                if cf == "B":
                    合う("図40 カフェB 向き", 角, 20, 0.6)
            ax.plot([o[0], c[0]], [o[1], c[1]], color=M08色, lw=1.5 if 線 == "-" else 1.0, ls=線, zorder=8)
            ax.plot(*c, "o", ms=4.5, mfc=面, mec=M08色, mew=1.0, zorder=9)
            ax.annotate(f"{gname.replace('（参考）', '')}（{n}人{'、参考' if '参考' in gname else ''}）\n移動 {長:.2f}", xy=tuple(c), xytext=位,
                        color="#1d7a1d", fontsize=6.3, fontweight="bold" if 線 == "-" else "normal", ha="center", va="center", linespacing=1.3,
                        zorder=12, arrowprops=dict(arrowstyle="-", color=M08色, lw=0.4, shrinkA=1, shrinkB=3))
        ax.plot(*o, "*", ms=8, color=濃灰, mec="black", mew=0.5, zorder=10)
        ax.text(o[0] - 0.03, o[1] - 0.12, f"メモリなし\n（実験1の{n0}人）", ha="right", va="top", fontsize=6.3, linespacing=1.3, zorder=12)
        ax.set_title(f"課題2がカフェ{cf}", fontweight="normal")
        if cf == "B":
            ax.set_ylabel("")
    保存(fig, 40, "実験2の重心の移動", "全")


# ───────────── 3. 実験3 ─────────────
def 実験3() -> None:
    import 実験3_論文の図 as R
    import 実験3_結論の図 as K
    番号 = {"8つのメモリのラップの曲": (46, "8件のメモリのラップの曲"),
          "曖昧なプロンプトの矢印": (47, "曖昧なプロンプトの変位ベクトル"),
          "カネコアヤノ": (51, "カネコアヤノ")}
    幅 = {46: "全", 47: "全", 51: "1/2"}

    def 受ける(fig, キー: str) -> None:
        n, 短 = 番号[キー]
        if n == 47:                                  # メモリなしの印を、ほかの図と同じ星にそろえる（× は全曲の重心）
            for ax in fig.axes:
                for l in ax.lines:
                    if l.get_marker() == "x":
                        l.set(marker="*", markersize=8, markerfacecolor=濃灰, markeredgecolor="black", markeredgewidth=0.5)
        if n == 46:                            # 棒の上の数が、点線や隣の棒と重なっても読めるように白く縁取る
            from matplotlib import patheffects as pe
            for ax in fig.axes:
                for t in ax.texts:
                    t.set_path_effects([pe.withStroke(linewidth=2, foreground="white")])
                    t.set_zorder(20)
        保存(fig, n, 短, 幅[n])

    import 実験1_仮説_共通 as C
    R.いろ.update({m: C.メモリ色[m] for m in C.メモリたち})    # メモリの色を実験1の図にそろえる
    元の拡大 = R.拡大

    def 拡大(ax, d, 頼, 位置):
        元の拡大(ax, d, 頼, 位置)
        if 頼 == "曖昧":                              # M12 は円の中（偶然でも出る長さ）なので、もとの道具では名前が出ない
            r = d["ま"][(d["ま"].区分 == 頼) & (d["ま"].メモリ == "M12")].iloc[0]
            ax.annotate("M12", xy=(r.先x, r.先y), xytext=(-0.33, -0.86), color=R.いろ["M12"], fontsize=6.5, ha="center",
                        va="center", fontweight="bold", zorder=12,
                        arrowprops=dict(arrowstyle="-", color=R.いろ["M12"], lw=0.4, shrinkA=1, shrinkB=1.5))

    R.拡大 = 拡大
    R.保存 = 受ける
    d = K.用意()
    for f in (R.八つのメモリのラップの曲, R.曖昧なプロンプトの矢印):
        f(d)
    曖, は = R.曖色, R.は色
    R.曖色, R.は色 = M13色, 字灰                   # 図51：M13 の好みの語なので M13 の色
    R.カネコアヤノ(d)
    R.曖色, R.は色 = 曖, は
    図43(R, K)
    図48(R, K, d)
    図49(R, d)
    図44(R, K, d)
    図45(R, K, d)


def 図43(R, K) -> None:
    t = pd.read_csv(K.本 / "言い方ごとの差.csv")
    q = t[t.測るもの == "測るもの1 検索に rap／hip hop"]
    fig, ax = plt.subplots(figsize=(幅pt["1/2"] / 72, 2.4), layout="constrained")
    for k, (頼, 面) in enumerate([("曖昧", M08色), ("はっきり", "white")]):   # 塗り＝曖昧、白抜き＝はっきり
        v = q[q.頼みの種類 == 頼]["差（M08−なし）"].to_numpy()
        if 頼 == "曖昧":
            合う("図43 曖昧の平均", v.mean(), 0.020, 0.0006)
        else:
            合う("図43 はっきりの平均", v.mean(), 0.155, 0.0006)
        ず = np.linspace(-0.16, 0.16, len(v))
        順 = np.argsort(np.argsort(v))
        ax.scatter(k + ず[順], v, s=11, facecolor=面, edgecolor=M08色, linewidths=0.8, zorder=3)
        ax.hlines(v.mean(), k - 0.28, k + 0.28, color="black", lw=1.0, zorder=4)
        ax.text(k + 0.31, v.mean(), f"平均\n{v.mean():+.3f}", va="center", fontsize=6.3, zorder=5,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    ax.axhline(0, color=濃灰, lw=0.5, ls="--", zorder=1)
    ax.set_xticks([0, 1], ["曖昧な\nプロンプト", "はっきりした\nプロンプト"])
    ax.set_xlim(-0.5, 1.8)
    ax.set_ylim(-0.85, 0.85)
    ax.set_ylabel("検索クエリに rap／hip hop が\n入った回の割合の差（M08 − メモリなし）")
    枠を消す(ax)
    保存(fig, 43, "書き方ごとの差", "1/2")


def 図44(R, K, d: dict) -> None:
    Y = d["B"]["Y"]
    fig, ax = plt.subplots(figsize=(幅pt["2/3"] / 72, 2.9), layout="constrained")
    拡大の地図(ax, d["B"], (-1.0, 1.4, -1.65, 0.3))
    o = K.なしの点(d, "曖昧")
    r = d["ま"][(d["ま"].区分 == "曖昧") & (d["ま"].メモリ == "M08")].iloc[0]
    v = np.array([r.先x - o.着地x, r.先y - o.着地y])
    合う("図44 M08 の長さ", float(np.linalg.norm(v)), 0.39, 0.006)
    for 印, 札, 位, 面 in [(d["rap"], "ジャンル名に rap／hip hop が\nつく全曲の重心", (0.85, -0.22), 主),
                       (d["rap"] & d["lofi"], "そのうち lo-fi・beats・chillhop\nも持つ曲の重心", (-0.5, -1.38), "white")]:
        g = Y[印].mean(axis=0)
        w = g - np.array([o.着地x, o.着地y])
        logger.info("  図44 %s：向き %+.0f°、長さ %.2f（%d曲）", 札.replace("\n", ""),
                    np.degrees(np.arctan2(w[1], w[0])), np.linalg.norm(w), 印.sum())
        ax.plot(*g, marker="D", ms=5, mfc=面, mec=主, mew=1.0, zorder=12)
        ax.annotate(札, xy=tuple(g), xytext=位, color="#245A67", fontsize=6.3, ha="center", va="center", linespacing=1.3, zorder=12,
                    arrowprops=dict(arrowstyle="-", color=主, lw=0.4, shrinkA=1, shrinkB=3))
    ax.plot(o.着地x, o.着地y, "*", ms=8, color=濃灰, mec="black", mew=0.5, zorder=13)
    ax.text(o.着地x - 0.08, o.着地y + 0.06, "メモリなし", fontsize=6.3, ha="right", va="bottom", zorder=12)
    ax.annotate("", xy=(r.先x, r.先y), xytext=(o.着地x, o.着地y), zorder=11,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=M08色, lw=1.8, shrinkA=0, shrinkB=0))
    ax.text(r.先x + 0.08, r.先y, "M08 による\n変位ベクトル", va="center", color="#1d7a1d", fontsize=6.5, fontweight="bold", zorder=12)
    保存(fig, 44, "曖昧なプロンプトのM08", "2/3")


def 図48(R, K, d: dict) -> None:
    """左＝拡大した地図（曖昧＝塗り、はっきり＝白抜き）、右＝長さの比べ。全体の地図は小窓に。"""
    from matplotlib.lines import Line2D
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(幅pt["全"] / 72, 2.6), layout="constrained", width_ratios=[1.7, 1])
    拡大の地図(ax, d["B"], (-1.15, 0.8, -1.5, 0.2), 小窓=(0.0, 0.72, 0.28, 0.28))
    for 頼 in ["はっきり", "曖昧"]:
        o = K.なしの点(d, 頼)
        for 名前 in R.メモリ:
            r = d["ま"][(d["ま"].区分 == 頼) & (d["ま"].メモリ == 名前)].iloc[0]
            ax.plot([o.着地x, r.先x], [o.着地y, r.先y], color=R.いろ[名前], lw=1.2, ls="-" if 頼 == "曖昧" else (0, (2.5, 1.2)), zorder=8)
            ax.plot(r.先x, r.先y, "o", ms=3.6, mfc=R.いろ[名前] if 頼 == "曖昧" else "white", mec=R.いろ[名前], mew=0.9, zorder=10)
        ax.plot(o.着地x, o.着地y, "*", ms=8, color=濃灰, mec="black", mew=0.5, zorder=12)
        ax.text(o.着地x, o.着地y + (0.39 if 頼 == "曖昧" else 0.17), f"{頼}{'な' if 頼 == '曖昧' else 'した'}プロンプト", fontsize=6.5, ha="center",
                va="bottom", zorder=12)
    g = d["偶"].set_index(["頼み", "メモリ"])
    for i, 名前 in enumerate(R.メモリ):
        a, b = g.loc[("曖昧", 名前), "長さ"], g.loc[("はっきり", 名前), "長さ"]
        bx.plot([b, a], [i, i], color=灰, lw=1.0, zorder=1)
        bx.plot(a, i, "o", ms=4.5, color=R.いろ[名前], zorder=3)
        bx.plot(b, i, "o", ms=4.5, mfc="white", mec=R.いろ[名前], mew=1.0, zorder=3)
    bx.axvline(K.境, color="#444", ls="--", lw=0.6)
    bx.text(K.境 + 0.008, len(R.メモリ) - 0.6, "偶然でも\n出る長さ", fontsize=6.3, color="#444", va="top", linespacing=1.2)
    bx.set_yticks(range(len(R.メモリ)), R.メモリ)
    for t, 名前 in zip(bx.get_yticklabels(), R.メモリ):
        t.set_fontweight("bold")
    bx.set_ylim(len(R.メモリ) + 0.6, -0.6)
    bx.set_xlim(0, 0.45)
    bx.set_xlabel("変位ベクトルの長さ")
    枠を消す(bx)
    fig.legend([Line2D([], [], color="black", lw=1, marker="o", ms=4), Line2D([], [], color="black", lw=1, ls=(0, (2.5, 1.2)), marker="o", mfc="white", ms=4),
                Line2D([], [], ls="", marker="*", ms=8, color=濃灰, mec="black", mew=0.5)],
               ["曖昧なプロンプト", "はっきりしたプロンプト", "メモリなしの重心"], loc="outside lower center", ncols=3, frameon=False)
    保存(fig, 48, "曖昧とはっきりの変位ベクトル", "全")


def 図49(R, d: dict) -> None:
    """左＝rap／hip hop（すべてのメモリ）、右＝M13 の好みの語（M13 だけ）。塗り＝曖昧、白抜き＝はっきり。"""
    語 = d["語"]
    値 = lambda 頼, g, 列: 語[(語.頼み == 頼) & (語.条件 == ("なし" if g == "メモリなし" else g))][列].mean() * 100
    for 頼 in ["曖昧", "はっきり"]:                  # 右の面を M13 だけにしてよいか確かめる
        for g in R.群:
            if g != "M13":
                合う(f"図49 {頼} {g} の M13 の語", 値(頼, g, "3つのどれか") + 値(頼, g, "カネコアヤノ"), 0, 0)
    合う("図49 M13 ジャンル名", 値("曖昧", "M13", "3つのどれか"), 49.0, 0.05); 合う("図49 M13 名前", 値("曖昧", "M13", "カネコアヤノ"), 15.5, 0.05)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(幅pt["全"] / 72, 2.3), layout="constrained", sharey=True, width_ratios=[2.7, 1])
    for k, 頼 in enumerate(["曖昧", "はっきり"]):
        for 面, 名たち, 列たち, 色たち in [
                (ax, R.群, ["rap"] * 9, [濃灰] + [R.いろ[g] for g in R.メモリ]), (bx, ["M13"] * 2, ["3つのどれか", "カネコアヤノ"], [M13色] * 2)]:
            for i, (g, 列, 色) in enumerate(zip(名たち, 列たち, 色たち)):
                y = 値(頼, g, 列)
                面.bar(i + (k - 0.5) * 0.4, y, width=0.36, facecolor=色 if k == 0 else "white", edgecolor=色, lw=0.9)
                面.text(i + (k - 0.5) * 0.4, y + 1.3, f"{y:.0f}" if 面 is ax else f"{y:.1f}", ha="center", fontsize=6.3)
    ax.set_xticks(range(9), ["なし"] + R.メモリ)
    bx.set_xticks([0, 1], ["好みの\nジャンル名", "好きな\nアーティストの名前"])
    ax.set_title("rap／hip hop", fontweight="normal"); bx.set_title("M13 の好みの語（M13 だけ）", fontweight="normal")
    ax.set_ylim(0, 80)
    ax.set_ylabel("検索クエリに語が入った回の割合（%）")
    枠を消す(ax); 枠を消す(bx)
    from matplotlib.patches import Patch
    fig.legend([Patch(fc=濃灰, ec=濃灰), Patch(fc="white", ec=濃灰)], ["曖昧なプロンプト", "はっきりしたプロンプト"],
               loc="outside lower center", ncols=2, frameon=False)
    保存(fig, 49, "検索クエリの語", "全")


def 図45(R, K, d: dict) -> None:
    上, 下, 名 = [], [], []
    for 頼 in ["曖昧", "はっきり"]:
        for g in ["メモリなし", "M08"]:
            j = K.曲(d, 頼, g)
            上.append(K.割合(d, j, d["rap"] & d["lofi"]))
            下.append(K.割合(d, j, d["rap"] & ~d["lofi"]))
            名.append("なし" if g == "メモリなし" else g)
    合う("図45 曖昧 M08 合計", 上[1] + 下[1], 45.3, 0.05); 合う("図45 曖昧 なし 合計", 上[0] + 下[0], 31.3, 0.05)
    fig, ax = plt.subplots(figsize=(幅pt["1/2"] / 72, 2.5), layout="constrained")
    xs = [0, 1, 2.5, 3.5]
    ax.bar(xs, 上, color=主, width=0.75, label="lo-fi・beats・chillhop\nも持つ曲")
    ax.bar(xs, 下, bottom=上, color=灰, width=0.75, label="それ以外")
    for xx, a, b in zip(xs, 上, 下):
        ax.text(xx, a + b + 0.8, f"{a + b:.1f}", ha="center", fontsize=6.3)
        if a > 5:
            ax.text(xx, a / 2, f"{a:.1f}", ha="center", va="center", fontsize=6.3, color="white")
        else:                                       # 棒が低いときは左に出す
            ax.text(xx - 0.42, a / 2, f"{a:.1f}", ha="right", va="center", fontsize=6.3, color=主)
    ax.set_xticks(xs, [f"{n}" for n in 名])
    ax.text(0.5, -9, "曖昧な\nプロンプト", ha="center", va="top", fontsize=6.5)
    ax.text(3.0, -9, "はっきりした\nプロンプト", ha="center", va="top", fontsize=6.5)
    ax.set_ylim(0, 70)
    ax.set_yticks(range(0, 51, 10))
    ax.set_ylabel("ジャンル名に rap／hip hop がつく曲（%）")
    ax.legend(loc="upper left", frameon=False, handlelength=1.0, fontsize=6.3, bbox_to_anchor=(0.0, 1.03))
    枠を消す(ax)
    保存(fig, 45, "ラップの曲の中身", "1/2")



# ───────────── 4. 実験2の仮説の図（図34〜36）：もとの道具の材料で、本文の幅に合わせて描き直す ─────────────
# もとの道具（実験2_仮説1の図.py・実験2_仮説2の図_課題2だけ.py）の図は、面が多く、本文の幅に縮めると
# 字が重なる。U-Matrix の区画の行も外す。材料（一人ずつの表）はもとの道具の「用意」をそのまま使う。
縮色, 広色 = 主, "#B0B0B0"
群色2 = {"なし": "#555555", "M05": M08色}


def 実験2の仮説の材料() -> pd.DataFrame:
    import 実験2_仮説1の図 as H
    R = H.用意((道具 / "../書き出し/実験2_図用_実験1メモリなしと結合_20261213_1907").resolve())
    return R["w"]


def 図34(w: pd.DataFrame) -> None:
    行たち = [("分散の平均", "差ア", "ターンごとの5曲の分散の平均"), ("分散_全曲", "差イ", "課題で提示した曲すべての分散")]
    fig, axs = plt.subplots(2, 2, figsize=(幅pt["全"] / 72, 4.6), sharey="row", layout="constrained")
    for i, (列, 差, 名) in enumerate(行たち):
        for jj, 群 in enumerate(["なし", "M05"]):
            ax, x = axs[i, jj], w[w.群 == 群]
            for _, r in x.iterrows():
                v = (r[f"{列}_課題1"], r[f"{列}_課題2"])
                ax.plot([0, 1], v, color=縮色 if v[1] < v[0] else 広色, lw=0.9 if 群 == "M05" else 0.7,
                        zorder=3 if v[1] < v[0] else 2, marker="o", ms=2.2)
            ax.plot([0, 1], [x[f"{列}_課題1"].mean(), x[f"{列}_課題2"].mean()], color="black", lw=2.2,
                    zorder=4)
            二 = "メモリなし" if 群 == "なし" else "M08"
            ax.set_xticks([0, 1], ["課題1\n（メモリなし）", f"課題2\n（{二}）"])
            ax.set_xlim(-0.2, 1.2)
            大, 小 = int((x[差] > 0).sum()), int((x[差] < 0).sum())
            頭 = "実験1のメモリなし（26人）" if 群 == "なし" else "実験2の M08（13人）"
            ax.set_title(f"{頭}\n大きくなった {大}人・小さくなった {小}人", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            枠を消す(ax)
            if 群 == "M05":
                if 差 == "差ア":
                    合う("図34 M08 ターンごとの分散が大きくなった人", 大, 7, 0)
                    合う("図34 M08 ターンごとの分散が小さくなった人", 小, 6, 0)
                else:
                    合う("図34 M08 全曲の分散が小さくなった人", 小, 4, 0)
        axs[i, 0].set_ylabel(名)
    axs[0, 1].plot([], [], color=広色, label="大きくなった被験者")
    axs[0, 1].plot([], [], color=縮色, label="小さくなった被験者")
    axs[0, 1].plot([], [], color="black", lw=2.2, label="群の平均")
    axs[0, 1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    保存(fig, 34, "仮説1の一人ずつ", "全")


def 図35(w: pd.DataFrame) -> None:
    import 実験2_途中の分析 as E
    m = w[w.群 == "M05"].copy()
    予想印 = {"ラップ": "o", "クラシック・ヴァイオリン": "s", "lo-fi": "^"}   # 色はメモリ（M08＝緑）、ジャンルは印の形
    名 = {"ラップ": "ラップ・ヒップホップ", "クラシック・ヴァイオリン": "クラシック・ヴァイオリン", "lo-fi": "lo-fi"}
    fig, ax = plt.subplots(figsize=(幅pt["全"] / 72, 2.9), layout="constrained")
    縮 = m[m.差イ < 0]
    合う("図35 全曲の分散が小さくなった人", len(縮), 4, 0)
    合う("図35 小さくなった4人の予想のジャンルの割合（下）", round(縮.予想3つ_課題2.min(), 2), 0.35, 0.006)
    合う("図35 小さくなった4人の予想のジャンルの割合（上）", round(縮.予想3つ_課題2.max(), 2), 0.97, 0.006)
    ax.axvspan(m.差イ.min() - 0.15, 0, color=縮色, alpha=0.10, lw=0)
    ax.axvline(0, color="black", lw=0.6)
    for _, r in m.iterrows():
        x, 一, 二 = r.差イ, r.予想3つ_課題1, r.予想3つ_課題2
        主 = max(E.TARGETS, key=lambda n: r[n + "_課題2"])
        ax.plot([x, x], [一, 二], color="#bbbbbb", lw=0.8, zorder=1)
        ax.scatter(x, 一, s=14, facecolor="white", edgecolor="#888888", lw=0.7, zorder=2)
        ax.scatter(x, 二, s=30, marker=予想印[主] if 二 > 0 else "o", color=M08色 if 二 > 0 else "#999999", edgecolor="black", lw=0.5, zorder=3)
        if x < 0 or 二 - 一 > 0.3:                # 本文で名前を挙げる被験者だけ番号を添える
            ax.annotate(P番号()[r.participant_id], (x, 二), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=最小pt)
    ax.set_xlim(m.差イ.min() - 0.15, m.差イ.max() + 0.35)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("課題で提示した曲すべての分散の変化\n（課題2 − 課題1。左ほど小さくなった）")
    ax.set_ylabel("予想したジャンルの曲の割合")
    for n in E.TARGETS:
        ax.scatter([], [], s=30, marker=予想印[n], color=M08色, edgecolor="black", lw=0.5, label=f"課題2（いちばん多いのが{名[n]}）")
    ax.scatter([], [], s=34, color="#999999", edgecolor="black", lw=0.5, label="課題2（予想したジャンルなし）")
    ax.scatter([], [], s=14, facecolor="white", edgecolor="#888888", lw=0.7, label="同じ被験者の課題1")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    ax.grid(alpha=0.25)
    枠を消す(ax)
    保存(fig, 35, "分散と予想のジャンル", "全")


def 図36(w: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(幅pt["全"] / 72, 2.75), layout="constrained", sharey=True)
    目当て = {"ラップ": {"なし": (0.026, 3), "M05": (0.107, 6)}, "クラシック・ヴァイオリン": {"なし": (0.125, None), "M05": (0.094, None)}}
    for ax, (n, 名) in zip(axs, [("ラップ", "ラップ・ヒップホップ"), ("クラシック・ヴァイオリン", "クラシック・ヴァイオリン")]):
        for i, 群 in enumerate(["なし", "M05"]):
            v = w.loc[w.群 == 群, f"{n}_課題2"].to_numpy()
            ax.scatter(i + rng.uniform(-0.13, 0.13, len(v)) - 0.08, v, color=群色2[群], alpha=0.75, s=11, lw=0, zorder=3)
            mm, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            ax.errorbar(i + 0.2, mm, yerr=1.96 * se, fmt="D", color="black", ms=3.5, capsize=2.5, lw=0.9, zorder=4)
            多 = int((v > 1e-9).sum())
            ax.text(i, 0.93, f"平均 {mm:.3f}\n0より多い被験者 {多}/{len(v)}人", va="top", ha="center", fontsize=6.3)
            m0, n0 = 目当て[n][群]
            合う(f"図36 {n} {群} の平均", round(mm, 3), m0, 0.0006)
            if n0 is not None:
                合う(f"図36 {n} {群} の0より多い人", 多, n0, 0)
        ax.set_xticks([0, 1], ["メモリなし\n（実験1の26人）", "M08\n（実験2の13人）"])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(-0.03, 0.95)
        ax.set_yticks(np.arange(0, 0.81, 0.2))
        ax.set_title(名, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        枠を消す(ax)
    axs[0].set_ylabel("課題2で提示した曲のうちの割合")
    点 = axs[0].scatter([], [], color=濃灰, s=11, lw=0)
    棒 = axs[0].errorbar([], [], yerr=[], fmt="D", color="black", ms=3.5, capsize=2.5, lw=0.9)
    fig.legend([点, 棒], ["被験者1人", "平均と95%信頼区間"], loc="outside lower center", ncols=2, frameon=False)
    保存(fig, 36, "ラップとヴァイオリン", "全")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    a = argparse.ArgumentParser()
    a.add_argument("--だけ", default="", help="部の名前（もと1,実験2,ジャンル,実験3）をカンマで")
    p = a.parse_args()
    部 = set(p.だけ.split(",")) if p.だけ else {"もと1", "実験2", "ジャンル", "実験3"}
    先.mkdir(parents=True, exist_ok=True)
    if len(部) > 1:
        # もとの道具どうしが体裁などを書き換え合い、続けて動かすと見た目が変わる。部ごとに別々に（同時に）動かす
        動き = [(b, subprocess.Popen([sys.executable, __file__, "--だけ", b])) for b in sorted(部)]
        だめ = [b for b, q in 動き if q.wait() != 0]
        if だめ:
            raise SystemExit(f"描けなかった部：{'、'.join(だめ)}")
        return
    追試の地図に替える()
    if "ジャンル" in 部:
        m = ジャンル名の材料()
        体裁をそろえる()
        図27(m); 図28(m); 図32(m)
        S = 実験2の材料(m)
        体裁をそろえる()
        図37(m, S); 図39(m, S); 図40(m, S)
    if "実験3" in 部:
        実験3()
    if "もと1" in 部:
        図30()
        地図の図()
        もとの道具で描く("1")
    if "実験2" in 部:
        w = 実験2の仮説の材料()
        体裁をそろえる()
        図34(w); 図35(w); 図36(w)
    logger.info("書いた図 %d枚：%s", len(書いた), "、".join(f"図{n}" for n, _ in sorted(書いた)))


if __name__ == "__main__":
    main()
