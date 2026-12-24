"""第6章（実験1・2）の論文の図を、既存の図の道具をそのまま動かして書き出す。2026-12-17 作成。

  - 結果のグラフ・地図は、実験1の図の道具の形のまま（実験1と比べられるように。図の基準.md「当てはめないもの」）。
  - 書体だけ図の基準と同じ Noto Sans JP にそろえる。
  - PCA と U-Matrix の地図は、必ず全体の地図を描く（拡大した図には、全体の地図の小窓を添える）。
  - メモリの番号は実際の番号。実験2の道具の「M05」は、実際には M08（伏せた番号 M5）。

**既存の道具は1行も変えない。** この道具は、既存の道具を読み込んで動かし、図を保存する直前だけ次を行う。
  1. 図の中の長い題（「結論1　…」などの分析のときの見出し）を外す。論文では題を図の外の下に付けるため。
     いくつかの面を並べた図では、面ごとの題の1行目だけを残す。
  2. 実験2の図では、文字の「M05」を「M08」に直す（実験2の道具が群の名に使った伏せた番号）。
  3. 拡大した PCA の地図には、全曲の地図の小窓と、拡大した範囲の枠を足す。
  4. 300 dpi で `06_原稿/図表/第5章/作り方/<キー>_元.png` に書き出す（Figma の図の枠に置く元の画像）。
  論文に使わない図と表は、どこにも書き出さない（既存のフォルダの図と表は上書きしない）。

使い方（分析の道具のフォルダで。実験1と実験2は表の場所が違うので、別々に動かす）
  uv run python 論文の図_第6章.py --実験 1
  uv run python 論文の図_第6章.py --実験 2 --結合 ../書き出し/実験2_図用_実験1メモリなしと結合_20261213_1907
読むのは `データ/` と書き出しの表だけ。生データ・発言・AIの文・メモリの文章は読まない。
"""

from __future__ import annotations

import argparse
import logging
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedFormatter  # noqa: E402

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
出し先 = (HERE / "../../../06_原稿/図表/第5章/作り方").resolve()
書体 = ["Noto Sans JP", "Hiragino Sans", "sans-serif"]

# 道具の図の名前 → 論文の図のキー（06_原稿/06_結果と考察.md の図の行）。拡大＝全体の地図の小窓を足すか
実験1の図 = {
    "結論1_4つとも同じ側へ偏る_PCA.png": ("メモリなしの偏り", False),
    "結論2_分散は回を追って強まらない_PCA.png": ("メモリなしの5曲の分散", True),
    "結論5_3つの区画に集中_Uマトリクス.png": ("メモリなしの区画", False),
    "図3_メモリなしのAIのジャンル_カフェ別.png": ("カフェ別の区画", False),
    "図10_メモリなし80組_回ごとの変化のまとめ.png": ("回ごとの変化", False),
    "結論4_はじめから選んだ8曲へ遅い側_PCA.png": ("最後の8曲へ", True),
    "結論6_6つのメモリは反対の向き_PCA.png": ("メモリごとの向き", True),
    "図6_メモリごとの分散.png": ("メモリごとの分散", False),
    "図7_メモリごとの出しがちなジャンル.png": ("メモリごとの区画", False),
    "原因1_課題が求める音楽はどこにあるか_PCAとUマトリクス.png": ("落ち着いた曲との比べ", True),
}
実験1の道具 = ["実験1_仮説_結論の図.py", "実験1_仮説_メモリなしの偏り.py",
           "実験1_仮説_メモリごと.py", "実験1_仮説_メモリなしのターンごと.py"]

実験2の図 = {
    "図1_グラフ_課題1から課題2_一人ずつ.png": ("仮説1の一人ずつ", False),
    "図6_グラフ_分散の変化と予想のジャンルの割合.png": ("分散と予想のジャンル", False),
    "図1_グラフ_ラップとヴァイオリンの割合_課題2.png": ("ラップとヴァイオリン", False),
    "図4_グラフ_folkの割合と1位の区画_課題2.png": ("folkの割合", False),
    "図6_Uマトリクス_folkと寄った先_課題2.png": ("folkと寄った先", False),
    "図8_グラフ_M05の13人_課題2の区画ごとの割合.png": ("13人の区画", False),
}
実験2の道具 = ["実験2_仮説1の図.py", "実験2_仮説2の図_課題2だけ.py"]


# 図の中の言葉の置きかえ（メモリなしからの動きは「移動」。S3 で「ずれ」は全曲の重心からのずれだけに使う）
# 実験に参加した人は「被験者」（序論の会話。もとの道具の文字は変えず、論文の図でだけ置きかえる）
# 初めて読む人への言い換え（章をまたぐ言葉.md 6節）：回→往復、区画→クラスタ、ます目→ユニット
言葉の置きかえ = ((" ←ずれ小", " ←移動小"), ("参加者", "被験者"),
             ("前の回と同じ区画に戻った度合い", "前の往復とのクラスタの重なり"),
             ("1回進むごと", "1往復進むごと"), ("回を追う傾き（3回以上", "往復を追う傾き（3往復以上"),
             ("何回目か", "何往復目か"), ("最後の回", "最後の往復"), ("回ごと", "往復ごと"), ("その回の", "その往復の"),
             ("1回目", "1往復目"), ("2回目", "2往復目"), ("3回目", "3往復目"), ("4回目", "4往復目"),
             ("区画", "クラスタ"), ("ます目", "ユニット"),
             ("全曲の中心", "全曲の重心"))   # 2-2：本文の言い方にそろえる（第5章の会話、2026-12-20）


class 整える:
    """Figure.savefig を差し替え、論文の図だけを整えて書き出す。"""

    def __init__(self, 対応: dict, 実験2: bool, 全曲: np.ndarray | None) -> None:
        self.対応, self.実験2, self.全曲 = 対応, 実験2, 全曲
        self.もとの保存 = Figure.savefig
        self.書いた: list[str] = []

    def __call__(self, fig: Figure, fname, *a, **kw) -> None:
        名 = Path(str(fname)).name
        if 名 not in self.対応:
            return                                   # 論文に使わない図は書き出さない
        キー, 拡大 = self.対応[名]
        self.題を外す(fig)
        if self.実験2:
            self.番号を直す(fig)
        self.言葉をそろえる(fig)
        if 拡大 and self.全曲 is not None:
            self.小窓を足す(fig)
        for t in fig.findobj(Text):
            t.set_fontfamily(書体)
        出し先.mkdir(parents=True, exist_ok=True)
        先 = 出し先 / f"{キー}_元.png"
        self.もとの保存(fig, 先, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        self.書いた.append(先.name)
        logger.info("図 → %s（もと：%s）", 先.name, 名)

    @staticmethod
    def 題を外す(fig: Figure) -> None:
        if fig._suptitle is not None:
            fig._suptitle.set_text("")
        面 = [ax for ax in fig.axes if ax.get_label() != "<colorbar>" and ax.get_visible()]
        題のある面 = [ax for ax in 面 if ax.get_title()]
        for ax in 面:
            for 位置 in ("center", "left", "right"):
                題 = ax.get_title(loc=位置)
                if not 題:
                    continue
                if len(題のある面) <= 1:
                    ax.set_title("", loc=位置)          # 1面の図：題は図の外に付ける
                else:
                    ax.set_title(題.split("\n")[0], loc=位置)   # 面の見分けに要る1行目だけ
        for t in list(fig.texts):                       # 図の下の注など
            if "確認待ち" in t.get_text() or "※" in t.get_text():
                t.set_text("")

    @staticmethod
    def 言葉をそろえる(fig: Figure) -> None:
        """図の中の言葉を、本文の結果の言葉にそろえる。"""
        for t in fig.findobj(Text):
            s = t.get_text()
            for 前, 後 in 言葉の置きかえ:
                s = s.replace(前, 後)
            if s != t.get_text():
                t.set_text(s)

    @staticmethod
    def 番号を直す(fig: Figure) -> None:
        for t in fig.findobj(Text):
            s = t.get_text()
            if "M05" in s:
                t.set_text(s.replace("M05", "M08"))
        for ax in fig.axes:
            for 軸 in (ax.xaxis, ax.yaxis):
                f = 軸.get_major_formatter()
                if isinstance(f, FixedFormatter):
                    f.seq = [s.replace("M05", "M08") for s in f.seq]
        fig.canvas.draw()                               # 目盛りの文字を確定させてから直す
        for ax in fig.axes:
            for 取る, 置く, 位置 in ((ax.get_xticklabels, ax.set_xticklabels, ax.get_xticks),
                               (ax.get_yticklabels, ax.set_yticklabels, ax.get_yticks)):
                文字 = [t.get_text() for t in 取る()]
                if any("M05" in s for s in 文字):
                    ax.set_xticks(位置()) if 置く == ax.set_xticklabels else ax.set_yticks(位置())
                    置く([s.replace("M05", "M08") for s in 文字])

    def 小窓を足す(self, fig: Figure) -> None:
        """拡大した PCA の面に、全曲の地図の小窓と、拡大した範囲の枠を足す。"""
        Y = self.全曲
        for ax in list(fig.axes):
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            if not ("第1軸" in ax.get_xlabel() or "第2軸" in ax.get_ylabel()):
                continue
            全x = (np.percentile(Y[:, 0], 0.05), np.percentile(Y[:, 0], 99.95))
            全y = (np.percentile(Y[:, 1], 0.05), np.percentile(Y[:, 1], 99.95))
            if x0 <= 全x[0] and x1 >= 全x[1] and y0 <= 全y[0] and y1 >= 全y[1]:
                continue                                # すでに全体が入っている
            小 = ax.inset_axes([0.015, 0.015, 0.24, 0.24])
            小.hist2d(Y[:, 0], Y[:, 1], bins=70, cmap="Greys", cmin=1)
            小.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#3A7D8C", lw=1.2))
            小.scatter([0], [0], marker="x", s=12, c="black", lw=0.8)
            小.set_xticks([])
            小.set_yticks([])
            小.set_facecolor("white")
            小.set_title("全曲の地図（枠＝拡大した範囲）", fontsize=6.5, pad=2)


def 全曲の位置() -> np.ndarray:
    import 実験1_一人ずつPCAに描く as P
    return P.下じきを作る()["Y"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = argparse.ArgumentParser()
    a.add_argument("--実験", choices=["1", "2"], required=True)
    a.add_argument("--結合", type=Path, default=None)
    p = a.parse_args()
    sys.path.insert(0, str(HERE))
    if p.実験 == "1":
        import 実験1_仮説_共通 as C
        作業 = Path(tempfile.mkdtemp(prefix="論文の図_"))
        shutil.copytree(C.表の場所, 作業 / "表")       # 既存の表は読むだけ。書き込みは作業の場所へ
        C.表の場所 = 作業 / "表"
        C.表を書く = lambda df, 名: None
        対応, 道具, 引数 = 実験1の図, 実験1の道具, []
    else:
        if p.結合 is None:
            a.error("--実験 2 には --結合 が要る")
        作業 = Path(tempfile.mkdtemp(prefix="論文の図_"))
        対応, 道具 = 実験2の図, 実験2の道具
        引数 = ["--結合", str(p.結合), "--出力", str(作業)]
    plt.rcParams["font.family"] = 書体
    係 = 整える(対応, p.実験 == "2", 全曲の位置())
    Figure.savefig = lambda fig, fname, *x, **kw: 係(fig, fname, *x, **kw)
    for d in 道具:
        logger.info("— %s", d)
        sys.argv = [d, *引数]
        runpy.run_path(str(HERE / d), run_name="__main__")
        plt.rcParams["font.family"] = 書体          # 道具が読み込みのときに書体を戻すため
    足りない = sorted({v[0] for v in 対応.values()} - {n.removesuffix("_元.png") for n in 係.書いた})
    logger.info("書いた図 %d枚。足りない図：%s", len(係.書いた), 足りない or "なし")


if __name__ == "__main__":
    main()
