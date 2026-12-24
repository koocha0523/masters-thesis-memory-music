"""第4章 図18「課題の画面」を組む。2026-12-22 作成。

前の図は、同じ番号の丸を2枚の画面と凡例に18個置き、丸が画面の文字に重なっていた。
番号をやめ、部分の名前を画面の外に1回だけ書き、細い線で場所を指す。画面には手を加えない（切り抜かない）。

使い方（研究フォルダの一番上で）:
    uv run --project 05_分析と結果/検討中/分析の道具 python tools/図_第4章_課題の画面.py
もとの画面: 06_原稿/図表/第4章/作り方/課題の画面_デモ版の録画から/（デモ版の録画。被験者の記録ではない）
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

根 = Path(__file__).resolve().parents[1]
元 = 根 / "06_原稿/図表/第4章/作り方/課題の画面_デモ版の録画から"
先 = 根 / "06_原稿/図表/流し込み用"
幅, 濃, 線 = 425, "#333333", "#888888"
縦横 = 900 / 1440


def 台紙(高: float):
    plt.rcParams.update({"font.family": ["Noto Sans JP"], "pdf.fonttype": 42})
    fig = plt.figure(figsize=(幅 / 72, 高 / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 幅); ax.set_ylim(高, 0); ax.axis("off")      # 左上から数えた pt
    return fig, ax


def 画面(ax, 名: str, x: float, y: float, w: float) -> None:
    ax.imshow(plt.imread(元 / 名), extent=(x, x + w, y + w * 縦横, y), interpolation="lanczos", zorder=2)
    ax.add_patch(Rectangle((x, y), w, w * 縦横, fill=False, ec=線, lw=0.5, zorder=3))


def 指す(ax, 点: list, 言葉: str, 字: tuple, ha: str = "center", va: str = "center") -> None:
    """点＝線の通る所（最後が画面の中）。先に小さい丸を打つ。"""
    ax.plot(*zip(*点), color=濃, lw=0.6, zorder=5, solid_capstyle="butt")
    ax.plot(*点[-1], "o", ms=2.4, color=濃, zorder=6)
    ax.text(*字, 言葉, fontsize=7, color=濃, ha=ha, va=va, linespacing=1.35, zorder=6)


def 図18() -> plt.Figure:
    w, y = 208, 37
    h = w * 縦横
    fig, ax = 台紙(y + h + 18)
    画面(ax, "課題2_始め_図21用.png", 0.5, y, w)
    画面(ax, "課題2_終わり.png", 幅 - w - 0.5, y, w)
    for x, s in [(w / 2, "課題を始めたとき"), (幅 - w / 2, "8曲を選び終え、終了のボタンを押せるとき")]:
        ax.text(x, 8, s, fontsize=7.5, fontweight="bold", ha="center", va="center", color=濃)
    # もとの画面（1440×900）の中の位置、名前、画面の上に書くか
    for px, py, 言葉, 上 in [(300, 54, "課題の指示", True), (800, 120, "会話の欄", True), (1290, 470, "5曲のカード", True),
                          (222, 715, "カフェの画像", False), (744, 848, "8つの枠", False), (1354, 860, "終了のボタン", False)]:
        x, yy = 0.5 + w * px / 1440, y + h * py / 900
        指す(ax, [(x, y - 4 if 上 else y + h + 4), (x, yy)], 言葉, (min(x, w - 20), y - 9.5 if 上 else y + h + 10))
    return fig


if __name__ == "__main__":
    fig = 図18()
    for 拡 in ("png", "pdf"):
        fig.savefig(先 / f"図18_課題の画面.{拡}", dpi=432, facecolor="white")
