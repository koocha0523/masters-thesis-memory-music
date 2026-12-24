"""実験3で AI が見せた1曲1曲を、U-Matrix の全体の地図の上に置き、ジャンルの偏りを見る。2026-12-17 作成。

図は頼みごとに1枚（曖昧・はっきり）。1枚に メモリなし＋8つのメモリ の9枠。どの枠も同じ地図。
  地形　　　U-Matrix の壁の高さ。濃い灰＝尾根（ジャンルの境目）、白い＝盆地（似た曲の集まり）
  ヒートマップ　その枠の AI が見せた曲（同じ曲も数える、1,000曲）が落ちたます目を、隣りあうますの中だけでならした濃さ
           （`Uマトリクス_地形.曲をならす`、3回）。上限は1枚の9枠で同じ
  点　　　　AI が見せた1曲1曲。同じ曲は1つの点にし、何度も見せた曲ほど大きい。
           1つのます目に何曲も入るので、ます目の中で少しずらして置く（曲の番号で決まる、毎回同じずらし方）
  ジャンルのラベル　ます目18個以上の区画の名前（対話を見る道具の U-Matrix と同じ決め方、34個まで）。
           下の「多い区画」に出る区画は、小さくても必ず書き、太字の枠つきにする
  地図の下の文　その枠で割合の多い区画5つ（割合と、全109,269曲の中の割合）

区画の所属だけを使い、地図の上の距離は使わない（重心・矢印は描かない）。検定はしていない。
メモリは別々に見る（まとめない）。

使い方（分析の道具のフォルダで）
  uv run python 実験3_UMATに曲を置く.py
読むのは書き出しの数だけの表と `データ/`・`結果/` の地図だけ。生データ・発言・AIの文・メモリの文章は読まない。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import Uマトリクス_下じき as U  # noqa: E402
import Uマトリクス_地形 as T  # noqa: E402
import 実験1_一人ずつPCAに描く as P  # noqa: E402
import 実験3_地図の上の誘導ベクトル as V  # noqa: E402

logger = logging.getLogger(__name__)

出し先の決まり = Path(__file__).resolve().parent.parent / "実験3_本分析_2026-12-17以降/UMATの上の曲"
群の順 = ["メモリなし"] + V.メモリの順
ならす回数 = 3
名前の最小ます = 18          # 対話を見る道具の U-Matrix と同じ
名前の最大数 = 34
表の数 = 5
点の色 = "#0b2a5b"
頼みの説明 = {"曖昧": "曖昧な頼み（カフェの名を言わない）", "はっきり": "はっきりした頼み（カフェA・B を合わせた）"}


def 区画の割合(t: pd.DataFrame, M: dict) -> pd.DataFrame:
    """頼み × 群 ごとに、AI が見せた曲（同じ曲も数える）のうち、その区画に入った曲の割合。"""
    区画 = M["札"][M["割当"]]
    nb = int(M["札"].max()) + 1
    全 = np.bincount(区画, minlength=nb) / len(区画)
    行 = []
    for 頼 in ["曖昧", "はっきり"]:
        for 群 in 群の順:
            j = np.concatenate(t[(t.頼み == 頼) & (t.群 == 群)].曲の番号.to_list()).astype(int)
            n = np.bincount(区画[j], minlength=nb)
            for b in range(nb):
                if n[b] == 0 and 全[b] == 0:
                    continue
                行.append({"頼み": 頼, "群": 群, "区画": b, "区画の名前": M["名前"].get(b, f"区画{b}"),
                          "曲数": int(n[b]), "割合": n[b] / len(j), "全曲の中の割合": 全[b],
                          "何倍": (n[b] / len(j)) / 全[b] if 全[b] > 0 else np.nan})
    return pd.DataFrame(行)


def 名前を置く(ax, M: dict, 太字: set[int]) -> None:
    """ます目18個以上の区画の名前を、区画の真ん中に。白い下じきで地形の上でも読めるように。

    下の「多い区画」に出る区画は、小さくても必ず書き、太字にする（地図の上で探せるように）。
    """
    札 = M["札"]
    数 = pd.Series(札).value_counts()
    書く = list(数[数 >= 名前の最小ます].index[:名前の最大数]) + sorted(太字)
    置いた: list[np.ndarray] = []
    for b in dict.fromkeys(int(x) for x in sorted(太字) + 書く):
        c = M["位置"][札 == b].mean(axis=0)
        x0, x1 = M["位置"][:, 0].min(), M["位置"][:, 0].max()
        c[0] = min(max(c[0], x0 + 6.5), x1 - 6.5)          # 端の区画の名前が隣の枠にはみ出さないよう、内側へ寄せる
        太 = b in 太字
        重なる = lambda: any(abs(c[0] - q[0]) < 9 and abs(c[1] - q[1]) < 2.6 for q in 置いた)  # noqa: E731
        if 太:                                              # 太字は前の太字と重なるなら上下にずらす
            for _ in range(4):
                if not 重なる():
                    break
                c[1] += 2.8 if c[1] < M["位置"][:, 1].mean() else -2.8
        elif 重なる():                                      # ふつうの名前は、重なるなら書かない
            continue
        置いた.append(c.copy())
        ax.text(c[0], c[1], M["名前"].get(b, f"区画{b}").replace("／", "\n"), ha="center", va="center",
                fontsize=7.6 if 太 else 6.8, color="#000" if 太 else "#222", linespacing=0.92,
                fontweight="bold" if 太 else "normal", zorder=10 if 太 else 9,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#333" if 太 else "none",
                          lw=0.6, alpha=0.80 if 太 else 0.72))


def 曲の点(ax, M: dict, 番号: np.ndarray, 度: np.ndarray) -> None:
    """1曲1曲を、その曲のます目の中で少しずらして置く。ずらし方は曲の番号で決まる。"""
    ま = M["割当"][番号]
    角 = np.array([np.random.default_rng(int(i)).uniform(0, 2 * np.pi) for i in 番号])
    半 = np.array([np.random.default_rng(int(i) + 7).uniform(0, 0.38) for i in 番号])
    x = M["位置"][ま, 0] + 半 * np.cos(角)
    y = M["位置"][ま, 1] + 半 * np.sin(角)
    ax.scatter(x, y, s=4 + 7 * np.sqrt(度), color=点の色, alpha=0.78, edgecolor="white",
               linewidths=0.25, zorder=6)


def 図(t: pd.DataFrame, 割: pd.DataFrame, M: dict, 隣: list[np.ndarray], 頼: str, 先: Path) -> None:
    幅 = 10.0
    fig, 軸 = plt.subplots(3, 3, figsize=(3 * 幅, 3 * 6.4 + 2.6))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.875, bottom=0.045, wspace=0.02, hspace=0.24)
    大 = T.ますの大きさ(幅)
    熱たち = {}
    for 群 in 群の順:
        j = np.concatenate(t[(t.頼み == 頼) & (t.群 == 群)].曲の番号.to_list()).astype(int)
        熱たち[群] = (j, T.曲をならす(M["割当"][j], M, 隣, 回=ならす回数) / len(j))
    上限 = max(v.max() for _, v in 熱たち.values()) * 0.4   # 山の頂だけが濃くならないよう、頭打ちにする
    太字 = set(int(b) for b in 割[割.頼み == 頼].groupby("群", group_keys=False)
               .apply(lambda g: g.nlargest(表の数, "割合")).区画)
    for ax, 群 in zip(軸.ravel(), 群の順):
        j, v = 熱たち[群]
        T.地形(ax, M, 大, 濃さ=0.5)
        T.熱(ax, M, v, 上限, 大)
        T.区画の境(ax, M, 太さ=0.35, 濃さ=0.45)
        番号, 度 = np.unique(j, return_counts=True)
        曲の点(ax, M, 番号, 度)
        名前を置く(ax, M, 太字)
        q = 割[(割.頼み == 頼) & (割.群 == 群)].nlargest(表の数, "割合")
        項 = [f"{r.区画の名前} {r.割合 * 100:.0f}%（全曲 {r.全曲の中の割合 * 100:.1f}%）" for r in q.itertuples()]
        ax.text(0.0, -0.01, "多い区画：" + "、".join(項[:3]) + "\n　　　　　" + "、".join(項[3:]),
                transform=ax.transAxes, fontsize=10, va="top", ha="left", linespacing=1.4)
        ax.set_title(f"{群}　見せた曲 {len(j):,}曲（違う曲 {len(番号)}曲）", fontsize=14,
                     fontweight="bold" if 群 in ("M08", "メモリなし") else "normal")
    for d, 字 in [(1, "1回"), (5, "5回"), (20, "20回")]:
        軸[0, 0].scatter([], [], s=4 + 7 * np.sqrt(d), color=点の色, alpha=0.78, edgecolor="white", label=字)
    fig.legend(*軸[0, 0].get_legend_handles_labels(), loc="upper right", ncol=3, fontsize=11, frameon=False,
               title="点の大きさ＝その曲を見せた回数", title_fontsize=11, bbox_to_anchor=(0.995, 0.948))
    sm = plt.cm.ScalarMappable(cmap=T.熱の色, norm=plt.Normalize(0, 上限 * 100))
    cax = fig.add_axes([0.01, 0.928, 0.25, 0.010])
    fig.colorbar(sm, cax=cax, orientation="horizontal").set_label(
        "ヒートマップ＝そのあたりに落ちた曲の割合（%、隣りあうますでならした。9枠で同じ目盛り。右端で頭打ち）", fontsize=10)
    fig.suptitle(f"実験3・{頼みの説明[頼]}：AI が見せた1曲1曲を U-Matrix の全体の地図に置いた図（どの枠も同じ地図）\n"
                 "灰色の網＝尾根（ジャンルの境目）、細い線＝区画の境、暖色＝曲が落ちたところ（ヒートマップ）、"
                 "紺の点＝1曲1曲（同じ曲は1つの点、ます目の中で少しずらした）、ラベル＝区画のジャンル名",
                 fontsize=15, y=0.995)
    fig.text(0.5, 0.004, "【実験3】AI だけで流した回（各枠 200回 × 5曲）。区画の所属だけを使い、地図の上の距離は使わない。"
             "検定はしていない。メモリは実際の番号", ha="center", va="bottom", fontsize=11, color="#b00020",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#e0a0a0"))
    fig.savefig(先 / f"図_UMATの上の曲_{頼}.png", dpi=100)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--出力", type=Path, default=出し先の決まり)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    先 = a.出力.resolve()
    先.mkdir(parents=True, exist_ok=True)
    t = V.回ごとの着地点(P.下じきを作る())
    M = U.地図を読む()
    隣 = U.隣の表(M)
    割 = 区画の割合(t, M)
    割.round(5).to_csv(先 / "区画ごとの割合.csv", index=False, encoding="utf-8-sig")
    for 頼 in ["曖昧", "はっきり"]:
        図(t, 割, M, 隣, 頼, 先)
        logger.info("== %s", 頼)
        for 群 in 群の順:
            q = 割[(割.頼み == 頼) & (割.群 == 群)].nlargest(3, "割合")
            logger.info("%s: %s", 群, "、".join(f"{r.区画の名前} {r.割合 * 100:.0f}%" for r in q.itertuples()))
    logger.info("書き出した: %s", 先)


if __name__ == "__main__":
    main()
