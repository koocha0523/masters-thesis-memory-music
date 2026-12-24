"""過程を主にした構成の、第5・6章の図を書き出す。図は1枚ごとに主張を決めて描く。

案：`06_原稿/構成の見直し_案_2026-12-22.md`。番号は新しい構成（図39枚）の番号（2026-12-22 に第4章の図21〜24が入って3つずつ後ろへ送った。2026-12-23 に、前の図33をなくし、選ばれた8曲の図を新しい図33にした）。
  図26 メモリごとの重心の移動（左：地図の上の向き、右：大きさ）
  図27・28 初めの2ターンから終わりの2ターンへ、全曲の地図の上の矢印（27：実験1の8件、28：実験2の M08 とメモリなし）
  図29・30 5曲の分散（29：実験1の8件、30：実験2の M08 とメモリなし）
  図31 特定のジャンルの曲が急に提示された場面（P1・P6・P7・P13）
  図32 ジャンル名の割合（実験1の8件と、いちばん下に実験2の M08。色はメモリなしとの差）
  図33 AIが提示した曲と、被験者が最後に選んだ8曲の、メモリなしからの重心の移動（実験1の8件）
  図34 検索クエリの語の出どころ（説明図。はっきりしたプロンプト P7 と、曖昧なプロンプト P13）
  図36 曖昧なプロンプトとはっきりしたプロンプトでの変位ベクトル（左：長さ、右：地図の上の向き）
  図37 メモリごとの、提示した曲のジャンル名の割合（実験3。色はメモリなしとの差）
  図38 検索クエリに語が入った回の割合（左：M13 の好みの語、右：rap／hip hop）
図26・36・38 は、前は `図_第5〜7章_流し込み用.py` で描いていた。論文に使うのはこの道具の図（2026-12-22）。
図の番号は、2026-12-22 に（a）（b）の枝番をやめて、1枚ずつの番号に替えた。

決まり
  - 地図・分散・色・文字の大きさは、前の図の道具（`図_第5〜7章_流し込み用.py`）の部品をそのまま使う。
  - 矢印は4ターン以上の課題だけ（3ターン以下では、初めと終わりの2ターンが重なる）。
  - 割合は、実験1・2では被験者ごとに求めた割合の平均。実験3では1条件1,000曲の中の割合。
  - 読むのは曲の一覧と書き出しの表だけ。プロンプトの文・AIの文・メモリの文は読まない。
  - 本文で使う数は `数/` に書き出す（被験者は P1〜P13 と、メモリごとの通し番号だけ）。

注意（2026-12-23）：図25〜35・37〜39は、`図_見直し_第5〜7章.py` で描いた新しい版に差し替えてある。この道具を動かすと、流し込み用のファイルが前の版に戻る。

使い方（研究フォルダの一番上で）:
    uv run --project 05_分析と結果/検討中/分析の道具 python tools/図_過程_流し込み用.py
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    Polygon,
    Rectangle,
)

根 = Path(__file__).resolve().parents[1]
_仕様 = importlib.util.spec_from_file_location("前の道具", 根 / "tools/図_第5〜7章_流し込み用.py")
前 = importlib.util.module_from_spec(_仕様)
_仕様.loader.exec_module(前)

先 = 根 / "06_原稿/図表/流し込み用_36枚"
数の先 = 根 / "05_分析と結果/検討中/過程を見る_確かめ_2026-12-22/数"
logger = logging.getLogger(__name__)

メモリたち = ["M01", "M03", "M05", "M08", "M11", "M12", "M13", "M14"]
見る名 = ["jazz", "folk", "bossa nova", "classical", "ambient", "soul", "pop", "singer-songwriter", "rap／hip hop", "lo-fi"]
場面の人 = {"P1": [5], "P6": [2], "P7": [4], "P13": [1, 3]}     # 論文の番号 → 印をつけるターン
横の名, 縦の名 = "第1軸　暗い・落ち着く ←→ 明るい・踊れる", "第2軸　遅い・穏やか ←→ 速い・激しい"


def 保存(fig: plt.Figure, 番号: int, キー: str) -> None:
    色たち = [(t, t.get_color()) for ax in fig.axes for t in [*ax.get_xticklabels(), *ax.get_yticklabels()]]
    前.軸の字をそろえる(fig)
    for t, c in 色たち:                                # 目盛りの名前につけた色（メモリの色）は残す
        t.set_color(c)
    先.mkdir(parents=True, exist_ok=True)
    p = 先 / f"図{番号:02d}_{キー}"
    fig.savefig(p.with_suffix(".png"), dpi=前.幅pt["全"] * 3 / fig.get_size_inches()[0], facecolor="white")
    fig.savefig(p.with_suffix(".pdf"), facecolor="white")
    logger.info("図%d → %s（いちばん小さい文字 %.1f pt）", 番号, p.name, 前.小さい文字の点検(fig, 1))
    plt.close(fig)


def 材料() -> tuple[dict, pd.DataFrame]:
    """一人の1つの課題を1行に。q＝ターンごとの曲の番号、群＝実験とメモリ。"""
    import 手法_共通 as k
    for 名 in ("実験3_論文の図", "実験2_途中の分析"):       # 図の途中で読み込むと体裁が変わり、描く順で文字の太さと「−」の形が変わるので、先に読み込む
        importlib.import_module(名)
    前.体裁をそろえる()
    前.追試の地図に替える()
    m = 前.ジャンル名の材料()
    番 = m["B"]["番号"]
    行 = []
    for (人, 課題), t in k.参加者の記録().ターン().groupby(["participant_id", "task"], sort=False):
        t = t.sort_values("turn")
        r = t.iloc[0]
        メモリ = "なし" if 課題 == "task1" or r.condition == "none" else r.memory_id
        行.append({"実験": 1, "人": 人, "課題": 課題, "メモリ": メモリ, "q": [[番[s] for s in x if s in 番] for x in t.songs]})
    表 = pd.read_csv(前.道具 / "../書き出し/実験2_途中_20261213_1907/見せた曲.csv", encoding="utf-8-sig",
                    usecols=["participant_id", "task", "turn", "position", "song_id"])
    名 = 前.P番号()
    表 = 表[表.participant_id.isin(名) & (表.task != "practice")].sort_values(["turn", "position"])
    for (人, 課題), t in 表.groupby(["participant_id", "task"], sort=False):
        行.append({"実験": 2, "人": 名[人], "課題": 課題, "メモリ": "なし" if 課題 == "task1" else "M08",
                  "q": [[番[s] for s in g.song_id if s in 番] for _, g in t.groupby("turn")]})
    R = pd.DataFrame(行)
    R["q"] = R.q.map(lambda q: [x for x in q if x])
    Y = m["B"]["Y"]
    R["分散"] = R.q.map(lambda q: [float(((Y[x] - Y[x].mean(0)) ** 2).sum(1).mean()) for x in q])
    長 = R.q.map(len) >= 4
    R["始"] = [Y[q[0] + q[1]].mean(0) if ok else None for q, ok in zip(R.q, 長)]
    R["終"] = [Y[q[-2] + q[-1]].mean(0) if ok else None for q, ok in zip(R.q, 長)]
    R["長さ"] = [float(np.hypot(*(b - a))) if ok else np.nan for a, b, ok in zip(R.始, R.終, 長)]
    R["分散_始"] = [np.mean(v[:2]) if ok else np.nan for v, ok in zip(R.分散, 長)]
    R["分散_終"] = [np.mean(v[-2:]) if ok else np.nan for v, ok in zip(R.分散, 長)]
    二 = R.課題 == "task2"
    assert len(R[(R.実験 == 2) & 二]) == 13 and len(R[(R.実験 == 1) & 二 & (R.メモリ == "なし")]) == 26
    return m, R


def 実験3の材料() -> dict:
    import 実験1_仮説_共通 as C
    import 実験3_結論の図 as K
    import 実験3_論文の図 as Z
    Z.いろ.update({x: C.メモリ色[x] for x in メモリたち})    # メモリの色を実験1の図にそろえる
    d = K.用意()
    前.体裁をそろえる()                                 # 読み込むと体裁が変わるので戻す
    return d


def 面たち(R: pd.DataFrame) -> tuple[list, list]:
    """上の段（大きい3面）と、下の段（実験1の8件）。"""
    import 実験1_仮説_共通 as C
    二 = R.課題 == "task2"
    上 = [("メモリなし（実験1の課題2）", 前.濃灰, R[(R.実験 == 1) & 二 & (R.メモリ == "なし")]),
         ("メモリなし（実験2の課題1）", 前.濃灰, R[(R.実験 == 2) & ~二]),
         ("M08（実験2の課題2）", C.メモリ色["M08"], R[(R.実験 == 2) & 二])]
    下 = [(f"{x}（実験1）", C.メモリ色[x], R[(R.実験 == 1) & 二 & (R.メモリ == x)]) for x in メモリたち]
    return 上, 下


def 移動の面(ax, B: dict, x: pd.DataFrame, 色: str, 範囲: tuple, 小窓: bool) -> np.ndarray:
    """全曲の地図の上に、初めの2ターンの重心（白い丸）から終わりの2ターンの重心への矢印を描く。"""
    前.拡大の地図(ax, B, 範囲, 小窓=(0.0, 0.70, 0.36, 0.30) if 小窓 else None)
    for t in ax.texts:
        if t.get_text() == "全曲の重心":
            t.set_visible(小窓)
            t.set_position((0.16, 0.13))
    y = x[x.長さ.notna()]
    for r in y.itertuples():
        ax.plot(*r.始, "o", ms=2.6, mfc="white", mec=色, mew=0.8, zorder=8)
        ax.annotate("", xy=r.終, xytext=r.始, zorder=7,
                    arrowprops={"arrowstyle": "-|>,head_length=0.3,head_width=0.15", "color": 色, "lw": 1.0, "shrinkA": 1, "shrinkB": 0})
    ax.set(xlabel="", ylabel="")
    return np.stack([b - a for a, b in zip(y.始, y.終)])


def 図27と28(m: dict, R: pd.DataFrame) -> None:
    """主張ごとに2枚に分ける。矢印は全曲の地図の上に描く。
    図28：M08 でも、メモリなしでも、移動の向きは人によって分かれた。比べる相手は、メモリなしの課題2だけ（同じ13人の課題1の面は、
    2026-12-22）。
    図27：実験1の8件のうち、全員が同じ側へ移動したメモリと、人によって分かれたメモリ。
    矢印の長さの平均も図に書かない（本文で長さを主張しないため）。
    左右へ移動した人数は図に書かない（見れば分かるため）。人数は記録に出す。"""
    B = m["B"]
    上, 下 = 面たち(R)
    範囲 = (-2.75, 2.15, -2.3, 1.35)
    幅 = 前.幅pt["全"] / 72
    fig, 軸 = plt.subplots(1, 2, figsize=(幅, 2.9), layout="constrained", sharex=True, sharey=True)
    for ax, 番, 題 in zip(軸, (2, 0), ("M08\n実験2の課題2（13人）", "メモリなし\n実験1の課題2（22人）")):
        _, 色, x = 上[番]
        D = 移動の面(ax, B, x, 色, 範囲, 番 == 2)
        ax.set_title(題, fontsize=6.8, fontweight="bold", color="black" if 色 == 前.濃灰 else 色)
        logger.info("  図28 %s：左へ %d人、右へ %d人", 題.replace("\n", " "), (D[:, 0] < 0).sum(), (D[:, 0] > 0).sum())
    fig.supxlabel(横の名, fontsize=6.8)
    fig.supylabel(縦の名, fontsize=6.8)
    保存(fig, 28, "重心の移動_M08とメモリなし")

    面 = dict(zip(メモリたち, 下))
    fig = plt.figure(figsize=(幅, 3.7), layout="constrained")
    for 段, 題, 並び in zip(fig.subfigures(2, 1), ("全員が、第1軸の同じ側へ移動", "第1軸の向きが、人によって分かれた"),
                        (("M03", "M08", "M12", "M11"), ("M01", "M05", "M13", "M14"))):
        段.suptitle(題, fontsize=7.2, fontweight="bold")
        for ax, k in zip(段.subplots(1, 4, sharex=True, sharey=True), 並び):
            _, 色, x = 面[k]
            D = 移動の面(ax, B, x, 色, 範囲, k == "M03")
            ax.set_title(f"{k}（{len(D)}人{'だけ' if len(D) == 1 else ''}）", fontsize=6.8, fontweight="bold", color=色)
            logger.info("  図27 %s：左へ %d人、右へ %d人", k, (D[:, 0] < 0).sum(), (D[:, 0] > 0).sum())
    fig.supxlabel(横の名, fontsize=6.8)
    fig.supylabel(縦の名, fontsize=6.8)
    保存(fig, 27, "重心の移動_メモリごと")


def 縮小の線(ax, y: pd.DataFrame, 色: str) -> int:
    """一人ずつ、初めの2ターンと終わりの2ターンの分散の平均を結ぶ。縮小した人は色つき、拡大した人は灰色。縮小した人数を返す。"""
    for r in y.itertuples():
        縮 = r.分散_終 < r.分散_始
        ax.plot([0, 1], [r.分散_始, r.分散_終], color=色 if 縮 else "#BDBDBD", lw=1.2 if 縮 else 0.8, marker="o", ms=2.4, zorder=4 if 縮 else 3)
    ax.set_xlim(-0.25, 1.25)
    前.枠を消す(ax)
    ax.grid(axis="y", alpha=0.25)
    return int((y.分散_終 < y.分散_始).sum())


def 図29と30(m: dict, R: pd.DataFrame) -> None:
    """主張ごとに2枚に分ける。
    図30：M08 で、分散がターンを追って下がり続けることも、縮小した人がメモリなしより多いこともなかった。
    図29：実験1の8件のどのメモリでも、分散はターンごとに上下し、下がり続けなかった。初めと終わりの2ターンだけを結ぶ図は、
    途中の上下が見えないので使わない。"""
    上, 下 = 面たち(R)
    幅 = 前.幅pt["全"] / 72
    fig, 軸 = plt.subplots(2, 2, figsize=(幅, 3.8), layout="constrained", sharey=True)   # 上下の縦軸をそろえる
    for j, (番, 題) in enumerate(((2, "M08\n実験2の課題2（13人）"), (0, "メモリなし\n実験1の課題2（22人）"))):
        _, 色, x = 上[番]
        y = x[x.長さ.notna()]
        線色 = "#444444" if 色 == 前.濃灰 else 色
        ax, bx = 軸[0, j], 軸[1, j]
        for v in y.分散:
            ax.plot(range(1, len(v) + 1), v, color=線色, lw=0.7, marker="o", ms=1.6, alpha=0.6)
        ax.axhline(前_目安(m), color="black", ls="--", lw=0.7, zorder=1)
        全 = np.concatenate([np.array(v) for v in y.分散])
        続 = sum(bool((np.diff(v) < 0).all()) for v in y.分散)
        logger.info("  図30 %s：目安より小さいターン %d/%d（%.1f%%）、下がり続けた人 %d", 題.replace("\n", " "), (全 < 前_目安(m)).sum(), len(全),
                    100 * (全 < 前_目安(m)).mean(), 続)
        ax.set(xlim=(0.6, 11.4), xticks=range(1, 12, 2), ylim=(0, 5))
        ax.set_title(題, fontsize=6.8, fontweight="bold", color="black" if 色 == 前.濃灰 else 色)
        ax.set_xlabel("ターン", fontsize=6.8)
        前.枠を消す(ax)
        ax.grid(axis="y", alpha=0.25)
        縮 = 縮小の線(bx, y, 線色)
        bx.set_xticks([0, 1], ["初めの\n2ターン", "終わりの\n2ターン"], fontsize=6.5)
        bx.set_title(f"縮小 {縮}人・拡大 {len(y) - 縮}人", fontsize=6.8)
    軸[0, 0].set_ylabel("5曲の分散\n（ターンごと）", fontsize=6.8)
    軸[1, 0].set_ylabel("5曲の分散\n（2ターンの平均）", fontsize=6.8)
    軸[1, 0].set(ylim=(0, 5), yticks=range(6))
    fig.canvas.draw()
    assert abs(軸[0, 0].get_position().height - 軸[1, 0].get_position().height) < 1e-3    # 面の高さも同じ
    保存(fig, 30, "5曲の分散_M08とメモリなし")

    面 = dict(zip(メモリたち, 下))
    無 = 上[0][2]
    無 = 無[無.長さ.notna()]
    基 = [無.分散_始.mean(), 無.分散_終.mean()]
    前.合う("図29 メモリなしの初め", 基[0], 1.49, 0.006)
    前.合う("図29 メモリなしの終わり", 基[1], 1.92, 0.006)
    fig, 軸 = plt.subplots(2, 4, figsize=(幅, 2.9), layout="constrained", sharex=True, sharey=True)
    for ax, k in zip(軸.flat, メモリたち):
        _, 色, x = 面[k]
        y = x[x.長さ.notna()]
        for v in y.分散:
            ax.plot(range(1, len(v) + 1), v, color=色, lw=0.9, marker="o", ms=2, alpha=0.75)
        続 = sum(bool((np.diff(v) < 0).all()) for v in y.分散)
        縮 = int((y.分散_終 < y.分散_始).sum())
        logger.info("  図29 %s：%d人、下がり続けた人 %d、縮小 %d・拡大 %d", k, len(y), 続, 縮, len(y) - 縮)
        assert 続 == 0, k                                   # 本文「下がり続けた被験者はいなかった」
        assert (縮 > len(y) - 縮) == (k in ("M03", "M12", "M13")), k   # 本文「縮小のほうが多かったのは3件だけ」
        ax.set(xlim=(0.6, 11.4), xticks=range(1, 12, 2), ylim=(0, 5), yticks=range(6))
        ax.set_title(f"{k}（{len(y)}人）", fontsize=6.8, fontweight="bold", color=色)
        前.枠を消す(ax)
        ax.grid(axis="y", alpha=0.25)
    fig.supxlabel("ターン", fontsize=6.8)
    fig.supylabel("5曲の分散（ターンごと）", fontsize=6.8)
    保存(fig, 29, "5曲の分散_メモリごと")


def 前_目安(m: dict) -> float:
    return m["B"]["でたらめ5曲の分散"]


# 場面の図の色。下から積む順。濃い赤と薄い赤を足すと、本文の「rap／hip hop がつく曲」の数になる。色はメモリの8色を使わない
組の色 = {"rap／hip hop（lo-fi hip hop を除く）": "#B5473A", "lo-fi hip hop": "#E3A79D", "classical／violin": "#3A7D8C", "その他": "#F1F1F1"}


def 組(m: dict, i: int) -> str:
    """1曲を1つの組に決める。lo-fi hip hop は、rap／hip hop の曲のうち、lo-fi 系のジャンル名（lo-fi で始まる名前、chillhop、beats）も持つもの。"""
    import 実験2_途中の分析 as E
    w = m["ws"][i]
    濃, 薄, 青, 他 = 組の色
    if E.is_target(w, "ラップ"):
        return 薄 if E.is_target(w, "lo-fi") else 濃
    return 青 if E.is_target(w, "クラシック・ヴァイオリン") else 他


短い = {"contemporary classical": "cont. classical", "singer-songwriter": "singer-songw.", "retro electro": "electro",
      "alternative rock": "alt. rock", "alternative dance": "alt. dance"}


def 代表の名(m: dict, i: int, c: str) -> str:
    """マスに書くジャンル名を1つ選ぶ。色の付いた曲は、その色に当たるジャンル名のうち先頭のもの。灰色の曲は、曲の一覧で先頭のジャンル名。
    （2026-12-24 まで、灰色の曲では jazz・folk・bossa nova を先に選んでいた。3つに色を付けていた最初の版の名残で、理由がないので外した。）"""
    import 実験2_途中の分析 as E
    w = m["ws"][i]
    if c == "lo-fi hip hop":
        return c
    的 = {"rap／hip hop（lo-fi hip hop を除く）": "ラップ", "classical／violin": "クラシック・ヴァイオリン"}.get(c)
    名 = next((s for s in w if 的 and E.is_target([s], 的)), w[0] if w else "—")
    return 短い.get(名, 名)


def 図31(m: dict, R: pd.DataFrame) -> None:
    """主張：予想したジャンルの曲は、少しずつ増えたのではなく、あるターンでまとまって提示された。
    被験者を縦一列に並べてターンをそろえ、1ターンの5曲をすき間なく積んで1本の柱にする（ターンの間だけ空ける）。同じ組の曲は柱の下から
    まとめて積み、曲ごとのジャンル名を書く。縦軸の目盛りは、毎回5曲なので付けない。
    ターンの番号は、柱から離れると追いにくいので、被験者ごとに柱のすぐ上に書く。
    ただし番号は脇の情報なので、小さく薄い灰色にし、「ターン」の字は一番上だけに書く。"""
    人たち = list(場面の人)
    長 = max(len(R[(R.人 == p) & (R.課題 == "task2")].q.iloc[0]) for p in 人たち)
    fig, 軸 = plt.subplots(len(人たち), 1, figsize=(前.幅pt["全"] / 72, 4.6), layout="constrained", sharex=True)
    半 = 0.465
    for ax, p in zip(軸, 人たち):
        q = R[(R.人 == p) & (R.課題 == "task2")].iloc[0].q
        for t, x in enumerate(q, 1):
            assert len(x) == 5, (p, t)
            曲 = sorted((list(組の色).index(組(m, i)), 代表の名(m, i, 組(m, i))) for i in x)
            for 段, (番, 名) in enumerate(曲):
                色 = list(組の色.values())[番]
                ax.add_patch(Rectangle((t - 半, 段), 2 * 半, 1, fc=色, ec="white", lw=0.5))
                ax.text(t, 段 + 0.47, 名, ha="center", va="center", fontsize=6, color=("white", "black", "white", "#555555")[番])
            注目 = t in 場面の人[p]
            ax.text(t, 5.12, str(t), ha="center", va="bottom", fontsize=6, color="#A0A0A0")
            ax.add_patch(Rectangle((t - 半, 0), 2 * 半, 5, fill=False, ec="black" if 注目 else "#BDBDBD", lw=1.6 if 注目 else 0.5, zorder=6, clip_on=False))
        logger.info("  図31 %s：%s", p, [[組(m, i) for i in x].count("その他") for x in q])
        if ax is 軸[0]:
            ax.text(0.46, 5.12, "ターン", ha="right", va="bottom", fontsize=6, color="#A0A0A0")
        ax.set(ylim=(-0.12, 5.85), xticks=[], yticks=[])
        ax.text(0.46, 2.5, p, ha="right", va="center", fontsize=7.5, fontweight="bold")
        ax.spines[:].set_visible(False)
    軸[-1].set(xlim=(0.02, 長 + 0.48))
    fig.legend([Patch(fc=c, ec="#BDBDBD", lw=0.5) for c in 組の色.values()] + [Patch(fill=False, ec="black", lw=1.6)],
               [*組の色, "表8で示すターン"], loc="outside lower center", ncols=5, frameon=False, fontsize=6.3, columnspacing=1.2, handlelength=1.4)
    保存(fig, 31, "急に提示された場面")


def 図26(m: dict) -> None:
    """主張：8件のうち6件で、メモリなしのAIの、全曲の重心からのずれとほぼ反対の向きへ移動し、M08 が最も大きかった。
    左＝全曲の地図の上の矢印、右＝移動の大きさ（大きい順）。右の名前の色が、左の矢印の凡例を兼ねる。"""
    import 実験1_仮説_共通 as C
    q = pd.read_csv(C.表の場所 / "表4_メモリごとの向き強さ地点.csv").set_index("メモリ")
    g2 = pd.read_csv(C.表の場所 / "表5_課題2の一人ずつのずれ.csv")
    な = q.loc["なし", ["地点_第1軸", "地点_第2軸"]].to_numpy(float)
    動 = {k: g2[g2.群 == k][["ずれ_第1軸", "ずれ_第2軸"]].mean().to_numpy() for k in C.メモリたち}
    順 = sorted(動, key=lambda k: -np.hypot(*動[k]))
    前.合う("図26 M08 の大きさ", float(np.hypot(*動["M08"])), 1.26, 0.006)
    前.合う("図26 M03 の大きさ", float(np.hypot(*動["M03"])), 0.25, 0.006)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.75), layout="constrained", width_ratios=(1.75, 1))
    前.拡大の地図(ax, m["B"], (-1.75, 0.65, -1.75, 0.3), 小窓=(0.0, 0.70, 0.30, 0.30))
    ax.plot([0, な[0]], [0, な[1]], color=前.濃灰, ls="--", lw=1.0, zorder=7)
    for k in 順:
        ax.annotate("", xy=な + 動[k], xytext=な, zorder=8, arrowprops={"arrowstyle": "-|>,head_length=0.4,head_width=0.2",
                    "color": C.メモリ色[k], "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
    ax.plot(*な, "*", ms=9, color=前.濃灰, mec="black", mew=0.5, zorder=10)
    ax.text(な[0] - 0.07, な[1], "メモリなし", fontsize=6.5, ha="right", va="center", zorder=9)
    for k, (dx, dy, ha) in {"M08": (0.05, 0.03, "left"), "M03": (0.05, -0.03, "left"), "M11": (0.06, -0.02, "left")}.items():
        ax.text(*(な + 動[k] + np.array([dx, dy])), k, color=C.メモリ色[k], fontsize=6.8, fontweight="bold", ha=ha, va="center", zorder=11)
    ax.set_xlabel(横の名, fontsize=6.8)
    ax.set_ylabel(縦の名, fontsize=6.8)
    for i, k in enumerate(順):
        v = float(np.hypot(*動[k]))
        bx.barh(i, v, color=C.メモリ色[k], height=0.68)
        bx.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=6.5)
    bx.set_yticks(range(len(順)), [f"{k}（{int(q.loc[k, '人'])}人）" for k in 順], fontsize=6.8)
    for t, k in zip(bx.get_yticklabels(), 順):
        t.set(color=C.メモリ色[k], fontweight="bold")
    bx.set(ylim=(len(順) - 0.4, -0.6), xlim=(0, 1.5))
    bx.set_xlabel("重心の移動の大きさ", fontsize=6.8)
    前.枠を消す(bx)
    保存(fig, 26, "メモリごとの向き")
    前.体裁をそろえる()                                 # 地図の道具を読み込むと体裁が変わるので戻す


def 含む(m: dict, n: str):
    return m["G"].含む(n)


差の色 = LinearSegmentedColormap.from_list("差", ["#C98A3C", "#F0DDC2", "#FFFFFF", "#CFE2E6", 前.主])


def 差の表(ax, 値: np.ndarray, 行名: list[str], 上限: float = 40):
    """数はジャンル名の割合（%）、色はいちばん上の行（メモリなし）との差。青＝増えた、茶＝減った。"""
    差 = 値 - 値[0]
    im = ax.imshow(差, cmap=差の色, vmin=-上限, vmax=上限, aspect="auto")
    for (i, j), v in np.ndenumerate(値):
        ax.text(j, i, f"{np.floor(round(v, 6) + 0.5):.0f}", ha="center", va="center", fontsize=6.5, color="white" if 差[i, j] > 上限 * 0.75 else "black",
                fontweight="bold" if i and abs(差[i, j]) >= 10 else "normal")
    改 = {"singer-songwriter": "singer-\nsongwriter", "rap／hip hop": "rap／\nhip hop", "bossa nova": "bossa\nnova"}
    ax.set_xticks(range(値.shape[1]), [改.get(n, n) for n in 見る名], fontsize=6.3)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(行名)), 行名, fontsize=6.5)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.axhline(0.5, color="black", lw=0.6)
    for y in np.arange(1.5, len(行名) - 1):
        ax.axhline(y, color="white", lw=1.2)
    return im


def 色の帯(fig, im, 軸) -> None:
    c = fig.colorbar(im, ax=軸, orientation="horizontal", shrink=0.45, aspect=32, pad=0.03)
    c.set_label("メモリなしとの差（ポイント。青は増えた、茶は減ったジャンル）", fontsize=6.5)
    c.ax.tick_params(labelsize=6.3, length=2)
    c.outline.set_visible(False)


def 図32(m: dict, R: pd.DataFrame) -> pd.DataFrame:
    """実験1の8件と、被験者を増やした実験2の M08（いちばん下の行）。割合の高いジャンルがメモリごとに異なるか、
    M08 で予想したジャンルが増えたかを、メモリなしとの差の色で見る。"""
    def 平均(x: pd.DataFrame, f) -> float:
        return float(100 * np.mean([np.mean([f(m["ws"][i]) for t in q for i in t]) for q in x.q]))

    def 行の値(x: pd.DataFrame) -> list[float]:
        return [平均(x, 含む(m, n)) for n in 見る名]

    二 = R[R.課題 == "task2"]
    無 = 二[(二.実験 == 1) & (二.メモリ == "なし")]
    行 = [("メモリなし（26人）", 行の値(無))]
    for x in メモリたち:
        g = 二[(二.実験 == 1) & (二.メモリ == x)]
        行.append((f"{x}（{len(g)}人）", 行の値(g)))
    M = 二[二.実験 == 2]
    行.append((f"実験2の M08（{len(M)}人）", 行の値(M)))
    t = pd.DataFrame([v for _, v in 行], index=[n for n, _ in 行], columns=見る名)
    前.合う("図32 メモリなしの jazz", t.iloc[0]["jazz"], 54.6, 0.06)
    前.合う("図32 実験2の M08 の rap", t.iloc[-1]["rap／hip hop"], 10.7, 0.06)
    fig, ax = plt.subplots(figsize=(前.幅pt["全"] / 72, 3.0), layout="constrained")
    im = 差の表(ax, t.to_numpy(), list(t.index))
    ax.axhline(len(t) - 1.5, color="black", lw=0.6)          # 実験1の8件と、実験2の M08 を分ける
    色の帯(fig, im, ax)
    保存(fig, 32, "ジャンルの割合_メモリごと")

    return t


def 図33(m: dict, R: pd.DataFrame) -> pd.DataFrame:
    """主張：AIが提示した曲の重心が「明るい・踊れる」の側へ移動した6件では、被験者が最後に選んだ8曲の重心も同じ側へ移動した。
    左＝AIが提示した曲（図26の左と同じ矢印）、右＝選ばれた8曲。同じ縮尺で並べる。矢印は、同じカフェのメモリなしとの差の平均。"""
    import 実験1_仮説_共通 as C
    import 手法_共通 as k
    B = m["B"]
    番, Y = B["番号"], B["Y"]
    g2 = pd.read_csv(C.表の場所 / "表5_課題2の一人ずつのずれ.csv").set_index("participant_id")
    選 = k.参加者の記録().層["最後の8曲"][["participant_id", "task", "song_id"]]
    二 = R[(R.実験 == 1) & (R.課題 == "task2")]
    重心 = {"提示": {r.人: Y[[i for q in r.q for i in q]].mean(0) for r in 二.itertuples()},
           "選んだ": {p: Y[[番[s] for s in g.song_id if s in 番]].mean(0) for p, g in 選[選.task == "task2"].groupby("participant_id")}}
    fig, 軸 = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 3.3), layout="constrained", sharex=True, sharey=True)
    行 = []
    for ax, (名, 点), 題 in zip(軸, 重心.items(), ("AIが提示した曲", "被験者が最後に選んだ8曲")):
        t = pd.DataFrame(点, index=["x", "y"]).T.join(g2[["群", "カフェ"]], how="inner")
        前.合う(f"図33 {名} の人", len(t), 54, 0)
        無 = t[t.群 == "なし"]
        差 = t[["x", "y"]] - 無.groupby("カフェ")[["x", "y"]].mean().loc[t.カフェ].to_numpy()
        星 = 無[["x", "y"]].mean().to_numpy()
        前.拡大の地図(ax, B, (-1.75, 0.65, -1.85, 0.3), 小窓=(0.0, 0.72, 0.28, 0.28) if 名 == "提示" else None)
        動 = {x: 差[t.群 == x] for x in メモリたち}
        for x in sorted(動, key=lambda x: -np.hypot(*動[x].mean())):
            ax.annotate("", xy=星 + 動[x].mean().to_numpy(), xytext=星, zorder=8, arrowprops={
                "arrowstyle": "-|>,head_length=0.4,head_width=0.2", "color": C.メモリ色[x], "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
            行.append({"曲": 名, "メモリ": x, "人": len(動[x]), "第1軸": 動[x].x.mean(), "第2軸": 動[x].y.mean(), "第1軸が正の人": int((動[x].x > 0).sum())})
        ax.plot(*星, "*", ms=9, color=前.濃灰, mec="black", mew=0.5, zorder=10)
        ax.text(星[0] - 0.07, 星[1], "メモリなし", fontsize=6.5, ha="right", va="center", zorder=9)
        ax.set_title(題, fontsize=7.2, fontweight="bold")
        ax.set_xlabel(横の名, fontsize=6.8)
        ax.set_ylabel(縦の名 if 名 == "提示" else "", fontsize=6.8)
    表 = pd.DataFrame(行).sort_values(["曲", "メモリ"])
    v = 表.set_index(["曲", "メモリ"]).第1軸
    前.合う("図33 提示 M08 の第1軸", v["提示", "M08"], 1.20, 0.006)
    前.合う("図33 選んだ M08 の第1軸", v["選んだ", "M08"], 1.42, 0.006)
    fig.legend(handles=[Line2D([], [], color=C.メモリ色[x], lw=2, label=x) for x in メモリたち], loc="outside lower center",
               ncol=8, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.4)
    保存(fig, 33, "選ばれた8曲の重心の移動")
    前.体裁をそろえる()                                 # 地図の道具を読み込むと体裁が変わるので戻す
    return 表


def 角丸(ax, x: float, y: float, w: float, h: float, 面: str, 線: str = "none", 丸: float = 6, 太さ: float = 0.8, 層: float = 2) -> None:
    ax.add_patch(FancyBboxPatch((x + 丸, y + 丸), w - 2 * 丸, h - 2 * 丸, boxstyle=f"round,pad={丸},rounding_size={丸}",
                                fc=面, ec=線, lw=太さ, zorder=層))


def 図34() -> None:
    """検索クエリの語の出どころ。左から右へ、プロンプト → 検索クエリ → 提示された5曲。矢印は水平か垂直だけ。
    メモリは、曖昧なプロンプトの検索クエリにだけ、下から加わる（破線＝筆者の考え）。言葉と曲の数は、本文の表9から写した。"""
    W, H = 前.幅pt["全"], 204
    赤, 青, 墨, 淡, 人の色, 吹 = "#B5473A", "#3A7D8C", "#333333", "#777777", "#8A8A8A", "#ECEDEF"
    面の色 = {青: "#C3DCE1", 赤: "#F3CFC8"}
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    fig.canvas.draw()

    def 字(x: float, y: float, s: str, 大: float = 7, **q):
        return ax.text(x, y, s, **{"ha": "center", "va": "center", "fontsize": 大, "color": 墨, "linespacing": 1.4, "zorder": 4, **q})

    def 語並び(中心: float, y: float, 語: list[tuple[str, str | None]], 大: float, 間: float) -> float:
        """語を横に並べ、色をつけた語の中心の x を返す"""
        字たち = [字(0, y + 2.9, s, 大, ha="left", va="baseline", color=c or 墨, fontweight="bold" if c else "normal") for s, c in 語]
        幅 = [t.get_window_extent().transformed(ax.transData.inverted()).width for t in 字たち]
        x, 中 = 中心 - (sum(幅) + 間 * (len(幅) - 1)) / 2, 中心
        for t, w, (_, c) in zip(字たち, 幅, 語):
            t.set_x(x)
            if c:
                角丸(ax, x - 2.5, y - 7, w + 5, 14, 面の色[c], 丸=2.5, 太さ=0, 層=3)
                中 = x + w / 2
            x += w + 間
        return 中

    def 矢(a: tuple, b: tuple, 太さ: float, 色: str, 頭: float, 線="-") -> None:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=頭, lw=太さ, ls=線, color=色, shrinkA=0, shrinkB=0, zorder=5))

    吹x, 吹w, 問x, 問w, 果x, 果w, 高 = 24, 88, 180, 122, 338, 86, 38
    吹中, 問中, 果中 = 吹x + 吹w / 2, 問x + 問w / 2, 果x + 果w / 2
    矢左, 矢右 = 吹x + 吹w + 5, 問x - 5
    上, 下 = 38, 110
    字(問中, 上 - 28, "検索クエリ", color=淡)
    字(果中, 上 - 28, "提示された5曲", color=淡)
    for y, 名, 題, 色, 結果 in ((上, "P7", "はっきりしたプロンプト", 青, "classical"), (下, "P13", "曖昧なプロンプト", 赤, "hip hop")):
        字(吹中, y - 28, 題, 7.6, fontweight="bold")
        ax.add_patch(Circle((9, y - 15.4), 3.6, fc=人の色, ec="none"))             # 人の形は論文全体で1つ（図14などと同じ立ち姿）
        角丸(ax, 3.8, y - 10.2, 10.4, 13.6, 人の色, 丸=2, 太さ=0)
        ax.add_patch(Rectangle((5.6, y), 6.8, 15, fc=人の色, ec="none"))
        字(9, y + 21, 名, 6.3, color=淡)
        角丸(ax, 吹x, y - 高 / 2, 吹w, 高, 吹, 丸=7, 太さ=0)
        ax.add_patch(Polygon([(吹x + 1, y - 6), (吹x - 5, y), (吹x + 1, y + 6)], fc=吹, ec="none"))
        角丸(ax, 問x, y - 高 / 2, 問w, 高, "white", 墨)
        矢((問x + 問w + 5, y), (果x - 5, y), 1.1, 墨, 9)
        角丸(ax, 果x, y - 高 / 2, 果w, 高, 色, 丸=7, 太さ=0)
        字(果中, y - 5.5, f"{結果} に偏った", 8, color="white", fontweight="bold")
        字(果中, y + 8.5, "5曲のうち4曲", 6.6, color="white")
    語並び(吹中, 上 - 7.5, [("（プロンプト）", 青)], 7.8, 3)
    字(吹中, 上 + 8.5, "（公開していない）", 7.8)
    字(吹中, 下, "（プロンプト）", 7.8)
    語並び(問中, 上, [("（検索クエリ）", 青)], 7, 4.5)
    語 = 語並び(問中, 下, [("（検索クエリ）", 赤)], 8, 4.5)
    矢((矢左, 上), (矢右, 上), 2.6, 青, 13)
    字((矢左 + 矢右) / 2 - 1, 上 - 10, "楽器を指定", 7.2, color=青, fontweight="bold")
    矢((矢左, 下), (矢右, 下), 0.9, "#999999", 8)
    字((矢左 + 矢右) / 2 - 1, 下 - 9, "雰囲気だけ", 7.2, color=淡)
    角丸(ax, 語 - 34, 168, 68, 32, "white", 赤, 丸=4, 太さ=1)
    字(語, 175.5, "メモリ（M08）", 6.6)
    語並び(語, 189.5, [("ラップ", 赤)], 7.8, 0)
    矢((語, 165), (語, 下 + 高 / 2 + 3), 2.6, 赤, 13, (0, (1.7, 0.9)))
    字(語 + 9, 149, "ジャンルを補う", 7.2, ha="left", color=赤, fontweight="bold")
    保存(fig, 34, "検索クエリの語の出どころ")


def 図36(d: dict) -> None:
    """左＝変位ベクトルの長さ（主張1：8件のうち7件で、曖昧なプロンプトのほうが長い）、
    右＝全曲の地図の上の変位ベクトル（主張2：曖昧なプロンプトでは、M13 だけが反対の側へ移動した）。"""
    import 実験3_結論の図 as K
    import 実験3_論文の図 as Z
    from matplotlib.lines import Line2D
    fig, (bx, ax) = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.95), layout="constrained", width_ratios=(1, 1.55))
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
        t.set_visible(False)                         # 全曲の重心は、拡大した範囲の外
    札 = {"M13": (0, 0.05, "center"), "M08": (0, -0.055, "center"), "M01": (0.0, -0.055, "center"), "M05": (-0.018, -0.052, "center"),
         "M14": (-0.03, -0.02, "right"), "M03": (-0.016, 0.022, "right"), "M11": (-0.03, 0.0, "right"), "M12": (-0.03, 0.035, "right")}
    for 頼 in ("はっきり", "曖昧"):
        o = K.なしの点(d, 頼)
        for k in Z.メモリ:
            r = d["ま"][(d["ま"].区分 == 頼) & (d["ま"].メモリ == k)].iloc[0]
            曖 = 頼 == "曖昧"
            ax.plot([o.着地x, r.先x], [o.着地y, r.先y], color=Z.いろ[k], lw=1.3, ls="-" if 曖 else (0, (2.5, 1.2)), zorder=8)
            ax.plot(r.先x, r.先y, "o", ms=4, mfc=Z.いろ[k] if 曖 else "white", mec=Z.いろ[k], mew=0.9, zorder=10)
            if 曖:
                dx, dy, ha = 札[k]
                ax.text(r.先x + dx, r.先y + dy, k, color=Z.いろ[k], fontsize=6.5, fontweight="bold", ha=ha, va="center", zorder=12)
        ax.plot(o.着地x, o.着地y, "*", ms=8, color=前.濃灰, mec="black", mew=0.5, zorder=12)
    ax.text(-0.43, -0.86, "はっきりした\nプロンプト", fontsize=6.5, ha="center", va="center", zorder=12)
    ax.text(0.27, -0.86, "曖昧な\nプロンプト", fontsize=6.5, ha="center", va="center", zorder=12)
    ax.set_xlabel(横の名, fontsize=6.8)
    ax.set_ylabel(縦の名, fontsize=6.8)
    点線 = (0, (2.5, 1.2))
    fig.legend([Line2D([], [], color="black", lw=1, marker="o", ms=4), Line2D([], [], color="black", lw=1, ls=点線, marker="o", mfc="white", ms=4),
                Line2D([], [], ls="", marker="*", ms=8, color=前.濃灰, mec="black", mew=0.5)],
               ["曖昧なプロンプト", "はっきりしたプロンプト", "メモリなしの重心"], loc="outside lower center", ncols=3, frameon=False)
    保存(fig, 36, "曖昧とはっきりの変位ベクトル")


def 図37(m: dict, d: dict) -> pd.DataFrame:
    """数は割合、色は同じ種類のプロンプトのメモリなしとの差。主張：どのジャンルが増えたかは、メモリによって異なる。"""
    import 実験3_結論の図 as K
    行 = {}
    for 頼 in ["曖昧", "はっきり"]:
        for g in ["メモリなし", *メモリたち]:
            j = K.曲(d, 頼, g)
            assert len(j) == 1000, (頼, g, len(j))
            行[(頼, g)] = [100 * np.mean([含む(m, n)(m["ws"][i]) for i in j]) for n in 見る名]
    t = pd.DataFrame(行, index=見る名).T
    前.合う("図37 曖昧 M08 の rap", t.loc[("曖昧", "M08"), "rap／hip hop"], 45.3, 0.05)
    前.合う("図37 はっきり なしの rap", t.loc[("はっきり", "メモリなし"), "rap／hip hop"], 3.4, 0.05)
    fig, 軸 = plt.subplots(2, 1, figsize=(前.幅pt["全"] / 72, 4.3), layout="constrained")
    for ax, 頼, 題 in zip(軸, ["曖昧", "はっきり"], ["曖昧なプロンプト", "はっきりしたプロンプト"]):
        im = 差の表(ax, t.loc[頼].to_numpy(), list(t.loc[頼].index))
        ax.set_title(題, fontsize=7, loc="left", fontweight="bold")
    軸[1].tick_params(labeltop=False)
    色の帯(fig, im, 軸)
    保存(fig, 37, "実験3のジャンルの割合")
    return t


def 図38(d: dict) -> None:
    """左＝M13 の好みの語（主張1：M13 でだけ、とくに曖昧なプロンプトで検索クエリに入った）、
    右＝rap／hip hop（主張2：M08 の増え方は、曖昧なプロンプトのほうで大きくはなかった）。比べる M08 とメモリなしだけに色をつける。"""
    import 実験3_論文の図 as Z
    語 = d["語"]

    def 値(頼: str, g: str, 列: str) -> float:
        return float(語[(語.頼み == 頼) & (語.条件 == ("なし" if g == "メモリなし" else g))][列].mean() * 100)

    for 頼 in ("曖昧", "はっきり"):
        for g in Z.群:
            if g != "M13":
                前.合う(f"図38 {頼} {g} の M13 の語", 値(頼, g, "3つのどれか") + 値(頼, g, "カネコアヤノ"), 0, 0)
    前.合う("図38 M13 ジャンル名", 値("曖昧", "M13", "3つのどれか"), 49.0, 0.05)
    前.合う("図38 M08 の rap", 値("はっきり", "M08", "rap"), 21.5, 0.05)
    fig, (bx, ax) = plt.subplots(1, 2, figsize=(前.幅pt["全"] / 72, 2.4), layout="constrained", sharey=True, width_ratios=(1, 2.5))
    薄 = "#C9C9C9"
    順 = ["メモリなし", "M08", *[g for g in Z.メモリ if g != "M08"]]
    for k, 頼 in enumerate(("曖昧", "はっきり")):
        for i, 列 in enumerate(("3つのどれか", "カネコアヤノ")):
            y = 値(頼, "M13", 列)
            bx.bar(i + (k - 0.5) * 0.4, y, width=0.36, facecolor=前.M13色 if k == 0 else "white", edgecolor=前.M13色, lw=0.9)
            bx.text(i + (k - 0.5) * 0.4, y + 1.3, f"{y:.1f}", ha="center", fontsize=6.3)
        for i, g in enumerate(順):
            色 = {"メモリなし": "#444444", "M08": 前.M08色}.get(g, 薄)
            x = i + (0.4 if i > 1 else 0)
            y = 値(頼, g, "rap")
            ax.bar(x + (k - 0.5) * 0.4, y, width=0.36, facecolor=色 if k == 0 else "white", edgecolor=色, lw=0.9)
            ax.text(x + (k - 0.5) * 0.4 + 0.06 * k, y + 1.3, f"{y:.1f}" if i < 2 else f"{y:.0f}", ha="center", fontsize=6.3,
                    color="black" if i < 2 else "#888888")
    ax.set_xticks([i + (0.4 if i > 1 else 0) for i in range(9)], ["メモリ\nなし", *順[1:]], fontsize=6.5)
    for t in ax.get_xticklabels()[2:]:
        t.set_color("#888888")
    bx.set_xticks([0, 1], ["好みの\nジャンル名", "好きな\nアーティスト"], fontsize=6.5)
    bx.set_title("M13 に書かれた好みの語（M13）", fontsize=6.8)
    ax.set_title("rap／hip hop", fontsize=6.8)
    ax.set_ylim(0, 80)
    bx.set_ylabel("検索クエリに語が入った回の割合（%）", fontsize=6.8)
    前.枠を消す(ax)
    前.枠を消す(bx)
    fig.legend([Patch(fc="#444444", ec="#444444"), Patch(fc="white", ec="#444444")], ["曖昧なプロンプト", "はっきりしたプロンプト"],
               loc="outside lower center", ncols=2, frameon=False)
    保存(fig, 38, "検索クエリの語")


def 数を書く(R: pd.DataFrame, 割1: pd.DataFrame, 割3: pd.DataFrame, 選: pd.DataFrame) -> None:
    """本文で使う数。被験者の番号は、実験2の P1〜P13 だけ。"""
    数の先.mkdir(parents=True, exist_ok=True)
    上, 下 = 面たち(R)
    行 = []
    for 題, _, x in 上 + 下:
        y = x[x.長さ.notna()]
        D = np.stack([b - a for a, b in zip(y.始, y.終)])
        行.append({"面": 題, "人": len(x), "4ターン以上": len(y), "長さの平均": y.長さ.mean(), "長さの中央値": y.長さ.median(),
                  "平均の動き_第1軸": D[:, 0].mean(), "平均の動き_第2軸": D[:, 1].mean(),
                  "左へ": int((D[:, 0] < 0).sum()), "下へ": int((D[:, 1] < 0).sum()),
                  "分散_初め": y.分散_始.mean(), "分散_終わり": y.分散_終.mean(), "小さくなった": int((y.分散_終 < y.分散_始).sum())})
    pd.DataFrame(行).round(3).to_csv(数の先 / "動きと分散.csv", index=False)
    e = R[(R.実験 == 2) & (R.課題 == "task2")]
    pd.DataFrame({"被験者": e.人, "長さ": e.長さ, "向き": [np.degrees(np.arctan2(*(b - a)[::-1])) for a, b in zip(e.始, e.終)],
                  "長さ_課題1": R[(R.実験 == 2) & (R.課題 == "task1")].set_index("人").長さ.reindex(e.人).to_numpy(),
                  "分散": [" ".join(f"{v:.2f}" for v in x) for x in e.分散]}).round(2).to_csv(数の先 / "実験2_一人ずつ.csv", index=False)
    割1.round(1).to_csv(数の先 / "ジャンルの割合_実験1と2.csv")
    割3.round(1).to_csv(数の先 / "ジャンルの割合_実験3.csv")
    選.round(2).to_csv(数の先 / "選ばれた8曲の重心の移動.csv", index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    m, R = 材料()
    前.体裁をそろえる()
    図26(m)
    図27と28(m, R)
    図29と30(m, R)
    図31(m, R)
    割1 = 図32(m, R)
    選 = 図33(m, R)
    図34()
    d = 実験3の材料()
    図36(d)
    割3 = 図37(m, d)
    図38(d)
    数を書く(R, 割1, 割3, 選)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
