"""**メモリごとに、どのジャンルへ、誰が連れて行かれたか。カフェ別。**

見方
  横軸　U-Matrix の区画の名前（＝ジャンルのかたまり）。課題2でよく行き先になった順。
  縦軸　一人が1行。メモリごとにまとめ、メモリなしを先頭に置く。
  白丸　はじめの2回（10曲）で、いちばん多かった区画
  塗り丸　おわりの2回（10曲）で、いちばん多かった区画。**大きいほど、その区画に曲が多い**
  小さい灰の点　おわりの10曲が入った、ほかの区画（2曲以上）。主な区画がどれだけ強いかが分かる
  色　メモリごと（`課題2の四枚組.py` と同じ色）

**数えているだけ。** ベクトルも重心も使わない。
U-Matrix のます目の上の位置は座標ではないので、距離や向きは測れない。
区画に入ったかどうかだけなら、壁で決まっているので数えられる。

**注意（図にも書く）**
  メモリ×カフェ あたり1〜3人しかいない。だから、この図は**見取り図であって、検定ではない**。
  「M03 はカフェA でもカフェB でも folk へ行った」と読めても、
  8つのメモリから後出しでいちばん目立つものを選べば、その程度の偏りは偶然でも出る
  （27_ 第6節の二項検定を見ること）。

出すもの
  図_行き先ジャンル_カフェ別.png
  行き先ジャンル.csv
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import Uマトリクス_下じき as U

# `課題2の四枚組.py` と同じ色。どの図でも同じメモリは同じ色にする
メモリ色 = {"M01": "#1f77b4", "M03": "#ff7f0e", "M05": "#d62728",
         "M08": "#2ca02c", "M11": "#9467bd", "M12": "#8c564b",
         "M13": "#e377c2", "M14": "#17becf"}
メモリなしの色 = "#6e6e6e"
ほかの点の色 = "#b9b9b9"


def 区画の名(M: dict, b: int) -> str:
    """区画の名前。73区画すべてに名前がある。

    地図の区画は全部で73ある。そのうち200曲以上入った63だけに名前が付いている
    （`手法_SOM_クラスターにラベル.py` の `小さい盆地 = 200`）。
    残り10は、4〜29ますの小さな区画。数えるときは区別せず、名前だけ番号で出す。
    """
    な = M["名前"].get(b, "")
    return な if な else f"区画{b}（名前なし）"   # 2026-12-13 以降は出ないはず


def 表を作る(t: pd.DataFrame, M: dict) -> pd.DataFrame:
    """一人・一課題につき1行。はじめとおわりの、いちばん多かった区画。"""
    行 = []
    for r in t.itertuples():
        前, 前数, 前並, _ = U.主な区画(r.前の区画)
        後, 後数, 後並, 内訳 = U.主な区画(r.後の区画)
        行.append({
            "participant_id": r.participant_id, "課題": r.課題,
            "メモリ": r.メモリ, "カフェ": r.カフェ, "回数": r.回数,
            "前の区画": 前, "前の名前": 区画の名(M, 前), "前の曲数": 前数,
            "後の区画": 後, "後の名前": 区画の名(M, 後), "後の曲数": 後数,
            "前は同点あり": 前並, "後は同点あり": 後並,
            "おわりのほかの区画": [int(b) for b, n in 内訳.items()
                          if n >= 2 and b != 後],
        })
    return pd.DataFrame(行)


def 横の並び(h: pd.DataFrame, M: dict) -> list[int]:
    """横軸に並べる区画。課題2で行き先になった回数の多い順。"""
    数 = pd.concat([h.後の区画, h.前の区画]).value_counts()
    お = h.後の区画.value_counts()
    return sorted(数.index, key=lambda b: (-int(お.get(b, 0)),
                                           -int(数[b]), int(b)))


def 図(h: pd.DataFrame, M: dict) -> None:
    並び = 横の並び(h, M)
    位置 = {b: i for i, b in enumerate(並び)}
    そのほか = len(並び)        # 横軸に載っていない区画は、いちばん右にまとめる
    カフェ = ["A", "B"]

    # どちらのカフェでも同じ行の並び（メモリごと）にする
    組 = [("メモリなし", "")] + [(m, m) for m in sorted(メモリ色)]
    行たち: dict[str, list] = {c: [] for c in カフェ}
    for c in カフェ:
        for 名, m in 組:
            q = h[(h.カフェ == c) & (h.メモリ == m)]
            q = q.sort_values(["後の区画", "participant_id"],
                              key=lambda s: s.map(位置) if s.name == "後の区画"
                              else s)
            行たち[c].append(("見出し", f"{名}（{len(q)}人）", None))
            if len(q) == 0:
                行たち[c].append(("なし", "　この組はカフェ" + c + "に0人", None))
            for r in q.itertuples():
                行たち[c].append(("人", r.participant_id, r))
            行たち[c].append(("あき", "", None))
    段 = max(len(行たち[c]) for c in カフェ)

    高さ = 0.325 * 段 + 4.1
    fig, 軸 = plt.subplots(1, 2, figsize=(16.6, 高さ), sharex=True)
    for ax, c in zip(軸, カフェ):
        行 = 行たち[c]
        for y, (種, 札, r) in enumerate(行):
            if 種 == "見出し":
                ax.text(-0.75, y, 札, fontsize=9.6, fontweight="bold",
                        va="center", ha="left", color="#333")
                ax.axhline(y, color="#dddddd", lw=0.8, zorder=0)
                continue
            if 種 == "なし":
                ax.text(-0.55, y, 札, fontsize=8.4, va="center", ha="left",
                        color="#999")
                continue
            if 種 != "人":
                continue
            いろ = メモリ色.get(r.メモリ, メモリなしの色)
            a, b = 位置[r.前の区画], 位置[r.後の区画]
            # はじめをすこし上、おわりをすこし下に置く。同じ区画でも隠れないように
            う, し = y - 0.235, y + 0.235
            ax.plot([a, b], [う, し], color=いろ, lw=1.6, alpha=0.55, zorder=2)
            よそ = 0
            for ほか in r.おわりのほかの区画:
                if ほか in 位置:
                    ax.scatter([位置[ほか]], [し], s=14, color=ほかの点の色,
                               zorder=2.5)
                else:
                    よそ += 1
            if よそ:
                ax.scatter([そのほか], [し], s=14 + 8 * (よそ - 1),
                           color=ほかの点の色, zorder=2.5)
            ax.scatter([a], [う], s=30 + 10 * r.前の曲数, facecolor="white",
                       edgecolor=いろ, linewidths=1.5, zorder=3)
            ax.text(a, う, str(r.前の曲数), ha="center", va="center",
                    fontsize=6.2, color=いろ, zorder=3.5)
            ax.scatter([b], [し], s=30 + 10 * r.後の曲数, color=いろ,
                       alpha=0.92, zorder=4)
            if r.後は同点あり:
                ax.scatter([b], [し], s=30 + 10 * r.後の曲数 + 110,
                           facecolor="none", edgecolor="#333", lw=1.0,
                           linestyle=(0, (1.4, 1.2)), zorder=4.5)
            ax.text(b, し, str(r.後の曲数), ha="center", va="center",
                    fontsize=6.4, color="white", fontweight="bold", zorder=5)
        ax.set_yticks([y for y, (種, _, _) in enumerate(行) if 種 == "人"])
        ax.set_yticklabels([札 for 種, 札, _ in 行 if 種 == "人"], fontsize=8.0)
        ax.set_ylim(段 - 0.3, -0.8)
        ax.set_xlim(-0.8, len(並び) + 0.5)
        ax.set_xticks(range(len(並び) + 1))
        ax.set_xticklabels([区画の名(M, b).replace("／", " / ")
                            for b in 並び] + ["そのほかの区画"], fontsize=8.0,
                           rotation=38, ha="right", rotation_mode="anchor")
        ax.axvline(len(並び) - 0.5, color="#cccccc", lw=0.9)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_title(f"カフェ{c}（{int((h.カフェ == c).sum())}人）", fontsize=12)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)

    印 = [Line2D([], [], color="#555", lw=0, marker="o", ms=7,
                markerfacecolor="white", label="上の白丸＝はじめの2回で、いちばん多かった区画"),
         Line2D([], [], color="#555", lw=0, marker="o", ms=9,
                label="下の塗り丸＝おわりの2回で、いちばん多かった区画"
                      "（丸の中の数字と大きさ＝10曲のうち何曲）"),
         Line2D([], [], color=ほかの点の色, lw=0, marker="o", ms=5,
                label="小さい灰の点＝おわりに2曲以上入った、ほかの区画"
                      "（いちばん右は、横軸に載っていない区画のぶん）"),
         Line2D([], [], color="#333", lw=0, marker="o", ms=11,
                markerfacecolor="none", linestyle=(0, (1.4, 1.2)),
                label="点線の輪＝1位が同点だった人（番号の小さい区画を選んでいる）")]
    fig.legend(handles=印, loc="lower center", ncol=2, fontsize=9.8,
               frameon=False, bbox_to_anchor=(0.5, 0.004))
    印2 = [Line2D([], [], color=メモリなしの色, lw=3, label="メモリなし")] + \
        [Line2D([], [], color=メモリ色[m], lw=3, label=m)
         for m in sorted(メモリ色)]
    fig.legend(handles=印2, loc="upper center", ncol=9, fontsize=9.6,
               frameon=False, bbox_to_anchor=(0.5, 1 - 1.22 / 高さ))
    fig.suptitle(
        "課題2　メモリごとに、誰が、どのジャンルへ行ったか（カフェ別）\n"
        "横軸は U-Matrix の区画（ジャンルのかたまり）、縦は一人ずつ。"
        "丸が右へ行くほど、よく行き先になる区画。\n"
        "メモリ×カフェ あたり1〜3人しかいない。"
        "この図は見取り図であって、検定ではない（27_ 第6節の二項検定を見ること）",
        fontsize=12.6, y=1 - 0.16 / 高さ, va="top")
    fig.subplots_adjust(top=1 - 2.05 / 高さ, bottom=2.70 / 高さ,
                        left=0.085, right=0.995, wspace=0.14)
    fig.savefig(U.出し先 / "図_行き先ジャンル_カフェ別.png", dpi=150)
    plt.close(fig)


def main() -> None:
    U.出し先.mkdir(parents=True, exist_ok=True)
    M = U.地図を読む()
    t = U.前と後(M)
    h = 表を作る(t, M)
    h.to_csv(U.出し先 / "行き先ジャンル.csv", index=False)
    図(h[h.課題 == "課題2"].copy(), M)

    二 = h[h.課題 == "課題2"]
    print("── メモリ × カフェ × おわりのジャンル（人数）──")
    for m in [""] + sorted(メモリ色):
        q = 二[二.メモリ == m]
        if not len(q):
            continue
        名 = "メモリなし" if m == "" else m
        for c in ("A", "B"):
            g = q[q.カフェ == c]
            中 = "、".join(f"{n}（{v}人）" for n, v in
                         g.後の名前.value_counts().items()) or "0人"
            print(f"　{名:　<6} カフェ{c}　{中}")
    print(f"\n　同点（いちばん多い区画が2つ以上）だった人　"
          f"はじめ {int(二.前は同点あり.sum())}人／"
          f"おわり {int(二.後は同点あり.sum())}人（{len(二)}人中）")
    print("　→ 同点のときは区画の番号の小さいほうを選んでいる。図を読むときの注意。")


if __name__ == "__main__":
    main()
