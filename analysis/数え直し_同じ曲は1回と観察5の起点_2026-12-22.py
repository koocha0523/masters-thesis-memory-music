"""第5章の数え直し2つ（C7＝旧 (6-8)）。

1. C10　ジャンルの割合を「同じ曲は1回」で数え直す
   書き留めた計画（2026-12-01）は「AIが見せた曲すべて（同じ曲は1回と数える）」。
   いままでの道具（ジャンル名で置き換える数.py、実験2_仮説2の図_課題2だけ.py）は「同じ曲も数える」で数えていた。
   ここでは、被験者ごと・課題ごとに、同じ曲を1回だけ数える形でも出し、いままでの数と並べる。
   あわせて、分析に用いた課題（課題1・課題2）で、同じ曲が2回以上提示されたことがあるかを数える。

2. C7　実験2の観察(5)の起点を、実験1と同じ「最初の2ターンでAIが提示した10曲の重心」にそろえる
   実験1（5.2.5節(5)、実験1_仮説_結論の図.py の 二つの重心）は、起点＝1・2ターン目の曲の重心、
   終点＝被験者が最後に選んだ8曲の重心。実験2の(5)は、起点が「課題2でAIが提示した曲すべての重心」だった。
   両方の起点で、課題2の「下へ移動した人数」（第2軸がマイナス）をカフェ別に出す。
   実験1のメモリなし80組の数（第1軸 −0.17・左へ52組、第2軸 −0.16・下へ49組）が同じ道具で出ることも確かめる。

読むのは `データ/` と `書き出し/` の表（曲のIDと数だけ）。生データ・発言・AIの文・メモリの文章は読まない。
出すのは数のまとめだけ（一人ずつの曲は出さない）。

使い方（分析の道具のフォルダで）:
    uv run python 数え直し_同じ曲は1回と観察5の起点_2026-12-22.py \
        > ../数え直し_2026-12-22/数え直しの出力.txt
"""

from __future__ import annotations

import csv
import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import 手法_共通 as k
import 実験1_仮説_共通 as C
import 実験2_本分析 as E2
import 実験2_途中の分析 as E

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("Z", HERE / "ジャンル名で置き換える数.py")
Z = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Z)

E1表 = HERE / "../書き出し/本実験"
E2表 = HERE / "../書き出し/実験2_途中_20261213_1907"


def 見出し(s: str) -> None:
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


def 一回(xs: list) -> list:
    """並びを保ったまま、同じものを1回にする。"""
    return list(dict.fromkeys(xs))


# ---------------------------------------------------------------- 0. 重なりの数
def 重なりの数() -> None:
    見出し("0. 書き出しの表（見せた曲.csv）で、同じ被験者・同じ課題の中で同じ曲が2回以上提示された数")
    for 名, 表 in (("実験1", E1表), ("実験2", E2表)):
        c: Counter = Counter()
        with open(表 / "見せた曲.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                c[(r["participant_id"], r["task"], r["song_id"])] += 1
        重 = {key: v for key, v in c.items() if v > 1}
        課題別 = Counter(key[1] for key in 重)
        print(f"{名}：表の行 {sum(c.values())}、重なり {sum(v - 1 for v in 重.values())}曲"
              f"（課題ごと：{dict(課題別) or 'なし'}）")
    print("分析に用いる被験者・課題1・課題2だけに絞ったときの重なりは、下の1節で数える。")


# ---------------------------------------------------------------- 1. 同じ曲は1回
def 同じ曲は1回() -> None:
    見出し("1. ジャンルの割合：いままで（同じ曲も数える）と、同じ曲は1回（被験者ごと・課題ごと）")
    一覧 = pd.read_csv(HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id")
    J = {s: Z.語(g) for s, g in zip(一覧.id, 一覧.genres)}

    # 実験1（5.2.5節(3)・5.2.6節・5.2.7節の数）
    d = C.用意()
    B, g = d["B"], d["組"]
    逆 = {i: s for s, i in B["番号"].items()}
    ws = [J.get(逆[i], []) for i in range(len(逆))]
    延べ = int(g.番号たち.apply(len).sum())
    異 = int(g.番号たち.apply(lambda j: len(set(j))).sum())
    print(f"\n実験1（54人、課題1・2の108組）：延べ {延べ}曲、同じ曲を1回にすると {異}曲（差 {延べ - 異}曲）")

    def 割(df, n, 数え方):
        j = np.concatenate([np.asarray(x if 数え方 == "延べ" else 一回(x)) for x in df.番号たち])
        return float(np.mean([Z.含む(n)(ws[i]) for i in j]))

    無 = g[g.メモリ == "なし"]
    t2 = g[g.task == "task2"]
    行 = []
    for 札, q in [("メモリなし80組", 無), ("カフェA", 無[無.カフェ == "A"]), ("カフェB", 無[無.カフェ == "B"]),
                 ("課題2 メモリなし26人", t2[t2.群 == "なし"]), ("課題2 M11", t2[t2.群 == "M11"]),
                 ("課題2 M08（実験1）", t2[t2.群 == "M08"])]:
        for n in ["jazz", "folk", "bossa nova", "classical", "ambient", "rap／hip hop", "lo-fi"]:
            a, b = 割(q, n, "延べ"), 割(q, n, "1回")
            行.append({"群": 札, "ジャンル名": n, "同じ曲も数える": round(a * 100, 1), "同じ曲は1回": round(b * 100, 1)})
    T1 = pd.DataFrame(行)
    print("割合（%）")
    print(T1.to_string(index=False))
    print(f"違いのある行：{int((T1.同じ曲も数える != T1.同じ曲は1回).sum())}")

    # 実験2（5.3.5節の数。一人ずつの割合の平均）
    S, _ = E2.人と曲(E1表, E2表)
    S = S[S.群.isin(["実験1 メモリなし", "実験2 M08"])]
    延べ2 = int(S.回ごと.apply(lambda r: sum(len(x) for x in r)).sum())
    異2 = int(S.見せた.apply(len).sum())
    print(f"\n実験2の比べ（M08 13人＋メモリなし26人、課題1・2の78組）：延べ {延べ2}曲、同じ曲を1回にすると {異2}曲（差 {延べ2 - 異2}曲）")
    SG = E.Songs()
    行 = []
    for 課 in ["task2", "task1"]:
        Q = S[S.task == 課]
        for n, f in [("ラップ（予想1）", lambda s: s in SG.tgt["ラップ"]),
                     ("クラシック・ヴァイオリン（予想2）", lambda s: s in SG.tgt["クラシック・ヴァイオリン"]),
                     ("jazz", lambda s: Z.含む("jazz")(J.get(s, [])))]:
            for 数え方 in ["同じ曲も数える", "同じ曲は1回"]:
                v = {gr: np.array([np.mean([f(s) for s in (
                    [s for x in r.回ごと for s in x] if 数え方 == "同じ曲も数える" else r.見せた)])
                    for r in Q[Q.群 == gr].itertuples()]) for gr in ["実験2 M08", "実験1 メモリなし"]}
                a, b = v["実験2 M08"], v["実験1 メモリなし"]
                行.append({"課題": 課, "ジャンル": n, "数え方": 数え方, "M08": round(a.mean(), 3),
                          "メモリなし": round(b.mean(), 3),
                          "Welch p": round(stats.ttest_ind(a, b, equal_var=False).pvalue, 3),
                          "U検定 p": round(stats.mannwhitneyu(a, b).pvalue, 3)})
    print(pd.DataFrame(行).to_string(index=False))
    print("（ラップ・クラシック・ヴァイオリンは書き留めた計画の決まり＝実験2_途中の分析.py の is_target。"
          "ここでは曲の一覧にある曲すべてで割るので、地図の上の曲だけで割る実験2_仮説2の図の数と小数3桁目が違うことがある。"
          "比べたいのは2つの数え方の違いだけ）")


# ---------------------------------------------------------------- 2. 観察(5)の起点
def 起点をそろえる() -> None:
    見出し("2. 課題2の、AIが提示した曲の重心 → 被験者が最後に選んだ8曲の重心（主成分分析の地図）")
    d = C.用意()
    B = d["B"]
    Y, 番 = B["Y"], B["番号"]

    def 重心(ids) -> np.ndarray | None:
        j = [番[s] for s in ids if s in 番]
        return Y[j].mean(0) if j else None

    # 確かめ：実験1のメモリなし80組（5.2.5節(5)の数）
    import 実験1_仮説_結論の図 as R
    t4 = R.二つの重心(R.用意(), "最後の8曲")
    D = t4[["終_1", "終_2"]].to_numpy() - t4[["はじめ_1", "はじめ_2"]].to_numpy()
    print(f"確かめ（実験1 メモリなし {len(D)}組、起点＝最初の2ターンの10曲）：第1軸 {D[:, 0].mean():+.2f}"
          f"（左へ {int((D[:, 0] < 0).sum())}組）、第2軸 {D[:, 1].mean():+.2f}（下へ {int((D[:, 1] < 0).sum())}組）")
    for cf in "AB":
        h = D[(t4.カフェ == cf).to_numpy()]
        print(f"  カフェ{cf}（{len(h)}組）：第2軸 {h[:, 1].mean():+.2f}")

    S, _ = E2.人と曲(E1表, E2表)
    S = S[(S.task == "task2") & S.群.isin(["実験2 M08", "実験1 メモリなし"])]
    行 = []
    for r in S.itertuples():
        終 = 重心(r.最後)
        if 終 is None:
            continue
        for 起点名, ids in [("提示した曲すべて", [s for x in r.回ごと for s in x]),
                           ("最初の2ターンの10曲", [s for x in r.回ごと[:2] for s in x])]:
            a = 重心(ids)
            行.append({"participant_id": r.participant_id, "群": r.群, "カフェ": r.カフェ, "起点": 起点名,
                      "起点の曲数": len([s for s in ids if s in 番]),
                      "第1軸": 終[0] - a[0], "第2軸": 終[1] - a[1]})
    T = pd.DataFrame(行)
    print("\n課題2（M08 は実験2の13人、メモリなしは実験1の26人）")
    for 起点名 in ["提示した曲すべて", "最初の2ターンの10曲"]:
        print(f"\n起点＝{起点名}")
        for gr in ["実験2 M08", "実験1 メモリなし"]:
            for cf in ["A", "B", "両方"]:
                x = T[(T.起点 == 起点名) & (T.群 == gr) & ((T.カフェ == cf) if cf != "両方" else True)]
                print(f"  {gr} カフェ{cf}：{len(x)}人、下へ移動 {int((x.第2軸 < 0).sum())}人、"
                      f"左へ移動 {int((x.第1軸 < 0).sum())}人、平均 第1軸 {x.第1軸.mean():+.2f}・第2軸 {x.第2軸.mean():+.2f}"
                      + (f"（起点の曲数 {x.起点の曲数.min()}〜{x.起点の曲数.max()}）" if 起点名 != "提示した曲すべて" else ""))
    # 起点を替えて「下へ」が変わった人
    w = T.pivot_table(index=["participant_id", "群", "カフェ"], columns="起点", values="第2軸").reset_index()
    変 = w[(w["提示した曲すべて"] < 0) != (w["最初の2ターンの10曲"] < 0)]
    print(f"\n起点を替えて、下へ移動したかどうかが変わった人：{len(変)}人"
          + ("" if 変.empty else "（" + "、".join(f"{r.群} カフェ{r.カフェ}" for r in 変.itertuples()) + "）"))


if __name__ == "__main__":
    重なりの数()
    同じ曲は1回()
    起点をそろえる()
