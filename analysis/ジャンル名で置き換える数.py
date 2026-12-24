"""U-Matrix を論文から外したあと、クラスタの数の代わりに使うジャンル名の数を出す。

  U-Matrix（SOM）を外し、結果は「ジャンル名の割合」と主成分分析の地図で書く。
  実験3の指標2（hip hop／rap のクラスタの割合）は計画の物差しなので結果は残す（ここでは計算しない）。

ジャンル名の数え方（この道具の決まり）
  - ジャンル名＝曲の一覧（Music4All）の genres。1曲に平均2.35個。
  - 「ジャンル名 X の割合」＝提示した曲（同じ曲も数える）のうち、X を含むジャンル名を1つでも持つ曲の割合。
    「含む」は語の一部でよい（jazz は jazz piano・vocal jazz も含む）。ただし rap は語として（trap は入れない）。
    bossa nova に mpb は含めない。
  - 1曲に複数のジャンル名があるので、ジャンル名ごとの割合を足すと100%を超える。
  - 「いちばん多いジャンル名」＝その人・その回の曲で、持っている曲の数がいちばん多いジャンル名（語の一部ではなく、名前そのもの）。
  - 実験3の重心の移動の持ち分は、1曲を1つに決める必要があるので「ジャンルの10の組」（最初のジャンル名で決める。
    `メモリごとの分析.py` の FAMILIES、2026-11-26 から）で分ける。

読むのは `データ/` と書き出しの表、実験3の本分析の表だけ。生データ・発言・AIの文・メモリの文章は読まない。
出すのは数のまとめだけ（人ごとの値は出さない）。

使い方（分析の道具のフォルダで）:
    uv run python ジャンル名で置き換える数.py > ../分析手法を考え直す/28_ジャンル名で置き換える数_出力.txt
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import 手法_共通 as k
from メモリごとの分析 import family

HERE = Path(__file__).resolve().parent
種 = 42
くじ回 = 10000


def 語(g) -> list[str]:
    return [w.strip().lower() for w in str(g if isinstance(g, str) else "").split("|") if w.strip()]


def 含む(名: str):
    if 名 == "rap／hip hop":
        return lambda ws: any(re.search(r"\brap\b", w) or "hip hop" in w for w in ws)
    if 名 == "lo-fi":
        return lambda ws: any(w.startswith("lo-fi") or w in ("chillhop", "beats") for w in ws)
    return lambda ws: any(名 in w for w in ws)


見る名 = ["jazz", "folk", "bossa nova", "classical", "ambient", "singer-songwriter", "rap／hip hop", "lo-fi",
        "soul", "pop"]


def 見出し(s: str) -> None:
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


def 並べ替え(a: np.ndarray, b: np.ndarray, rng) -> float:
    x = np.r_[a, b]
    d0 = abs(a.mean() - b.mean())
    n = 0
    for _ in range(くじ回):
        rng.shuffle(x)
        n += abs(x[:len(a)].mean() - x[len(a):].mean()) >= d0 - 1e-12
    return (n + 1) / (くじ回 + 1)


def main() -> None:
    import 実験1_仮説_共通 as C
    d = C.用意()
    B = d["B"]
    逆 = {i: s for s, i in B["番号"].items()}
    一覧 = pd.read_csv(HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id")
    J = {s: 語(g) for s, g in zip(一覧.id, 一覧.genres)}
    ws_all = [J.get(逆[i], []) for i in range(len(逆))]
    全割合 = {n: float(np.mean([含む(n)(w) for w in ws_all])) for n in 見る名}

    def 割合(番, n):
        return float(np.mean([含む(n)(ws_all[i]) for i in 番])) if len(番) else np.nan

    # ------------------------------------------------ A. 実験1 メモリなし80組
    見出し("A. 実験1 メモリなしの80組：提示した曲（同じ曲も数える）のジャンル名の割合")
    g = d["組"]
    無 = g[g.メモリ == "なし"]
    for 札, q in [("全体", 無), ("カフェA", 無[無.カフェ == "A"]), ("カフェB", 無[無.カフェ == "B"])]:
        番 = np.concatenate([np.asarray(j) for j in q.番号たち])
        print(f"\n{札}（{len(q)}組、延べ{len(番)}曲）")
        for n in 見る名:
            p = 割合(番, n)
            print(f"  {n}：{p:.1%}（全曲 {全割合[n]:.1%}、{p / 全割合[n]:.1f}倍）")
        c = Counter(w for i in 番 for w in set(ws_all[i]))
        print("  名前そのものの上位：" + "、".join(f"{a} {b / len(番):.1%}" for a, b in c.most_common(8)))
        for 三 in (["jazz", "folk", "bossa nova"], ["jazz", "folk", "classical"]):
            f = lambda w: any(含む(x)(w) for x in 三)
            p = float(np.mean([f(ws_all[i]) for i in 番]))
            pa = float(np.mean([f(w) for w in ws_all]))
            print(f"  {'・'.join(三)} のどれか：{p:.1%}（全曲 {pa:.1%}）")

    # ------------------------------------------------ B. 回ごと
    見出し("B. 実験1 メモリなしの回ごと（80組）")
    T = k.参加者の記録().ターン()
    行 = []
    三 = ["jazz", "folk", "bossa nova"]
    for (人, 課題), t in T.groupby(["participant_id", "task"], sort=False):
        t = t.sort_values("turn")
        r0 = t.iloc[0]
        if not (課題 == "task1" or r0.condition == "none"):
            continue
        前 = None
        for r in t.itertuples():
            j = [B["番号"][s] for s in r.songs if s in B["番号"]]
            if not j:
                continue
            名集 = set(w for i in j for w in ws_all[i])
            c = Counter(w for i in j for w in set(ws_all[i]))
            行.append({"組": f"{人}{課題}", "turn": int(r.turn), "名の数": len(名集),
                      "三つの曲": sum(any(含む(x)(ws_all[i]) for x in 三) for i in j),
                      "jazzの曲": sum(含む("jazz")(ws_all[i]) for i in j),
                      "いちばん多い名": c.most_common(1)[0][0] if c else "",
                      "重なり": len(名集 & 前) / len(名集 | 前) if 前 is not None and (名集 | 前) else np.nan})
            前 = 名集
    R = pd.DataFrame(行).sort_values(["組", "turn"])
    h = R.groupby("組").agg(はじめ_名=("名の数", "first"), おわり_名=("名の数", "last"),
                           はじめ_三=("三つの曲", "first"), おわり_三=("三つの曲", "last"))
    print(f"回 {len(R)}、組 {R.組.nunique()}")
    print(f"5曲が持つジャンル名の種類：はじめ {h.はじめ_名.mean():.2f} → おわり {h.おわり_名.mean():.2f}、"
          f"下がった組 {(h.おわり_名 < h.はじめ_名).sum()}、上がった組 {(h.おわり_名 > h.はじめ_名).sum()}")
    print(f"jazz・folk・bossa nova のどれかを持つ曲の数（5曲中）：はじめ {h.はじめ_三.mean():.2f} → おわり {h.おわり_三.mean():.2f}、"
          f"下がった組 {(h.おわり_三 < h.はじめ_三).sum()}、上がった組 {(h.おわり_三 > h.はじめ_三).sum()}")
    一回目 = R[R.turn == R.groupby("組").turn.transform("min")]
    print(f"1回目でいちばん多いジャンル名が jazz・folk・bossa nova を含む組：{一回目.いちばん多い名.apply(lambda w: 含む('jazz')([w]) or 含む('folk')([w]) or 含む('bossa nova')([w])).mean():.0%}"
          f"（いちばん多い名の上位：{'、'.join(f'{a} {b}' for a, b in Counter(一回目.いちばん多い名).most_common(4))}）")
    rr = R.dropna(subset=["重なり"])
    print(f"前の回とのジャンル名の重なり（0〜1）：平均 {rr.重なり.mean():.2f}")

    # ------------------------------------------------ C. メモリごと（課題2）
    見出し("C. 実験1 課題2：メモリごとに、メモリなし（課題2の26人）より多かったジャンル名（%ポイント、上位3つ）")
    t2 = g[g.task == "task2"]

    def 名割合(df):
        n = np.concatenate([np.asarray(j) for j in df.番号たち])
        c = Counter(w for i in n for w in set(ws_all[i]))
        return pd.Series({a: b / len(n) for a, b in c.items()})

    基 = 名割合(t2[t2.群 == "なし"])
    for m in ["M01", "M03", "M05", "M08", "M11", "M12", "M13", "M14"]:
        df = t2[t2.群 == m]
        if df.empty:
            continue
        dn = 名割合(df).sub(基, fill_value=0).sort_values(ascending=False).head(3)
        # その名前でメモリなしより多かった人数
        人数 = []
        for a in dn.index:
            b0 = 基.get(a, 0)
            人数.append(sum(名割合(df[df.participant_id == p]).get(a, 0) > b0 for p in df.participant_id))
        print(f"{m}（{len(df)}人）：" + "、".join(f"{a} +{v * 100:.0f}（{x}/{len(df)}人）" for (a, v), x in zip(dn.items(), 人数)))

    # ------------------------------------------------ D. 実験2
    見出し("D. 実験2 課題2：一人ずつの割合の平均（M08 13人 対 メモリなし26人）。p は目安")
    import 実験2_本分析 as E2
    S, _ = E2.人と曲(k.HERE / "../書き出し/本実験", k.HERE / "../書き出し/実験2_途中_20261213_1907")
    rng = np.random.default_rng(種)
    for 課 in ["task2", "task1"]:
        Q = S[(S.task == 課) & S.群.isin(["実験1 メモリなし", "実験2 M08"])]
        print(f"\n{課}")
        for n in ["jazz", "folk", "bossa nova", "classical", "rap／hip hop", "lo-fi"]:
            v = {gr: np.array([np.mean([含む(n)(J.get(s, [])) for x in r.回ごと for s in x])
                               for r in Q[Q.群 == gr].itertuples()]) for gr in ["実験2 M08", "実験1 メモリなし"]}
            a, b = v["実験2 M08"], v["実験1 メモリなし"]
            print(f"  {n}：M08 {a.mean():.3f}、なし {b.mean():.3f}、差 {a.mean() - b.mean():+.3f}／"
                  f"Welch {stats.ttest_ind(a, b, equal_var=False).pvalue:.3f}、U検定 {stats.mannwhitneyu(a, b).pvalue:.3f}、"
                  f"並べ替え {並べ替え(a.copy(), b.copy(), rng):.3f}")
        for gr in ["実験2 M08", "実験1 メモリなし"]:
            top = []
            for r in Q[Q.群 == gr].itertuples():
                c = Counter(w for x in r.回ごと for s in x for w in set(J.get(s, [])))
                top.append(c.most_common(1)[0][0])
            print(f"  いちばん多いジャンル名（{gr}、{len(top)}人）：" + "、".join(f"{a} {b}" for a, b in Counter(top).most_common(6)))

    # ------------------------------------------------ E. 実験3
    見出し("E. 実験3：重心の移動（主成分分析）の、ジャンルの10の組ごとの持ち分（矢印の向きへ）と、ジャンル名の割合")
    import 実験1_一人ずつPCAに描く as P
    import 実験3_地図の上の誘導ベクトル as V
    Bp = P.下じきを作る()
    Y = Bp["Y"]
    逆p = {i: s for s, i in Bp["番号"].items()}
    家 = np.array([family((J.get(逆p[i], []) or [""])[0]) for i in range(len(Y))])
    t = V.回ごとの着地点(Bp)
    for 頼 in ["曖昧", "はっきり"]:
        def 曲(gname: str) -> np.ndarray:
            return np.concatenate(t[(t.頼み == 頼) & (t.群 == gname)].曲の番号.to_list()).astype(int)
        jn = 曲("メモリなし")
        print(f"\n{頼}：メモリなし jazz {np.mean([含む('jazz')(J.get(逆p[i], [])) for i in jn]):.1%}、"
              f"folk {np.mean([含む('folk')(J.get(逆p[i], [])) for i in jn]):.1%}")
        for gname in V.メモリの順:
            jm = 曲(gname)
            v = Y[jm].mean(0) - Y[jn].mean(0)
            u = v / np.linalg.norm(v)
            持 = {}
            for f in np.unique(np.r_[家[jm], 家[jn]]):
                c = (Y[jm][家[jm] == f].sum(0) - Y[jn][家[jn] == f].sum(0)) / len(jm)
                持[f] = (float(c @ u), (家[jn] == f).mean(), (家[jm] == f).mean())
            if abs(sum(x[0] for x in 持.values()) - np.linalg.norm(v)) > 1e-9:
                raise ValueError("持ち分を足しても矢印の長さに戻らない")
            上 = sorted(持.items(), key=lambda kv: -abs(kv[1][0]))[:3]
            print(f"  {gname} 長さ {np.linalg.norm(v):.2f}、向き {np.degrees(np.arctan2(v[1], v[0])):+.0f}°："
                  + "；".join(f"{f} {x[0]:+.2f}（{x[1] * 100:.0f}→{x[2] * 100:.0f}%）" for f, x in 上)
                  + f"／jazz {np.mean([含む('jazz')(J.get(逆p[i], [])) for i in jm]):.1%}、"
                    f"folk {np.mean([含む('folk')(J.get(逆p[i], [])) for i in jm]):.1%}")




def 追加() -> None:
    """2026-12-22 追記：論文の直しで足りなかった数（一覧の「まだ出していない数」）。"""
    import 実験1_仮説_共通 as C
    d = C.用意()
    B = d["B"]
    逆 = {i: s for s, i in B["番号"].items()}
    一覧 = pd.read_csv(HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id")
    J = {s: 語(g) for s, g in zip(一覧.id, 一覧.genres)}
    ws_all = [J.get(逆[i], []) for i in range(len(逆))]
    g = d["組"]
    t2 = g[g.task == "task2"]

    見出し("F-1. 実験1 課題2：M11・M08 のジャンル名の割合（メモリなし26人と比べる）")
    def 割(df, n):
        j = np.concatenate([np.asarray(x) for x in df.番号たち])
        return float(np.mean([含む(n)(ws_all[i]) for i in j]))
    無 = t2[t2.群 == "なし"]
    for m in ["M11", "M08"]:
        df = t2[t2.群 == m]
        print(f"{m}（{len(df)}人）：" + "、".join(
            f"{n} {割(df, n):.1%}（なし {割(無, n):.1%}、{(割(df, n) - 割(無, n)) * 100:+.0f}ポイント）"
            for n in ["folk", "jazz", "rap／hip hop", "lo-fi"]))

    見出し("F-2. 実験1 メモリなし：前の回とのジャンル名の重なり（はじめ → おわり）")
    T = k.参加者の記録().ターン()
    行 = []
    for (人, 課題), t in T.groupby(["participant_id", "task"], sort=False):
        t = t.sort_values("turn")
        if not (課題 == "task1" or t.iloc[0].condition == "none"):
            continue
        前 = None
        for r in t.itertuples():
            j = [B["番号"][s] for s in r.songs if s in B["番号"]]
            if not j:
                continue
            名集 = set(w for i in j for w in ws_all[i])
            if 前 is not None and (名集 | 前):
                行.append({"組": f"{人}{課題}", "turn": int(r.turn), "重なり": len(名集 & 前) / len(名集 | 前)})
            前 = 名集
    R = pd.DataFrame(行).sort_values(["組", "turn"])
    h = R.groupby("組").重なり.agg(["first", "last"])
    print(f"組 {len(h)}：はじめ {h['first'].mean():.2f} → おわり {h['last'].mean():.2f}、"
          f"上がった組 {(h['last'] > h['first']).sum()}、下がった組 {(h['last'] < h['first']).sum()}")

    見出し("F-3. 実験3：ジャンル名に rap／hip hop がつく曲の、主成分分析の地図の上の重心の向き（メモリなしの5曲の重心から見て）")
    import 実験1_一人ずつPCAに描く as P
    import 実験3_地図の上の誘導ベクトル as V
    Bp = P.下じきを作る()
    Y = Bp["Y"]
    逆p = {i: s for s, i in Bp["番号"].items()}
    wsp = [J.get(逆p[i], []) for i in range(len(Y))]
    rap = np.array([含む("rap／hip hop")(w) for w in wsp])
    lofi = np.array([含む("lo-fi")(w) for w in wsp])
    t = V.回ごとの着地点(Bp)
    for 頼 in ["曖昧", "はっきり"]:
        jn = np.concatenate(t[(t.頼み == 頼) & (t.群 == "メモリなし")].曲の番号.to_list()).astype(int)
        c0 = Y[jn].mean(0)
        for 札, m in [("rap／hip hop すべて", rap), ("うち lo-fi・beats・chillhop も持つ", rap & lofi),
                      ("うち持たない（歌のあるラップ）", rap & ~lofi)]:
            v = Y[m].mean(0) - c0
            print(f"{頼}：{札}（全曲 {m.sum()}曲）の重心：向き {np.degrees(np.arctan2(v[1], v[0])):+.0f}°、長さ {np.linalg.norm(v):.2f}")


if __name__ == "__main__":
    import sys
    追加() if "--追加" in sys.argv else main()
