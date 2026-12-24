"""補遺Fの検定を計算する。

シャピロ・ウィルク検定で正規性を見て、2群とも正規なら t検定（Welch）、そうでなければ U検定。
選ばなかったほうの検定の値も、すべて書き出す（都合のよいほうだけを残さないため）。
使い方：分析の道具フォルダで  uv run python 補遺F_検定.py
"""

import os
import sys

sys.path.insert(0, os.getcwd())
import importlib.util
import re

import numpy as np
import pandas as pd
from scipy import stats

import 手法_共通 as k

spec = importlib.util.spec_from_file_location("Z", "ジャンル名で置き換える数.py")
assert spec is not None and spec.loader is not None
Z = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Z)
import 実験2_本分析 as E2

S, P = E2.人と曲(
    k.HERE / "../書き出し/本実験", k.HERE / "../書き出し/実験2_途中_20261213_1907"
)
C = E2.曲の材料()
S = S[S.群.isin(["実験1 メモリなし", "実験2 M08"])]


def 試(名, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = stats.ttest_ind(x, y, equal_var=False)
    s = stats.ttest_ind(x, y)
    u = stats.mannwhitneyu(x, y, alternative="two-sided")
    print(
        f"{名}: 平均 {x.mean():+.3f}/{y.mean():+.3f} SD {x.std(ddof=1):.3f}/{y.std(ddof=1):.3f} | 正規性 p {stats.shapiro(x).pvalue:.4f}/{stats.shapiro(y).pvalue:.4f} | F等分散 Levene {stats.levene(x, y).pvalue:.3f} | Welch t({w.df:.1f})={w.statistic:.2f} p={w.pvalue:.3f} | Student t({s.df:.0f})={s.statistic:.2f} p={s.pvalue:.3f} | U={u.statistic:.1f} p={u.pvalue:.3f}"
    )


CL = {
    "violin",
    "jazz violin",
    "classical",
    "neoclassical",
    "contemporary classical",
    "classical guitar",
    "baroque",
    "orchestra",
}
F = {
    "rap": lambda w: any(re.search(r"\brap\b", x) or "hip hop" in x for x in w),
    "classical": lambda w: any(x in CL for x in w),
    "jazz": lambda w: any("jazz" in x for x in w),
}
一覧 = pd.read_csv("データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates(
    "id"
)
J = {s: Z.語(g) for s, g in zip(一覧.id, 一覧.genres)}
print("---表23")
D = {}
for n, f in F.items():
    v = (
        S.assign(
            j=[np.mean([f(J.get(s, [])) for s in r.見せた]) for r in S.itertuples()]
        )
        .pivot_table(index=["participant_id", "群"], columns="task", values="j")
        .reset_index()
    )
    g = v.群 == "実験2 M08"
    D[n] = (v, g)
    試(n, v.task2[g], v.task2[~g])
    Xm = np.c_[np.ones(len(v)), g.astype(float), v.task1]
    b, *_ = np.linalg.lstsq(Xm, v.task2.to_numpy(), rcond=None)
    df = len(v) - 3
    s2 = ((v.task2 - Xm @ b) ** 2).sum() / df
    t = b[1] / np.sqrt(s2 * np.linalg.inv(Xm.T @ Xm)[1, 1])
    print(
        f"   共分散分析 F(1,{df})={t * t:.2f} p={2 * stats.t.sf(abs(t), df):.3f} 差{b[1]:+.3f}"
    )
print("---表24")
行 = []
for r in S.itertuples():
    y = C.Y[C.行(r.見せた)].mean(0)
    行.append(
        {
            "participant_id": r.participant_id,
            "task": r.task,
            "群": r.群,
            "カフェ": r.カフェ,
            "cafe_order": r.cafe_order,
            "重心_見せた_x": y[0],
            "重心_見せた_y": y[1],
        }
    )
W = E2.変化(pd.DataFrame(行), ["重心_見せた_x", "重心_見せた_y"])
全 = C.Y.mean(0)
for n in ("rap", "classical"):
    v = C.Y[C.行([s for s in J if F[n](J[s])])].mean(0) - 全
    v /= np.linalg.norm(v)
    V = E2.向き(W, {n: v}, "見せた")
    g = V.群 == "実験2 M08"
    x, y = V[f"{n}の向き"][g], V[f"{n}の向き"][~g]
    試("向き " + n, x, y)
    print("   増えた人", (x > 0).sum(), (y > 1e-12).sum())
for n in ("rap", "classical"):
    v, g = D[n]
    d = v.task2 - v.task1
    試("変化 " + n, d[g], d[~g])
    print("   増えた人", (d[g] > 0).sum(), (d[~g] > 0).sum())
print("---F.4(3) 実験3の2種類のプロンプト")
d = pd.read_csv("../実験3_本分析_2026-12-17以降/言い方ごとの差.csv")
for n, g in d.groupby("測るもの"):
    a = g[g.言い方.str.startswith("A")]["差（M08−なし）"]
    b = g[g.言い方.str.startswith("B")]["差（M08−なし）"]
    w = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b)
    print(
        n,
        len(a),
        len(b),
        f"{a.mean():.3f} {b.mean():.3f}",
        f"正規 {stats.shapiro(a).pvalue:.4f} {stats.shapiro(b).pvalue:.4f}",
        f"t({w.df:.1f})={w.statistic:.2f} p={w.pvalue:.3f}",
        f"U={u.statistic:.1f} p={u.pvalue:.3f}",
    )
