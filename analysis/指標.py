"""探索の「広がり」と「位置の移動」を測る式（すべてここに集める。式はこのファイルの中だけで決める）。

曲は地図の上の点（長さ1にそろえた数の並び）。曲どうしの「離れ具合」は コサイン距離 = 1 − コサイン類似度。
  ・同じ向きの2曲 → 0、直角 → 1、反対の向き → 2

指標（Sは曲の集まり、例えば選んだ8曲）:
  重心 c(S)        = Sの曲の並びの平均（長さはそろえない。曲がばらけているほど短くなる）
  広がり spread(S) = Sの中のすべての2曲の組の コサイン距離 の平均
  移動 shift(S1→S2) = 重心どうしの距離 ‖c(S2) − c(S1)‖（ユークリッド距離）
  向きへの移動 proj(S1→S2, d) = (c(S2) − c(S1)) と、長さ1にした向き d との内積
                                （d の向きにどれだけ動いたか。マイナスなら反対へ）
  ねらいの語の割合 share(S, T) = Sのうち、語の集まりTのどれかを genres か tags に持つ曲の割合

⚠ 2026-12-09 の決定：**論文で使う距離は、4つの数値にユークリッド、ジャンルにジャッカードに変わりました。**
   上の コサイン距離 は 1280次元の音の地図（決定 で不採用）に合わせたものです。
   新しい分析は `spread_euclid` と `shift`（もともとユークリッド）を使います。
   古い関数（`spread`）は、前の結果を読み直すために残してあります。**新しい分析では使いません。**

手計算での確かめ：`指標の確かめ.py`
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    """長さ1にそろえる（長さ0ならそのまま）。"""
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def centroid(X: np.ndarray) -> np.ndarray:
    """重心：曲の並びの平均。X は 曲数×次元。"""
    return np.asarray(X, dtype=float).mean(axis=0)


def spread(X: np.ndarray) -> float:
    """広がり：すべての2曲の組の コサイン距離 の平均。曲が2曲未満なら nan。"""
    X = np.asarray(X, dtype=float)
    n = len(X)
    if n < 2:
        return float("nan")
    U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = U @ U.T
    iu = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - S[iu]))


def spread_euclid(X: np.ndarray) -> float:
    """広がり（ 以降の本式）：すべての2曲の組の**ユークリッド距離**の平均。曲が2曲未満なら nan。

    4つの数値（tempo・valence・energy・danceability）を全109,269曲の平均と標準偏差でそろえた空間で使う。
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    if n < 2:
        return float("nan")
    d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    return float(np.sqrt(np.maximum(d2, 0.0))[np.triu_indices(n, k=1)].mean())


def shift(X1: np.ndarray, X2: np.ndarray) -> float:
    """移動：2つの集まりの重心どうしの距離。"""
    return float(np.linalg.norm(centroid(X2) - centroid(X1)))


def projection(X1: np.ndarray, X2: np.ndarray, direction: np.ndarray) -> float:
    """向きへの移動：重心の動き（X1→X2）を、長さ1にした direction に映した長さ。"""
    return float(np.dot(centroid(X2) - centroid(X1), unit(np.asarray(direction, dtype=float))))


def share(tags_per_song: Iterable[set[str]], targets: set[str]) -> float:
    """ねらいの語の割合：曲のうち、targets のどれかを語に持つ曲の割合。曲がなければ nan。"""
    tags = list(tags_per_song)
    if not tags:
        return float("nan")
    return sum(1 for t in tags if t & targets) / len(tags)


def permutation_p(a: np.ndarray, b: np.ndarray, stat, n: int = 2000, seed: int = 20261115) -> tuple[float, float, float]:
    """並べ替え検定（2つのまとまりのラベルを無作為に入れ替えて、偶然でどれくらいの差が出るかを数える）。

    Args:
        a, b: それぞれのまとまりの行（試行）。stat(a, b) が差の大きさを返す。
    Returns:
        (実際の差, 並べ替えたときの差の平均, p値＝並べ替えで実際以上の差が出た割合)
    """
    rng = np.random.default_rng(seed)
    obs = stat(a, b)
    pool = np.concatenate([a, b])
    na = len(a)
    null = np.empty(n)
    for i in range(n):
        idx = rng.permutation(len(pool))
        null[i] = stat(pool[idx[:na]], pool[idx[na:]])
    p = (1 + np.sum(null >= obs)) / (n + 1)
    return float(obs), float(null.mean()), float(p)


def own_direction_test(P: np.ndarray, mem: np.ndarray, n_max_exact: int = 8, n_mc: int = 20000,
                       seed: int = 20261116) -> tuple[float, float, float, int]:
    """中身の効果：参加者が「自分のメモリの向き」へ、「ほかのメモリの向き」より多く動いたか。

    Args:
        P:   参加者×メモリ の表。P[i, j] は、参加者 i の課題2のずれを、メモリ j の向き（i の課題2のカフェでの向き）に映した長さ。
        mem: 参加者 i が受けたメモリの列番号（0〜k−1）。
    Returns:
        (自分の向きへの寄りの平均, ほかのメモリの向きへの寄りの平均, p値（両側）, 並べ替えの数)
    比べ方：メモリと向きの対応を入れ替える並べ替え検定。同じメモリを受けた人には、いつも同じ入れ替え先を当てる
    （メモリごとのまとまりを保つ）。メモリが n_max_exact 個以下ならすべての入れ替えを数え、多ければ n_mc 回の無作為な入れ替えで数える。
    差 = 自分 − ほか。どのメモリでも同じ向きに動く分（メモリがあること自体の効果）は、自分にもほかにも同じだけ入るので、差には残らない。
    """
    import itertools

    P = np.asarray(P, dtype=float)
    mem = np.asarray(mem, dtype=int)
    n, k = P.shape
    rows = np.arange(n)
    own = float(P[rows, mem].mean())
    other_mask = np.ones_like(P, dtype=bool)
    other_mask[rows, mem] = False
    others = float(P[other_mask].reshape(n, k - 1).mean(axis=1).mean()) if k > 1 else float("nan")
    if k < 2:
        return own, others, float("nan"), 0
    exact = k <= n_max_exact
    if exact:  # すべての入れ替え（実際の対応も1つとして入る）
        perms = np.array(list(itertools.permutations(range(k))))
    else:
        rng = np.random.default_rng(seed)
        perms = np.array([rng.permutation(k) for _ in range(n_mc)])
    null = P[rows[None, :], perms[:, mem]].mean(axis=1)
    eps = 1e-12
    n_hi, n_lo = int(np.sum(null >= own - eps)), int(np.sum(null <= own + eps))
    if not exact:  # 無作為な入れ替えでは、実際の対応を1つ足して数える
        n_hi, n_lo = n_hi + 1, n_lo + 1
    total = len(perms) + (0 if exact else 1)
    p = float(min(1.0, 2 * min(n_hi, n_lo) / total))
    return own, others, p, len(perms)


def cluster_welch_p(none_vals: np.ndarray, other_vals: np.ndarray, other_mem: np.ndarray) -> tuple[float, int]:
    """メモリごとのまとまりを入れた、条件の比べ（主な比べ方。2026-11-16）。

    他人のメモリの人を、受けたメモリごとの平均にまとめてから（1つのメモリ＝1つの値）、メモリなしの人と Welch の t 検定で比べる。
    1人ずつ独立とみなす比べ方は、同じメモリを受けた人どうしが似ることを無視するので、差を言い過ぎる
    （部分的な入れ子の設計。Bauer ほか 2008、Sterba 2017。模擬は メモリの数の検出力.py）。
    Returns: (p値（両側）, まとめたあとのメモリの数)
    """
    from scipy import stats

    none_vals = np.asarray(none_vals, dtype=float)
    other_vals = np.asarray(other_vals, dtype=float)
    other_mem = np.asarray(other_mem)
    means = np.array([other_vals[other_mem == g].mean() for g in np.unique(other_mem)])
    if len(means) < 2 or len(none_vals) < 2:
        return float("nan"), len(means)
    return float(stats.ttest_ind(means, none_vals, equal_var=False).pvalue), len(means)


def memory_means(other_vals: np.ndarray, other_mem: np.ndarray) -> np.ndarray:
    """他人のメモリの人を、受けたメモリごとの平均にまとめる。8つの平均は同じ重さで扱う。"""
    other_vals = np.asarray(other_vals, dtype=float)
    other_mem = np.asarray(other_mem)
    return np.array([other_vals[other_mem == g].mean() for g in np.unique(other_mem)])


def welch(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Welch の t 検定（両側）と、差（b − a）の 95% 信頼区間。途中の数（標準誤差、自由度）もすべて返す。

    標準誤差 se = √(var_a/n_a + var_b/n_b)、t = (平均b − 平均a)/se、
    自由度 df = se⁴ / ((var_a/n_a)²/(n_a−1) + (var_b/n_b)²/(n_b−1))（Welch–Satterthwaite）、
    95% 信頼区間 = 差 ± t分布(df) の 97.5% 点 × se。
    """
    from scipy import stats

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    out = {"n_a": len(a), "n_b": len(b), "差": float("nan"), "se": float("nan"), "t": float("nan"),
           "df": float("nan"), "p": float("nan"), "下限": float("nan"), "上限": float("nan")}
    if len(a) < 2 or len(b) < 2:
        return out
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    diff = float(b.mean() - a.mean())
    if se == 0:
        return {**out, "差": diff}
    df = float((va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)))
    t = diff / se
    q = float(stats.t.ppf(0.975, df))
    return {**out, "差": diff, "se": se, "t": t, "df": df, "p": float(2 * stats.t.sf(abs(t), df)),
            "下限": diff - q * se, "上限": diff + q * se}


def holm(ps: list[float]) -> list[float]:
    """Holm 法で調整した p（小さい順に (k−i+1) 倍し、前の値より小さくならないようにする。1 を超えたら 1）。nan はそのまま。"""
    idx = [i for i, p in enumerate(ps) if not np.isnan(p)]
    order = sorted(idx, key=lambda i: ps[i])
    k, out, run = len(order), list(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (k - rank) * ps[i]))
        out[i] = run
    return out
