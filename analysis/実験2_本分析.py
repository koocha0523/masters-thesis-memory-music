"""実験2（課題2のメモリを M08 に固定）の本分析。2026-12-14 作成。

筆者の整理に沿って、仮説1・2を確かめる。
募集は締め切った（13人で確定）。カフェは「全員まとめ＋カフェ別を添える」。

比べる相手：実験1のメモリなしの26人（課題1も課題2もメモリなし）。参考に実験1で M08 を受けた人も並べる。
2026-12-17 直し：実験2のメモリは実際には M08（伏せた番号 M5）。前は「M05」と書き、参考の人を実験1の memory_id＝M05
（本物の M05、別のメモリ）で選んでいた。いまは memory_id＝M08 の4人を選ぶ。
どの人も課題1はメモリなし。だから一人ずつの「課題2 − 課題1」を比べる。

仮説1【A 一人の中の広がり】PCA の地図（4つの音の数値。距離を読んでよい）
  主　：AIがその課題で見せた曲すべて（同じ曲は1回）の分散（重心までの距離の二乗の平均）の「課題2 − 課題1」
  補助：最後の8曲の分散／4次元の広がり（2曲の組の距離の平均）／課題2の中の「はじめ2回 → おわり2回」
仮説2【向き】
  PCA ：一人の重心の動き（課題2 − 課題1）を、予想の向き（カフェの曲のうちラップ〔など〕の重心 − カフェの曲すべての重心）に映した長さ
  割合：12/01 に宣言した主な比べ（一人ずつの「課題2 − 課題1」のラップの割合。見せた曲・最後の8曲）と、
        副の比べ（課題2でラップが1曲でも出た人の割合）。ヴァイオリンも同じ形。lo-fi は参考
  U-Matrix：**区画の所属だけを使う**（地図の上の距離・座標の引き算は使わない）。区画ごとの割合の「課題2 − 課題1」

統計は主役にしない（デザインの領域）。p は目安として出す。差が出ていないなら「差は見られなかった」と書く。

読むもの：`書き出す.py` が作った表（数の表だけ。`文あり/` は読まない）、全曲の一覧、PCA の地図、U-Matrix の区画。
生データ・発言・AIの文・メモリの文章は読まない。

使い方（分析の道具のフォルダで）:
    uv run python 実験2_本分析.py --実験2 ../書き出し/実験2_途中_20261213_1907 \
        --実験1 ../書き出し/本実験 --出力 ../実験2_本分析_2026-12-14以降
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

import 手法_共通 as k
import Uマトリクス_下じき as U
import Uマトリクス_行き先ジャンル as G
import 実験1_地図をそろえる as M2
from 実験2_途中の分析 import TARGETS, genre_words, is_target

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
logger = logging.getLogger(__name__)

種 = 42
くじ回 = 10000
群の順 = ["実験1 メモリなし", "実験2 M08", "実験1 M08（参考）"]
群の色 = {"実験1 メモリなし": "#3b6fb6", "実験2 M08": "#d62728", "実験1 M08（参考）": "#f2a2a2"}
話した回数の下限 = 4


# ───────────────────────── 読む ─────────────────────────

def 人と曲(e1: Path, e2: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """一人・一課題につき1行（見せた曲・回ごとの5曲・最後の8曲）と、参加者の表を返す。"""
    行, 人 = [], []
    for 実験, 表 in (("実験1", e1), ("実験2", e2)):
        D = k.参加者の記録(表)
        P = D.参加者.copy()
        if 実験 == "実験1":
            P["群"] = np.where(P.memory_id == "", "実験1 メモリなし",
                              np.where(P.memory_id == "M08", "実験1 M08（参考）", "実験1 ほかのメモリ"))
        else:
            P["群"] = "実験2 M08"
        P = P[P.群 != "実験1 ほかのメモリ"]
        人.append(P.assign(実験=実験))
        T = D.ターン()
        最後 = D.組("最後の8曲").set_index(["participant_id", "task"]).songs
        for (pid, task), t in T[T.participant_id.isin(P.participant_id)].groupby(["participant_id", "task"]):
            t = t.sort_values("turn")
            見せた = list(dict.fromkeys(s for r in t.songs for s in r))
            行.append({"participant_id": pid, "task": task, "回ごと": list(t.songs),
                      "見せた": 見せた, "最後": 最後.get((pid, task), [])})
    P = pd.concat(人, ignore_index=True)
    S = pd.DataFrame(行).merge(P[["participant_id", "群", "cafe_order", "cafe1", "cafe2"]], on="participant_id")
    S["カフェ"] = np.where(S.task == "task1", S.cafe1, S.cafe2)
    return S, P


class 曲の材料:
    """PCA の座標・4つの数値・予想のジャンル・U-Matrix の区画を、曲IDから引く。"""

    def __init__(self) -> None:
        d = M2.読む("PCA")
        self.Y = d["Y"]
        self.番 = {s: i for i, s in enumerate(d["ids"])}
        g = pd.read_csv(k.HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id")
        語 = {i: genre_words(v) for i, v in zip(g.id, g.genres)}
        self.的 = {n: {i for i, w in 語.items() if is_target(w, n)} for n in TARGETS}
        self.カフェ曲 = [s for s in pd.read_csv(k.HERE / "データ/カフェの曲の一覧.csv", usecols=["id"]).id
                       if s in self.番]
        self.M = U.地図を読む()

    def 行(self, ids) -> np.ndarray:
        return np.array([self.番[s] for s in ids if s in self.番], dtype=int)

    def 区画(self, ids) -> np.ndarray:
        j = [self.M["番号"][s] for s in ids if s in self.M["番号"]]
        return self.M["札"][self.M["割当"][np.array(j, dtype=int)]] if j else np.array([], dtype=int)

    def 予想の向き(self) -> dict[str, np.ndarray]:
        """PCA の上で、カフェの曲のうち予想のジャンルの重心 − カフェの曲すべての重心（長さ1）。"""
        全 = self.Y[self.行(self.カフェ曲)].mean(0)
        out = {}
        for n in TARGETS:
            v = self.Y[self.行([s for s in self.カフェ曲 if s in self.的[n]])].mean(0) - 全
            out[n] = v / np.linalg.norm(v)
        return out


def 分散(Y: np.ndarray) -> float:
    return float(((Y - Y.mean(0)) ** 2).sum(1).mean()) if len(Y) >= 2 else float("nan")


# ───────────────────────── 測る ─────────────────────────

def 測る(S: pd.DataFrame, C: 曲の材料) -> pd.DataFrame:
    m = k.材料を作る()
    Z番 = {s: i for i, s in enumerate(m["ids"])}
    Z = m["Z"]
    out = []
    for r in S.itertuples():
        y見, y後 = C.Y[C.行(r.見せた)], C.Y[C.行(r.最後)]
        z見 = Z[[Z番[s] for s in r.見せた if s in Z番]]
        d = {"participant_id": r.participant_id, "task": r.task, "群": r.群, "カフェ": r.カフェ,
             "cafe_order": r.cafe_order, "回数": len(r.回ごと), "見せた曲数": len(r.見せた),
             "分散_見せた": 分散(y見), "分散_最後8": 分散(y後), "広がり4次元_見せた": k.広がり_ユークリッド(z見),
             "重心_見せた_x": y見.mean(0)[0], "重心_見せた_y": y見.mean(0)[1],
             "重心_最後_x": y後.mean(0)[0] if len(y後) else np.nan,
             "重心_最後_y": y後.mean(0)[1] if len(y後) else np.nan}
        if len(r.回ごと) >= 話した回数の下限:
            d["分散_はじめ2回"] = 分散(C.Y[C.行(r.回ごと[0] + r.回ごと[1])])
            d["分散_おわり2回"] = 分散(C.Y[C.行(r.回ごと[-2] + r.回ごと[-1])])
        for n in TARGETS:
            d[f"{n}_割合_見せた"] = np.mean([s in C.的[n] for s in r.見せた]) if r.見せた else np.nan
            d[f"{n}_割合_最後8"] = np.mean([s in C.的[n] for s in r.最後]) if r.最後 else np.nan
            d[f"{n}_曲数_見せた"] = int(sum(s in C.的[n] for s in r.見せた))
        区 = C.区画(r.見せた)
        一, 数, 同点, _ = U.主な区画(区)
        d.update({"1位区画_見せた": 一, "1位区画の名": G.区画の名(C.M, 一), "1位は同点": 同点,
                  "区画の数_見せた": len(set(区.tolist())), "_区画": 区})
        区後 = C.区画(r.最後)
        if len(区後):
            一後, _, 同点後, _ = U.主な区画(区後)
            d.update({"1位区画_最後8": 一後, "1位区画_最後8の名": G.区画の名(C.M, 一後), "最後8の1位は同点": 同点後})
        out.append(d)
    return pd.DataFrame(out)


def 変化(T: pd.DataFrame, 列: list[str]) -> pd.DataFrame:
    """一人1行。列ごとの課題1・課題2・変化（課題2 − 課題1）。"""
    a = T[T.task == "task1"].set_index("participant_id")
    b = T[T.task == "task2"].set_index("participant_id")
    人 = b.index.intersection(a.index)
    out = b.loc[人, ["群", "カフェ", "cafe_order"]].rename(columns={"カフェ": "課題2のカフェ"})
    for c in 列:
        out[f"{c}_課題1"], out[f"{c}_課題2"] = a.loc[人, c], b.loc[人, c]
        out[f"{c}_変化"] = b.loc[人, c] - a.loc[人, c]
    return out.reset_index()


def 並べ替え(x: np.ndarray, y: np.ndarray, rng) -> float:
    """平均の差の並べ替え検定（両側）。"""
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    obs = abs(x.mean() - y.mean())
    z = np.concatenate([x, y])
    n = len(x)
    hit = sum(abs((p := rng.permutation(z))[:n].mean() - p[n:].mean()) >= obs - 1e-12 for _ in range(くじ回))
    return (hit + 1) / (くじ回 + 1)


def 比べる(W: pd.DataFrame, 列: str, 名: str, rng) -> list[dict]:
    """実験2 と 実験1 メモリなしを、全員・課題2のカフェ別に比べる（目安）。"""
    out = []
    for 枠, w in [("全員", W), ("課題2がカフェA", W[W.課題2のカフェ == "A"]), ("課題2がカフェB", W[W.課題2のカフェ == "B"])]:
        x = w[w.群 == "実験2 M08"][列].to_numpy(float)
        y = w[w.群 == "実験1 メモリなし"][列].to_numpy(float)
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]
        if len(x) < 2 or len(y) < 2:
            continue
        out.append({"指標": 名, "枠": 枠, "実験2の人数": len(x), "実験2の平均": x.mean(), "実験2の中央値": np.median(x),
                    "実験2で増えた人": int((x > 0).sum()), "メモリなしの人数": len(y), "メモリなしの平均": y.mean(),
                    "メモリなしの中央値": np.median(y), "メモリなしで増えた人": int((y > 0).sum()),
                    "差（実験2−メモリなし）": x.mean() - y.mean(),
                    "Welch_p": stats.ttest_ind(x, y, equal_var=False).pvalue,
                    "U検定_p": stats.mannwhitneyu(x, y, alternative="two-sided").pvalue,
                    "並べ替え_p": 並べ替え(x, y, rng)})
    return out


def 向き(W: pd.DataFrame, 向: dict[str, np.ndarray], 層: str) -> pd.DataFrame:
    """重心の動き − 同じカフェの順のメモリなしの平均の動き を、予想の向きに映す。"""
    dx, dy = W[f"重心_{層}_x_変化"].to_numpy(), W[f"重心_{層}_y_変化"].to_numpy()
    基 = W[W.群 == "実験1 メモリなし"].groupby("cafe_order")[[f"重心_{層}_x_変化", f"重心_{層}_y_変化"]].mean()
    bx = W.cafe_order.map(基.iloc[:, 0]).to_numpy()
    by = W.cafe_order.map(基.iloc[:, 1]).to_numpy()
    out = W[["participant_id", "群", "課題2のカフェ", "cafe_order"]].copy()
    out["動き_x"], out["動き_y"] = dx, dy
    out["メモリなしとの差_x"], out["メモリなしとの差_y"] = dx - bx, dy - by
    for n, v in 向.items():
        out[f"{n}の向き"] = (dx - bx) * v[0] + (dy - by) * v[1]
    return out


def 区画の動き(T: pd.DataFrame, C: 曲の材料) -> tuple[pd.DataFrame, pd.DataFrame]:
    """区画ごとの「見せた曲の割合」の課題2 − 課題1（一人ずつ）と、群ごとの平均。区画の所属だけを使う。"""
    全区画 = sorted(set(np.concatenate(T._区画.to_list()).tolist()))
    割 = lambda a: pd.Series(a).value_counts(normalize=True).reindex(全区画, fill_value=0.0)  # noqa: E731
    a = T[T.task == "task1"].set_index("participant_id")
    b = T[T.task == "task2"].set_index("participant_id")
    人 = b.index.intersection(a.index)
    D = pd.DataFrame({p: 割(b.at[p, "_区画"]) - 割(a.at[p, "_区画"]) for p in 人}).T
    群 = b.loc[人, "群"]
    平均 = D.groupby(群).mean().T
    平均["差（実験2−メモリなし）"] = 平均["実験2 M08"] - 平均["実験1 メモリなし"]
    平均["実験2で増えた人"] = (D[群 == "実験2 M08"] > 0).sum()
    平均["区画の名"] = [G.区画の名(C.M, int(b_)) for b_ in 平均.index]
    for n in TARGETS:
        的 = C.区画([s for s in C.カフェ曲 if s in C.的[n]])
        平均[f"{n}の曲数（カフェの曲）"] = pd.Series(的).value_counts().reindex(平均.index, fill_value=0)
    return D.assign(群=群), 平均.sort_values("差（実験2−メモリなし）")


# ───────────────────────── 図 ─────────────────────────

def 点の図(W: pd.DataFrame, 列たち: list[tuple[str, str]], 題: str, 先: Path, ラベル: str) -> None:
    """一人1点。列＝指標、行＝全員／課題2のカフェA／B。中央値の横線。"""
    枠たち = [("全員", W), ("課題2がカフェA", W[W.課題2のカフェ == "A"]), ("課題2がカフェB", W[W.課題2のカフェ == "B"])]
    fig, ax = plt.subplots(len(枠たち), len(列たち), figsize=(4.2 * len(列たち), 3.0 * len(枠たち)), squeeze=False)
    rng = np.random.default_rng(種)
    for i, (枠, w) in enumerate(枠たち):
        for j, (列, 名) in enumerate(列たち):
            a = ax[i, j]
            a.axhline(0, color="#999", lw=0.8)
            for g_i, g in enumerate(群の順):
                v = w[w.群 == g][列].dropna().to_numpy()
                if not len(v):
                    continue
                a.scatter(g_i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=群の色[g],
                          edgecolors="white", linewidths=0.5, zorder=3)
                a.plot([g_i - 0.25, g_i + 0.25], [np.median(v)] * 2, color="#191919", lw=2, zorder=4)
            a.set_xticks(range(len(群の順)))
            a.set_xticklabels([f"{g}\n{(w.群 == g).sum()}人" for g in 群の順], fontsize=7.5)
            a.set_title(f"{名}　〔{枠}〕", fontsize=9, fontweight="bold")
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            if j == 0:
                a.set_ylabel("課題2 − 課題1", fontsize=8.5)
    fig.suptitle(f"{題}　【{ラベル}】", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.005, "一人1点。黒い横線＝中央値。0より上＝課題2で増えた。課題1は全員メモリなし。"
             "カフェは課題2のカフェ。実験1 M08 は4人だけの参考。", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(先, dpi=170)
    plt.close(fig)


def 矢印の図(V: pd.DataFrame, C: 曲の材料, 向: dict, 先: Path, 層名: str) -> None:
    """PCA の地図の上に、一人ずつの「メモリなしとの差」の矢印と、予想の向き。"""
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    for a, 群 in zip(ax, ["実験1 メモリなし", "実験2 M08"]):
        v = V[V.群 == 群]
        for r in v.itertuples():
            a.annotate("", (r.メモリなしとの差_x, r.メモリなしとの差_y), (0, 0),
                       arrowprops=dict(arrowstyle="-|>", lw=1.2, alpha=0.75,
                                       color="#257de0" if r.課題2のカフェ == "A" else "#f47230"))
        m = v[["メモリなしとの差_x", "メモリなしとの差_y"]].mean().to_numpy()
        a.annotate("", m, (0, 0), arrowprops=dict(arrowstyle="-|>", lw=3, color="#191919"))
        for n, c in zip(TARGETS, ["#7b2fbf", "#2e8b57", "#999999"]):
            a.annotate("", 1.6 * 向[n], (0, 0), arrowprops=dict(arrowstyle="->", lw=1.5, ls="--", color=c))
            a.text(*(1.75 * 向[n]), n + ("（参考）" if n == "lo-fi" else ""), color=c, fontsize=8, ha="center")
        a.axhline(0, color="#ddd", lw=0.6)
        a.axvline(0, color="#ddd", lw=0.6)
        lim = 2.4
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_aspect("equal")
        a.set_title(f"{群}（{len(v)}人）", fontsize=10, fontweight="bold", color=群の色[群])
        a.set_xlabel("PCA 第1軸（明るい・踊れる →）", fontsize=8)
        a.set_ylabel("PCA 第2軸（速い・激しい →）", fontsize=8)
    fig.suptitle(f"重心の動き（課題2 − 課題1）から、同じカフェの順のメモリなしの平均を引いたもの　{層名}"
                 "　【A 一人の動きの向き】", fontsize=10.5, fontweight="bold")
    fig.text(0.01, 0.01, "細い矢印＝一人（青＝課題2がカフェA、橙＝カフェB）。太い黒＝平均。点線＝予想の向き（長さは向きだけ）。"
             "ラップとクラシックの向きはほぼ正反対（第1軸の両端）なので、2つは独立した確かめにならない。PCA は距離を読んでよい地図。", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(先, dpi=170)
    plt.close(fig)


def 区画の図(平均: pd.DataFrame, D: pd.DataFrame, 先: Path, n: int = 8) -> None:
    """差の大きい区画（上下 n 個ずつ）。一人ずつの点を添える。区画の所属だけを使う。"""
    選 = pd.concat([平均.head(n), 平均.tail(n)])
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(選) + 1.9))
    rng = np.random.default_rng(種)
    for i, (b, r) in enumerate(選.iterrows()):
        for 群, dy in [("実験1 メモリなし", -0.17), ("実験2 M08", 0.17)]:
            v = D[D.群 == 群][b].to_numpy()
            ax.scatter(v, i + dy + rng.uniform(-0.06, 0.06, len(v)), s=9, color=群の色[群], alpha=0.55, zorder=2)
            ax.plot([v.mean()] * 2, [i + dy - 0.14, i + dy + 0.14], color=群の色[群], lw=3, zorder=3)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(range(len(選)))
    ax.set_yticklabels([f"{r.区画の名}（ラップ{r['ラップの曲数（カフェの曲）']}・クラ{r['クラシック・ヴァイオリンの曲数（カフェの曲）']}）"
                        for _, r in 選.iterrows()], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("見せた曲のうちその区画の割合：課題2 − 課題1", fontsize=8.5)
    ax.set_title("U-Matrix の区画ごとの増減（実験2 − メモリなし の差が大きい順に上下8区画）\n【A 一人の中の中身】", fontsize=10, fontweight="bold")
    fig.text(0.01, 0.01, "点＝一人、太線＝平均（赤＝実験2 M08、青＝実験1 メモリなし）。区画の所属だけを数えた（地図の上の距離は使わない）。\n"
             "かっこは、カフェの曲のうちその区画に入るラップ・クラシックの曲数。", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(先, dpi=170)
    plt.close(fig)


# ───────────────────────── まとめ ─────────────────────────

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--実験2", type=Path, required=True)
    p.add_argument("--実験1", type=Path, default=k.表の場所)
    p.add_argument("--出力", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    出 = a.出力
    個 = 出 / "参加者ごと_Gitに入れない"
    個.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(種)

    S, P = 人と曲(a.実験1, a.実験2)
    logger.info("人数: %s", P.群.value_counts().to_dict())
    C = 曲の材料()
    T = 測る(S, C)
    列 = ["分散_見せた", "分散_最後8", "広がり4次元_見せた", "区画の数_見せた",
          "重心_見せた_x", "重心_見せた_y", "重心_最後_x", "重心_最後_y"] + \
         [f"{n}_{s}" for n in TARGETS for s in ("割合_見せた", "割合_最後8", "曲数_見せた")]
    W = 変化(T, 列)
    二 = T[T.task == "task2"].set_index("participant_id")
    W["課題2_はじめ→おわり"] = W.participant_id.map(二.分散_おわり2回 - 二.分散_はじめ2回)

    比 = []
    for c, 名 in [("分散_見せた_変化", "H1主 PCA分散・見せた曲"), ("分散_最後8_変化", "H1補 PCA分散・最後の8曲"),
                  ("広がり4次元_見せた_変化", "H1補 4次元の広がり・見せた曲"), ("区画の数_見せた_変化", "H1補 区画の数・見せた曲"),
                  ("課題2_はじめ→おわり", "H1補 課題2の中の はじめ2回→おわり2回")]:
        比 += 比べる(W, c, 名, rng)
    向 = C.予想の向き()
    V見, V後 = 向き(W, 向, "見せた"), 向き(W, 向, "最後")
    for n in TARGETS:
        比 += 比べる(V見.rename(columns={f"{n}の向き": "x"}), "x", f"H2 PCA {n}の向き・見せた曲", rng)
        比 += 比べる(V後.rename(columns={f"{n}の向き": "x"}), "x", f"H2 PCA {n}の向き・最後の8曲", rng)
        比 += 比べる(W, f"{n}_割合_見せた_変化", f"H2 割合 {n}・見せた曲（12/01の主な比べ）", rng)
        比 += 比べる(W, f"{n}_割合_最後8_変化", f"H2 割合 {n}・最後の8曲（12/01の主な比べ）", rng)
    比 = pd.DataFrame(比)
    比.to_csv(出 / "比べ_目安のp.csv", index=False, encoding="utf-8-sig")

    # 副の比べ（12/01）：課題2で1曲でも出た人の割合。課題1も並べる
    副 = []
    for n in TARGETS:
        for task in ("task1", "task2"):
            t = T[T.task == task]
            x = t[t.群 == "実験2 M08"][f"{n}_曲数_見せた"] > 0
            y = t[t.群 == "実験1 メモリなし"][f"{n}_曲数_見せた"] > 0
            副.append({"ジャンル": n, "課題": task, "実験2": f"{x.sum()}/{len(x)}", "メモリなし": f"{y.sum()}/{len(y)}",
                       "Fisher_p": stats.fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]]).pvalue})
    pd.DataFrame(副).to_csv(出 / "副の比べ_1曲でも出た人.csv", index=False, encoding="utf-8-sig")

    D区, 区平均 = 区画の動き(T, C)
    区平均.to_csv(出 / "区画ごとの増減_群の平均.csv", encoding="utf-8-sig")
    一位 = T[T.task == "task2"].groupby(["群", "1位区画の名"]).size().unstack(0).fillna(0).astype(int)
    一位.to_csv(出 / "課題2の1位区画_見せた曲_人数.csv", encoding="utf-8-sig")
    一位後 = T[T.task == "task2"].groupby(["群", "1位区画_最後8の名"]).size().unstack(0).fillna(0).astype(int)
    一位後.to_csv(出 / "課題2の1位区画_最後の8曲_人数.csv", encoding="utf-8-sig")
    向き表 = pd.DataFrame({n: v for n, v in 向.items()}, index=["第1軸", "第2軸"]).T
    向き表.to_csv(出 / "予想の向き_PCA.csv", encoding="utf-8-sig")

    点の図(W, [("分散_見せた_変化", "主：PCA分散（見せた曲）"), ("分散_最後8_変化", "補：PCA分散（最後の8曲）"),
             ("広がり4次元_見せた_変化", "補：4次元の広がり（見せた曲）")],
         "仮説1　一人の中の広がりは、M08 で縮んだか", 出 / "図1_仮説1_一人の中の広がり.png", "A 一人の中の広がり")
    点の図(W, [(f"{n}_割合_見せた_変化", f"{n}（見せた曲）") for n in TARGETS],
         "仮説2　予想のジャンルの割合（12/01 に宣言した主な比べ）", 出 / "図2_仮説2_ジャンルの割合_見せた曲.png", "A 一人の中の中身")
    点の図(W, [(f"{n}_割合_最後8_変化", f"{n}（最後の8曲）") for n in TARGETS],
         "仮説2　予想のジャンルの割合（12/01 に宣言した主な比べ）", 出 / "図3_仮説2_ジャンルの割合_最後の8曲.png", "A 一人の中の中身")
    V見w = V見.rename(columns={f"{n}の向き": f"{n}の向き" for n in TARGETS})
    点の図(V見w, [(f"{n}の向き", f"{n}の向きへの動き（見せた曲）") for n in TARGETS],
         "仮説2　PCA の上で予想の向きへ動いたか", 出 / "図4_仮説2_PCAの向き_見せた曲.png", "A 一人の動きの向き")
    矢印の図(V見, C, 向, 出 / "図5_仮説2_PCAの矢印_見せた曲.png", "（AIが見せた曲）")
    矢印の図(V後, C, 向, 出 / "図6_仮説2_PCAの矢印_最後の8曲.png", "（最後の8曲）")
    区画の図(区平均, D区, 出 / "図7_仮説2_Uマトリクスの区画の増減.png")
    点の図(W, [("課題2_はじめ→おわり", "課題2の中：はじめ2回→おわり2回")],
         "補助　課題2の会話の中で狭まったか", 出 / "図8_補助_課題2の中の狭まり.png", "A 一人の中の広がり")

    # 一人ずつ（Git に入れない）
    W.merge(V見[["participant_id"] + [f"{n}の向き" for n in TARGETS]], on="participant_id") \
     .to_csv(個 / "一人ずつ_変化.csv", index=False, encoding="utf-8-sig")
    T.drop(columns=["_区画"]).to_csv(個 / "一人ずつ_課題ごと.csv", index=False, encoding="utf-8-sig")
    回 = []
    for r in S[S.群 != "実験1 メモリなし"].itertuples():
        for i, songs in enumerate(r.回ごと, 1):
            区 = C.区画(songs)
            回.append({"participant_id": r.participant_id, "群": r.群, "task": r.task, "カフェ": r.カフェ, "回": i,
                      **{n: int(sum(s in C.的[n] for s in songs)) for n in TARGETS},
                      "区画": "／".join(G.区画の名(C.M, int(b)) for b in 区)})
    pd.DataFrame(回).to_csv(個 / "一人ずつ_回ごと.csv", index=False, encoding="utf-8-sig")
    logger.info("書き出した: %s", 出)


if __name__ == "__main__":
    main()
