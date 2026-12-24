"""実験2の仮説2（M05 は別の向き・ジャンルへ寄せるか）の2つの結果を見るための図。2026-12-15 作成。

2026-12-15：課題2だけの値の図（`実験2_仮説2の図_課題2だけ.py`）に置き換えた。
作り直すときは --出力 を別の場所にする。

    結果1：ラップもヴァイオリンも、割合の増え方に差は見られなかった。
    結果2：M05 の人は、メモリなしの AI がふだん寄っていく folk／indie folk に寄っていなかった。
           folk から離れた先は人によって違い、1つのジャンルにそろっていない。

どの図も「B 人どうしの隔たり（AIの見せた曲が、どこへ寄ったか）」の図。広がり（A）は扱わない。
群：メモリなし＝実験1のメモリなしの26人／M05＝実験2の13人。どの人も課題1はメモリなしなので、
「課題2 − 課題1」を同じ人の中で比べる。割合＝その課題でAIが見せた曲（同じ曲も数える）のうちの割合。
数は `実験2_本分析.py`（まとめ_第7章の材料.md）と同じ決め方。1位の区画は `Uマトリクス_下じき.主な区画`。
U-Matrix は区画の所属だけを使い、地図の上の距離は使わない。

使い方（分析の道具のフォルダで）
  uv run python 実験2_仮説2の図.py \
      --結合 ../書き出し/実験2_図用_実験1メモリなしと結合_20261213_1907 \
      --比べ ../実験2_本分析_2026-12-14以降/比べ_目安のp.csv \
      --出力 ../実験2_本分析_2026-12-14以降/仮説2の図 \
      --一人ずつの表 ../実験2_本分析_2026-12-14以降/参加者ごと_Gitに入れない/仮説2_M05の13人_区画ごとの増減.csv
読むのは `データ/` と書き出しの表だけ。生データ・発言・AIの文・メモリの文章は読まない。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from scipy import stats  # noqa: E402

import 手法_共通 as k  # noqa: E402
import 実験2_仮説1の図 as H  # noqa: E402
import Uマトリクス_下じき as U  # noqa: E402

B印 = "B 人どうしの隔たり（寄る先）"
群の名 = {"なし": "メモリなし（実験1の26人）", "M05": "M05（実験2の13人）"}
群の色 = {"なし": "#444444", "M05": "#d62728"}
二つ = ["ラップ", "クラシック・ヴァイオリン"]
FOLK = "folk／indie folk"
区画の色 = {FOLK: "#8c510a", "classical／contemporary classical": "#7570b3", "hip hop／rap": "#d95f02",
          "lo-fi／ambient": "#1b9e77", "bossa nova／mpb": "#e7298a", "soul／funk": "#d4a017",
          "electropop／pop rock": "#4daf4a"}
その他の色 = "#9a9a9a"


# ---------------------------------------------------------------- 用意
def 用意(結合: Path) -> dict:
    R = H.用意(結合)
    d, g = R["d"], R["g"].copy()
    Mu, 区画 = d["Mu"], d["区画"]
    nb = int(Mu["札"].max()) + 1
    名 = {b: R["C"].区画の名(Mu, b) for b in range(nb)}
    番 = {v: b for b, v in 名.items()}
    g["割合"] = g.番号たち.apply(lambda j: np.bincount(区画[j], minlength=nb) / len(j))
    g["一位"] = g.番号たち.apply(lambda j: int(U.主な区画(区画[j])[0]))
    人 = []
    for (pid, 群), x in g.groupby(["participant_id", "群"]):
        a, b = x[x.task == "task1"].iloc[0], x[x.task == "task2"].iloc[0]
        人.append({"participant_id": pid, "群": 群, "カフェ": b.カフェ, "差": b.割合 - a.割合,
                  "割合1": a.割合, "割合2": b.割合, "一位1": a.一位, "一位2": b.一位,
                  "c1": np.array([a.重心_第1軸, a.重心_第2軸]), "c2": np.array([b.重心_第1軸, b.重心_第2軸]),
                  **{f"{n}_1": a[n] for n in 二つ}, **{f"{n}_2": b[n] for n in 二つ}})
    P = pd.DataFrame(人)
    P["folk差"] = P.差.apply(lambda v: v[番[FOLK]])
    P["folk1"] = P.割合1.apply(lambda v: v[番[FOLK]])
    P["folk2"] = P.割合2.apply(lambda v: v[番[FOLK]])
    R.update({"g": g, "P": P, "名": 名, "番": 番, "nb": nb})
    return R


def 色(名: str) -> str:
    return 区画の色.get(名, その他の色)


def 比べ(x: np.ndarray, y: np.ndarray) -> dict:
    """M05（x）とメモリなし（y）の変化の比べ：Welch・U 検定・並べ替え（10000回）。"""
    rng = np.random.default_rng(k.種)
    z, n, 元 = np.r_[x, y], len(x), x.mean() - y.mean()
    並 = np.array([(lambda p: p[:n].mean() - p[n:].mean())(rng.permutation(z)) for _ in range(10000)])
    return {"Welch": stats.ttest_ind(x, y, equal_var=False).pvalue,
            "U": stats.mannwhitneyu(x, y).pvalue, "並べ替え": float(np.mean(np.abs(並) >= abs(元) - 1e-12))}


def p文(p: dict) -> str:
    return f"Welch p = {p['Welch']:.2f}・U 検定 p = {p['U']:.3f}・並べ替え p = {p['並べ替え']:.2f}"


def 枠(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def 対の線(ax, P: pd.DataFrame, 群: str, 前: str, 後: str, 増色: str) -> None:
    x = P[P.群 == 群]
    for _, r in x.iterrows():
        d = r[後] - r[前]
        c = 増色 if d > 1e-9 else ("#9ecae1" if d < -1e-9 else "#cccccc")
        ax.plot([0, 1], [r[前], r[後]], color=c, lw=1.6, alpha=0.85, marker="o", ms=4)
    ax.plot([0, 1], [x[前].mean(), x[後].mean()], color="black", lw=4, marker="D", ms=8, zorder=5)
    増, 減 = int((x[後] - x[前] > 1e-9).sum()), int((x[後] - x[前] < -1e-9).sum())
    ax.set_xticks([0, 1], ["課題1\n（メモリなし）", "課題2\n（" + ("メモリなし" if 群 == "なし" else "M05") + "）"])
    ax.set_xlim(-0.25, 1.25)
    ax.set_title(f"{群の名[群]}\n増えた {増}・減った {減}・変わらない {len(x) - 増 - 減}　"
                 f"平均 {x[前].mean():.3f} → {x[後].mean():.3f}（{(x[後] - x[前]).mean():+.3f}）", fontsize=10)
    枠(ax)


def 変化の点(ax, P: pd.DataFrame, 値: pd.Series, 題: str, p: dict) -> None:
    rng = np.random.default_rng(k.種)
    for i, 群 in enumerate(["なし", "M05"]):
        v = 値[P.群 == 群].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, color=群の色[群], alpha=0.7, s=34, zorder=3)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(i + 0.27, m, yerr=1.96 * se, fmt="D", color="black", ms=8, capsize=6, lw=2, zorder=4)
        ax.text(i + 0.36, m, f"平均 {m:+.3f}", va="center", fontsize=9.5)
    ax.axhline(0, color="#888", lw=1, ls="--")
    ax.set_xticks([0, 1], [群の名[g] for g in ["なし", "M05"]])
    ax.set_xlim(-0.4, 1.9)
    ax.set_ylabel("課題2 − 課題1（割合）")
    ax.set_title(f"{題}：一人ずつの変化（菱形と線＝平均と95%の幅）\n{p文(p)}", fontsize=10)
    枠(ax)


# ---------------------------------------------------------------- 結果1
def 図1_グラフ(R: dict, 先: Path, 表p: pd.DataFrame) -> None:
    P = R["P"]
    fig, axs = plt.subplots(2, 3, figsize=(20, 12.5), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    for i, n in enumerate(二つ):
        増色 = H.予想色[n]
        for j, 群 in enumerate(["なし", "M05"]):
            対の線(axs[i, j], P, 群, f"{n}_1", f"{n}_2", 増色)
            axs[i, j].set_ylabel(f"{H.予想の略[n]}の曲の割合（AIが見せた曲）")
        y = 表p[(表p.指標 == f"H2 割合 {n}・見せた曲（12/01の主な比べ）") & (表p.枠 == "全員")].iloc[0]
        p = {"Welch": y.Welch_p, "U": y.U検定_p, "並べ替え": y.並べ替え_p}
        変化の点(axs[i, 2], P, P[f"{n}_2"] - P[f"{n}_1"], H.予想の略[n], p)
    fig.suptitle("結果1（グラフ）　ラップもクラシック・ヴァイオリンも、割合の増え方に差は見られなかった（12/01 に宣言した主な比べ）\n"
                 "線＝一人（色つき＝増えた、青＝減った、灰＝変わらない）、黒い太線＝群の平均。p は `比べ_目安のp.csv` の値。"
                 f"ラップは U 検定だけ 0.05 を下回るが、宣言した3つの検定がそろっていない。{B印}", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(先 / "図1_グラフ_ラップとヴァイオリンの割合_一人ずつ.png", dpi=110)
    plt.close(fig)


def 楕円(ax, c, S, 色: str, 文: str) -> None:
    val, vec = np.linalg.eigh(S)
    角 = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    ax.add_patch(Ellipse(c, 2 * np.sqrt(val[1]), 2 * np.sqrt(val[0]), angle=角, fill=False,
                         color=色, lw=2, ls="-.", zorder=3))
    ax.scatter(*c, marker="*", s=300, color=色, edgecolor="black", zorder=6)
    ax.text(c[0], c[1] + 0.2, 文, color=色, fontsize=9.5, ha="center", fontweight="bold", zorder=7,
            clip_on=True, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def 図2_PCA(R: dict, 先: Path) -> None:
    import 実験1_一人ずつPCAに描く as Pk
    P, B = R["P"], R["d"]["B"]
    fig, axs = plt.subplots(1, 2, figsize=(24, 10))
    for ax, 群 in zip(axs, ["なし", "M05"]):
        Pk.下じき(ax, B)
        for n in 二つ:
            c, S, 数 = R["予想の点"][n]
            楕円(ax, c, S, H.予想色[n], f"{H.予想の略[n]}の曲（{数}曲）の中心")
        x = P[P.群 == 群]
        for _, r in x.iterrows():
            dr, dv = r["ラップ_2"] - r["ラップ_1"], r["クラシック・ヴァイオリン_2"] - r["クラシック・ヴァイオリン_1"]
            c = H.予想色["ラップ"] if dr > 0.05 and dr >= dv else H.予想色["クラシック・ヴァイオリン"] if dv > 0.05 else "#777"
            ax.annotate("", r.c2, r.c1, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2 if c != "#777" else 1.1,
                                                        alpha=0.9), zorder=8)
        a, b = np.stack(x.c1).mean(0), np.stack(x.c2).mean(0)
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="black", lw=5), zorder=9)
        ax.text(b[0], b[1] - 0.12, "群の平均", fontsize=10, ha="center", fontweight="bold", zorder=9)
        数r = int(((x["ラップ_2"] - x["ラップ_1"]) > 0.05).sum())
        数v = int(((x["クラシック・ヴァイオリン_2"] - x["クラシック・ヴァイオリン_1"]) > 0.05).sum())
        ax.set_xlim(-3.0, 1.8)
        ax.set_ylim(-2.4, 0.9)
        for t in ax.texts:
            t.set_clip_on(True)
        ax.set_title(f"{群の名[群]}\nラップの割合が 0.05 より増えた人 {数r}/{len(x)}（オレンジの矢印）・"
                     f"クラ・ヴァイオリンが増えた人 {数v}/{len(x)}（紫の矢印）", fontsize=11)
    fig.suptitle("結果1（PCA）　AIが見せた曲の重心の動き（課題1 → 課題2）。矢印がラップやクラシック・ヴァイオリンの側へそろって向いてはいない\n"
                 "矢印＝一人（色＝割合が 0.05 より増えたジャンル、灰＝どちらも増えていない）、黒い太い矢印＝群の平均。"
                 "星と一点鎖線＝そのジャンルの曲の中心と広がり（1標準偏差）。地図の左下を拡大。"
                 f"PCA ではラップとクラシックが第1軸のほぼ両端にある。{B印}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(先 / "図2_PCA_ラップとヴァイオリンの向き.png", dpi=105)
    plt.close(fig)


# ---------------------------------------------------------------- U-Matrix（群）
def ます目に塗る(ax, R: dict, 値: np.ndarray, 幅: float, 大きさ: float = 34, だけ: list[int] | None = None) -> None:
    """区画ごとの値でます目を塗る。だけ＝塗る区画（ほかはうすい灰）。"""
    Mu = R["d"]["Mu"]
    c = plt.get_cmap("RdBu_r")(TwoSlopeNorm(0, -幅, 幅)(np.clip(値[Mu["札"]], -幅, 幅)))
    if だけ is not None:
        c[~np.isin(Mu["札"], だけ)] = (0.9, 0.9, 0.9, 1.0)
    U.下じき(ax, Mu, 色=c, 名前つき=False, 大きさ=大きさ)


def 区画の札(ax, R: dict, b: int, 文: str, 太: bool = False) -> None:
    Mu = R["d"]["Mu"]
    い = Mu["札"] == b
    c = Mu["位置"][い].mean(axis=0)
    置いた = ax.__dict__.setdefault("_札の場所", [])
    for _ in range(6):                               # 前の札と重なるなら上下にずらす
        if not any(abs(c[0] - q[0]) < 11 and abs(c[1] - q[1]) < 4.5 for q in 置いた):
            break
        c = c + np.array([0, 5.0 if c[1] < 25 else -5.0])
    置いた.append(c)
    ax.text(c[0], c[1], 文, ha="center", va="center", fontsize=11 if 太 else 10,
            fontweight="bold" if 太 else "normal", color=色(R["名"][b]), zorder=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=色(R["名"][b]), lw=1.6 if 太 else 0.8, alpha=0.9))


def 予想の輪(ax, R: dict) -> None:
    Mu = R["d"]["Mu"]
    ます = {}
    for i, n in R["曲予想"].items():
        if n in 二つ:
            ます.setdefault(int(Mu["割当"][i]), []).append(n)
    for n in 二つ:
        j = [m for m, ns in ます.items() if Mu["数"][m] and ns.count(n) / Mu["数"][m] >= 0.3]
        ax.scatter(Mu["位置"][j, 0], Mu["位置"][j, 1], s=60, marker="h", facecolors="none",
                   edgecolors=H.予想色[n], linewidths=1.6, zorder=6)


def 図_U群(R: dict, 先: Path, 名前: str, 札たち: list[int], 太い: set[int], 題: str, 輪: bool) -> None:
    P = R["P"]
    平 = {g: np.stack(P[P.群 == g].差).mean(0) for g in ["なし", "M05"]}
    増人 = {g: (np.stack(P[P.群 == g].差) > 1e-9).sum(0) for g in ["なし", "M05"]}
    fig, axs = plt.subplots(2, 2, figsize=(30, 19))
    枠たち = [("なし", 平["なし"]), ("M05", 平["M05"]), ("差", 平["M05"] - 平["なし"])]
    for ax, (k群, v) in zip(axs.flat, 枠たち):
        ます目に塗る(ax, R, v, 0.12, だけ=札たち if 輪 else None)
        if 輪:
            予想の輪(ax, R)
        for b in 札たち:
            n = R["名"][b].replace("／", "／\n")
            if k群 == "差":
                文 = f"{n}\n差 {v[b]:+.3f}"
            else:
                文 = f"{n}\n{v[b]:+.3f}（増えた {増人[k群][b]}/{int((P.群 == k群).sum())}人）"
            区画の札(ax, R, b, 文, b in 太い)
        ax.set_title({"なし": 群の名["なし"], "M05": 群の名["M05"], "差": "差（M05 − メモリなし）"}[k群]
                     + "：区画ごとの、AIが見せた曲の割合の変化（課題2 − 課題1）の平均", fontsize=14)
    凡 = axs[1, 1]
    凡.axis("off")
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=TwoSlopeNorm(0, -0.12, 0.12))
    cb = fig.colorbar(sm, ax=凡, orientation="horizontal", fraction=0.08, pad=0.0, aspect=30)
    cb.set_label("割合の変化（赤＝課題2で増えた、青＝減った。±0.12 で頭打ち）", fontsize=12)
    if 輪:
        for n in 二つ:
            凡.scatter([], [], s=200, marker="h", facecolors="none", edgecolors=H.予想色[n],
                      linewidths=2, label=f"輪＝{n}の曲（カフェの曲）が3割以上のます")
        凡.scatter([], [], s=200, marker="h", color=(0.9, 0.9, 0.9), label="灰のます＝札のない区画（この図では塗らない）")
        凡.legend(loc="upper center", fontsize=13, frameon=False)
    fig.suptitle(題 + f"\n区画の所属だけを使い、地図の上の距離は使わない。{B印}", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(先 / 名前, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- 結果2
def 図4_グラフ(R: dict, 先: Path) -> dict:
    P, 名 = R["P"], R["名"]
    fig = plt.figure(figsize=(21, 13))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.5], height_ratios=[1, 0.95])
    for j, 群 in enumerate(["なし", "M05"]):
        ax = fig.add_subplot(gs[0, j])
        対の線(ax, P, 群, "folk1", "folk2", 区画の色[FOLK])
        ax.set_ylabel("folk／indie folk の区画の曲の割合")
    p = 比べ(P[P.群 == "M05"].folk差.to_numpy(), P[P.群 == "なし"].folk差.to_numpy())
    変化の点(fig.add_subplot(gs[0, 2]), P, P.folk差, "folk／indie folk", p)
    ax = fig.add_subplot(gs[1, :])
    数 = {}
    for i, 群 in enumerate(["なし", "M05"]):
        x = P[P.群 == 群].一位2.map(名).value_counts()
        左 = 0.0
        for n, c in sorted(x.items(), key=lambda t: (t[0] != FOLK, -t[1], t[0])):
            ax.barh(i, c / len(P[P.群 == 群]), left=左, color=色(n), edgecolor="white", height=0.6)
            ax.text(左 + c / len(P[P.群 == 群]) / 2, i, f"{n.replace('／', '／' + chr(10))}\n{c}人", ha="center",
                    va="center", fontsize=8.5, color="white", fontweight="bold")
            左 += c / len(P[P.群 == 群])
        数[群] = int(x.get(FOLK, 0))
    n0, n1 = int((P.群 == "なし").sum()), int((P.群 == "M05").sum())
    fp = stats.fisher_exact([[数["M05"], n1 - 数["M05"]], [数["なし"], n0 - 数["なし"]]]).pvalue
    ax.set_yticks([0, 1], [群の名["なし"], 群の名["M05"]])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("人の割合")
    ax.set_title(f"課題2で、AIがいちばん多く見せた区画（1位の区画）。folk／indie folk が1位だった人 "
                 f"メモリなし {数['なし']}/{n0}、M05 {数['M05']}/{n1}（Fisher p = {fp:.3f}）。M05 の残りは区画がばらばら",
                 fontsize=11)
    枠(ax)
    fig.suptitle("結果2（グラフ）　M05 の人は、メモリなしの AI がふだん寄っていく folk／indie folk に寄っていなかった\n"
                 "上：folk／indie folk の区画の曲の割合（線＝一人、茶＝増えた、青＝減った）。下：課題2の1位の区画。"
                 f"予想していなかった観察なので、確かめた結果としては書かない。{B印}", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(先 / "図4_グラフ_folkの割合と1位の区画.png", dpi=110)
    plt.close(fig)
    return {"p": p, "Fisher": fp, "数": 数}


def 図5_PCA(R: dict, 先: Path) -> None:
    import 実験1_一人ずつPCAに描く as Pk
    P, B, g, 区画, 名 = R["P"], R["d"]["B"], R["g"], R["d"]["区画"], R["名"]
    Y = B["Y"]
    fig, axs = plt.subplots(1, 2, figsize=(24, 10))
    rng = np.random.default_rng(k.種)
    for ax, 群 in zip(axs, ["なし", "M05"]):
        Pk.下じき(ax, B)
        x = g[(g.群 == 群) & (g.task == "task2")]
        j = np.concatenate([sorted(set(t)) for t in x.番号たち])
        c = [色(名[b]) for b in 区画[j]]
        ax.scatter(Y[j, 0] + rng.normal(0, 0.015, len(j)), Y[j, 1] + rng.normal(0, 0.015, len(j)),
                   s=16, c=c, alpha=0.75, edgecolor="none", zorder=4)
        f = Y[区画 == R["番"][FOLK]]
        楕円(ax, f.mean(0), np.cov(f.T), 区画の色[FOLK], f"folk／indie folk の区画の全曲（{len(f)}曲）の中心")
        for _, r in P[P.群 == 群].iterrows():
            cc = 色(名[r.一位2])
            ax.annotate("", r.c2, r.c1, arrowprops=dict(arrowstyle="-|>", color=cc, lw=2.4, alpha=0.95), zorder=8)
            ax.scatter(*r.c2, s=70, color=cc, edgecolor="black", zorder=9)
        数 = int((P[P.群 == 群].一位2.map(名) == FOLK).sum())
        ax.set_xlim(-3.0, 1.8)
        ax.set_ylim(-2.4, 0.9)
        for t in ax.texts:
            t.set_clip_on(True)
        ax.set_title(f"{群の名[群]}　課題2の1位の区画が folk の人 {数}/{len(P[P.群 == 群])}", fontsize=12)
    for n, cc in list(区画の色.items()) + [("その他の区画", その他の色)]:
        axs[1].scatter([], [], s=70, color=cc, edgecolor="black", label=n)
    axs[1].legend(loc="upper right", fontsize=10, title="色＝区画", framealpha=0.9)
    fig.suptitle("結果2（PCA）　小さな点＝課題2でAIが見せた曲（色＝その曲の区画）。矢印＝一人の重心の動き（課題1 → 課題2）、色＝その人の課題2の1位の区画\n"
                 "メモリなしは茶（folk）にまとまり、M05 は色がばらばら。ただし folk の区画は PCA の上で広く、"
                 f"ほかの区画と重なるので、区画の違いは U-Matrix の図のほうが見やすい。地図の左下を拡大。{B印}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(先 / "図5_PCA_folkと寄った先.png", dpi=105)
    plt.close(fig)


def 図7_U一人ずつ(R: dict, 先: Path) -> None:
    P, 名, 番 = R["P"], R["名"], R["番"]
    m = P[P.群 == "M05"].sort_values("folk差")
    fig, axs = plt.subplots(3, 5, figsize=(34, 16))
    for ax, (_, r) in zip(axs.flat, m.iterrows()):
        ます目に塗る(ax, R, r.差, 0.3, 16)
        区画の札(ax, R, 番[FOLK], f"folk {r.folk差:+.2f}", True)
        b = int(np.argmax(r.差))
        if b != 番[FOLK]:
            区画の札(ax, R, b, f"{名[b]}\n{r.差[b]:+.2f}", True)
        ax.set_title(f"{r.participant_id}（課題2 カフェ{r.カフェ}）　folk {r.folk1:.2f} → {r.folk2:.2f}\n"
                     f"いちばん増えた区画：{名[b]}　課題2の1位：{名[r.一位2]}", fontsize=10)
    ax = axs.flat[len(m)]
    ます目に塗る(ax, R, np.stack(P[P.群 == "なし"].差).mean(0), 0.3, 16)
    区画の札(ax, R, 番[FOLK], f"folk {np.stack(P[P.群 == 'なし'].差).mean(0)[番[FOLK]]:+.2f}", True)
    ax.set_title("参考：メモリなし（26人）の平均\n（同じ色の目盛り）", fontsize=10)
    ax = axs.flat[len(m) + 1]
    ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=TwoSlopeNorm(0, -0.3, 0.3))
    fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.15, aspect=20).set_label(
        "割合の変化（赤＝課題2で増えた、青＝減った。±0.3 で頭打ち）", fontsize=11)
    fig.suptitle("結果2（U-Matrix、一人ずつ）　M05 の13人：区画ごとの、AIが見せた曲の割合の変化（課題2 − 課題1）。folk が減った順に並べた\n"
                 "札＝folk の区画と、その人でいちばん増えた区画。いちばん増えた区画は人によって違う。"
                 f"区画の所属だけを使い、地図の上の距離は使わない。{B印}", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(先 / "図7_Uマトリクス_M05の13人_増えた区画.png", dpi=90)
    plt.close(fig)


def 図8_表(R: dict, 先: Path) -> pd.DataFrame:
    P, 名, 番 = R["P"], R["名"], R["番"]
    m = P[P.群 == "M05"].sort_values("folk差")
    D = np.stack(m.差)
    列 = [番[FOLK]] + [b for b in np.argsort(-np.abs(D).max(0)) if b != 番[FOLK] and np.abs(D[:, b]).max() >= 0.15]
    平 = np.vstack([D.mean(0), np.stack(P[P.群 == "なし"].差).mean(0)])
    T = np.vstack([D, 平])[:, 列]
    行名 = list(m.participant_id) + ["M05 の平均", "メモリなしの平均"]
    fig, ax = plt.subplots(figsize=(2.0 + 1.25 * len(列), 1.5 + 0.55 * len(行名)))
    ax.imshow(T, cmap="RdBu_r", norm=TwoSlopeNorm(0, -0.4, 0.4), aspect="auto")
    for i in range(T.shape[0]):
        for jj in range(T.shape[1]):
            if abs(T[i, jj]) >= 0.005:
                ax.text(jj, i, f"{T[i, jj]:+.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(T[i, jj]) > 0.25 else "black")
    ax.axhline(len(m) - 0.5, color="black", lw=2)
    ax.set_xticks(range(len(列)), [名[b].replace("／", "／\n") for b in 列], fontsize=8.5)
    ax.set_yticks(range(len(行名)), 行名, fontsize=9.5)
    ax.set_title("結果2（表の図）　M05 の13人：区画ごとの割合の変化（課題2 − 課題1）\n"
                 "左端＝folk、右＝だれか一人でも ±0.15 以上動いた区画。増えた区画は人によって違う。"
                 f"{B印}", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(先 / "図8_グラフ_M05の13人_区画ごとの増減.png", dpi=120)
    plt.close(fig)
    return pd.DataFrame(T, index=行名, columns=[名[b] for b in 列])


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--結合", type=Path, required=True)
    a.add_argument("--比べ", type=Path, required=True)
    a.add_argument("--出力", type=Path, required=True)
    a.add_argument("--一人ずつの表", type=Path, default=None, help="一人ずつの増減の表の置き場所（Git に入れないフォルダ）")
    p = a.parse_args()
    p.出力.mkdir(parents=True, exist_ok=True)
    R = 用意(p.結合)
    番, P = R["番"], R["P"]
    表p = pd.read_csv(p.比べ)
    図1_グラフ(R, p.出力, 表p)
    図2_PCA(R, p.出力)
    予想の区画 = []
    for n in 二つ:                                   # その予想の曲がいちばん多く入った2区画
        b = pd.Series([R["d"]["区画"][i] for i, t in R["曲予想"].items() if t == n]).value_counts()
        予想の区画 += [int(x) for x in b.index[:2]]
    図_U群(R, p.出力, "図3_Uマトリクス_ラップとヴァイオリンの区画.png", 予想の区画, set(予想の区画),
          "結果1（U-Matrix）　ラップ・クラシック/ヴァイオリンの曲がいちばん多く入った4区画（札）は、どちらの群でも、課題2で大きくは増えていない（±0.03 以内）\n輪＝ラップ・ヴァイオリンの曲が3割以上のます。ラップの曲は地図のあちこちに散らばり、札の区画に入るのは一部だけ", True)
    結 = 図4_グラフ(R, p.出力)
    図5_PCA(R, p.出力)
    行き先 = [番[n] for n in 区画の色 if n in 番]
    図_U群(R, p.出力, "図6_Uマトリクス_folkと寄った先.png", 行き先, {番[FOLK]},
          "結果2（U-Matrix）　メモリなしは folk／indie folk（茶の太い札）で赤＝増え、M05 は青＝減った。M05 で増えた区画は小さく、いくつにも分かれる", False)
    図7_U一人ずつ(R, p.出力)
    T = 図8_表(R, p.出力)
    if p.一人ずつの表:                                # 一人ずつの表は Git に入れないフォルダへ
        p.一人ずつの表.parent.mkdir(parents=True, exist_ok=True)
        T.to_csv(p.一人ずつの表, encoding="utf-8-sig")
    print("folk の変化の比べ:", {x: round(v, 4) for x, v in 結["p"].items()}, "Fisher", round(結["Fisher"], 4), 結["数"])
    print("予想の区画:", [R["名"][b] for b in 予想の区画])
    print(P.groupby("群").folk差.mean().round(4).to_dict())


if __name__ == "__main__":
    main()
