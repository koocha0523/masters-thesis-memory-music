"""実験2の仮説1（M05 は一人の中の広がりを縮めるか）の結論を見るための図。2026-12-14 作成。

    結論1：M05 ではむしろAIが見せた5曲の分散は広がった人が多かった。仮説1は支持されなかった
    結論2：AIが見せた5曲の分散が縮んだ4人は、ヴァイオリン・ラップ・lo-fi の向きへ寄った人だった

「分散」の2つの決め方（どちらも PCA の地図の2軸で、距離の二乗の平均）
  ア　回ごとの5曲の分散の平均（実験1の整理 2026-12-14 と同じ。`実験1_仮説_共通.py` の 分散の平均）
  イ　その課題で見せた曲すべて（同じ曲は1回）の分散（`実験2_本分析.py` の主。結論2の「4人」はこちら）
  U-Matrix では距離を使わず、「その回の5曲が何個の区画に入ったか」（1〜5）で広がりを見る。

群
  メモリなし＝実験1のメモリなしの26人／M05＝実験2の13人（課題2のメモリは全員 M05）
  どの人も課題1はメモリなし。だから「課題2 − 課題1」を同じ人の中で比べる。

使い方（分析の道具のフォルダで）
  uv run python 実験2_仮説1の図.py \
      --結合 ../書き出し/実験2_図用_実験1メモリなしと結合_20261213_1907 \
      --出力 ../実験2_本分析_2026-12-14以降/仮説1の図
  結合の表は `実験2_実験1と同じ図.py` が作る。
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
from matplotlib.patches import Circle, Ellipse  # noqa: E402

import 手法_共通 as k  # noqa: E402

縮色, 広色 = "#b2182b", "#2166ac"
予想色 = {"ラップ": "#d95f02", "クラシック・ヴァイオリン": "#7570b3", "lo-fi": "#1b9e77"}
予想の略 = {"ラップ": "ラップ", "クラシック・ヴァイオリン": "クラ・ヴァイオリン", "lo-fi": "lo-fi"}
定義名 = {"ア": "ア 回ごとの5曲の分散の平均（実験1と同じ）", "イ": "イ 課題で見せた曲すべての分散"}
群の名 = {"なし": "メモリなし（実験1の26人）", "M05": "M05（実験2の13人）"}
A印 = "A 一人の中の広がり"


def 用意(結合: Path) -> dict:
    k.表の場所 = 結合.resolve()
    import 実験1_仮説_共通 as C          # 表の場所を替えてから読む
    import 実験2_途中の分析 as E
    d = C.用意()
    B, 区画 = d["B"], d["区画"]
    S = E.Songs()
    逆 = {i: s for s, i in B["番号"].items()}
    T = k.参加者の記録().ターン()
    回区画 = []
    for (人, 課題), t in T.groupby(["participant_id", "task"], sort=False):
        for r in t.itertuples():
            j = [B["番号"][s] for s in r.songs if s in B["番号"]]
            if j:
                回区画.append({"participant_id": 人, "task": 課題, "turn": int(r.turn),
                            "区画の数": len(set(区画[j]))})
    回区画 = pd.DataFrame(回区画)
    g = d["組"].copy()
    g["分散_全曲"] = g.番号たち.apply(lambda j: C.分散(B["Y"][sorted(set(j))]))
    g["回ごとの区画の数"] = [回区画[(回区画.participant_id == r.participant_id) & (回区画.task == r.task)]
                       .区画の数.mean() for r in g.itertuples()]
    for n in E.TARGETS:
        g[n] = g.番号たち.apply(lambda j, n=n: float(np.mean([逆[i] in S.tgt[n] for i in j])))
    全予想 = set().union(*S.tgt.values())        # 3つのどれかに入る曲（ラップと lo-fi の両方に入る曲もある）
    g["予想3つ"] = g.番号たち.apply(lambda j: float(np.mean([逆[i] in 全予想 for i in j])))
    w = g.pivot_table(index=["participant_id", "群"], columns="task",
                      values=["分散の平均", "分散_全曲", "回ごとの区画の数", "予想3つ", *E.TARGETS,
                              "重心_第1軸", "重心_第2軸"]).reset_index()
    w.columns = ["_".join(c).strip("_").replace("task", "課題") for c in w.columns]
    w["差ア"] = w["分散の平均_課題2"] - w["分散の平均_課題1"]
    w["差イ"] = w["分散_全曲_課題2"] - w["分散_全曲_課題1"]
    w["差区画"] = w["回ごとの区画の数_課題2"] - w["回ごとの区画の数_課題1"]
    w = w.merge(g[g.task == "task2"][["participant_id", "カフェ"]], on="participant_id")
    予想の点 = {}
    for n in E.TARGETS:                              # 予想のジャンルの曲が地図のどこにあるか
        j = [B["番号"][s] for s in S.tgt[n] if s in B["番号"]]
        Y = B["Y"][j]
        予想の点[n] = (Y.mean(axis=0), np.cov(Y.T), len(j))
    曲予想 = {}
    for n in E.TARGETS:
        for s in S.tgt[n]:
            if s in B["番号"]:
                曲予想.setdefault(B["番号"][s], n)
    return {"C": C, "d": d, "g": g, "w": w, "回区画": 回区画, "予想の点": 予想の点,
            "曲予想": 曲予想, "TARGETS": E.TARGETS}


def 縮んだ人(w: pd.DataFrame, 差: str) -> list[str]:
    return list(w[(w.群 == "M05") & (w[差] < 0)].sort_values(差).participant_id)


def 数の言葉(x: pd.DataFrame, 差: str) -> str:
    return (f"広がった {int((x[差] > 0).sum())}/{len(x)}人・縮んだ {int((x[差] < 0).sum())}/{len(x)}人"
            f"　平均の変化 {x[差].mean():+.2f}")


def 枠(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- 結論1
def 図_対の線(R: dict, 先: Path) -> None:
    """グラフ：一人ずつ、課題1 → 課題2 の分散（ア・イ）と区画の数を線で結ぶ。"""
    w = R["w"]
    行たち = [("ア", "分散の平均", "差ア", "分散（PCA、2軸）"), ("イ", "分散_全曲", "差イ", "分散（PCA、2軸）"),
            ("区画", "回ごとの区画の数", "差区画", "その回の5曲が入った区画の数（1〜5）")]
    fig, axs = plt.subplots(3, 2, figsize=(13, 15), sharey="row")
    for i, (名, 列, 差, 縦) in enumerate(行たち):
        for jj, 群 in enumerate(["なし", "M05"]):
            ax, x = axs[i, jj], w[w.群 == 群]
            for _, r in x.iterrows():
                v = (r[f"{列}_課題1"], r[f"{列}_課題2"])
                c = 縮色 if v[1] < v[0] else 広色
                ax.plot([0, 1], v, color=c, lw=1.6 if 群 == "M05" else 1.0, alpha=0.8, marker="o", ms=4)
                if 群 == "M05":
                    ax.text(1.04, v[1], r.participant_id, fontsize=7.5, va="center", color=c)
            m1, m2 = x[f"{列}_課題1"].mean(), x[f"{列}_課題2"].mean()
            ax.plot([0, 1], [m1, m2], color="black", lw=4, alpha=0.55, zorder=0)
            ax.set_xticks([0, 1], ["課題1\n（メモリなし）", "課題2\n（" + ("メモリなし" if 群 == "なし" else "M05") + "）"])
            ax.set_xlim(-0.25, 1.35)
            題 = 定義名.get(名, "U-Matrix：回ごとの5曲が入った区画の数の平均（距離は使わない）")
            ax.set_title(f"{群の名[群]}\n{題}\n{数の言葉(x, 差)}", fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            枠(ax)
        axs[i, 0].set_ylabel(縦)
    fig.suptitle(f"仮説1　課題1 → 課題2 で、AIが見せた曲の広がりは縮んだか（{A印}）\n"
                 f"線＝一人（赤＝縮んだ、青＝広がった）　太い黒線＝群の平均", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(先 / "図1_グラフ_課題1から課題2_一人ずつ.png", dpi=125)
    plt.close(fig)


def 図_実験1の図6の形(R: dict, 先: Path) -> None:
    """グラフ：実験1の図6（メモリごとの分散）と同じ形。なしと M05 の2枚だけ。"""
    C, d = R["C"], R["d"]
    回, め, g = d["回"], d["でたらめ"], d["組"]
    な = 回[(回.task == "task2") & (回.群 == "なし")].groupby("turn").分散.agg(["mean", "size"])
    な = な[な["size"] >= 3]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    for ax, m in zip(axs, ["なし", "M05"]):
        色 = C.メモリ色[m]
        ax.axhline(め, color="#888", ls="--", lw=1)
        ax.plot(な.index, な["mean"], color="#6e6e6e", lw=3, alpha=0.5, label="メモリなし課題2の平均")
        for _, t in 回[(回.task == "task2") & (回.群 == m)].groupby("participant_id"):
            ax.plot(t.turn, t.分散, color=色, lw=1.2 if m != "なし" else 0.5,
                    alpha=0.85 if m != "なし" else 0.35, marker="o" if m != "なし" else None, ms=4)
        二 = g[(g.task == "task2") & (g.群 == m)].set_index("participant_id").分散の平均
        一 = g[(g.task == "task1") & (g.participant_id.isin(二.index))].set_index("participant_id").分散の平均
        小 = int((二 < 一.reindex(二.index)).sum())
        ax.set_title(f"{群の名[m]}　課題2の平均 {二.mean():.2f}／同じ人の課題1 {一.mean():.2f}\n"
                     f"課題1より狭い人 {小}/{len(二)}", fontsize=10.5, color=色 if m != "なし" else "black")
        ax.set_ylim(0, max(4.2, 回[回.task == "task2"].分散.max() * 1.05))
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("何回目か（課題2）")
        C.枠を整える(ax)
    axs[0].set_ylabel("AIが見せた5曲の分散")
    axs[0].legend(fontsize=8.5)
    fig.suptitle("「AIが見せた5曲の分散」（PCA、A 一人の中の広がり）　線＝一人の課題2　"
                 "灰の太線＝メモリなし課題2の平均　点線＝でたらめに5曲（2.14）\n"
                 "実験1の 図6_メモリごとの分散 と同じ形。実験1の M05（4人）は 課題1より狭い人 2/4", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(先 / "図2_グラフ_実験1の図6と同じ形.png", dpi=125)
    plt.close(fig)


def 図_実験1の図6の形_4人(R: dict, 先: Path) -> None:
    """図2 と同じグラフで、分散が縮んだ4人（イ）だけを色とラベルで目立たせ、残りは薄くする。"""
    C, d, w = R["C"], R["d"], R["w"]
    回, め, g = d["回"], d["でたらめ"], d["組"]
    四 = 縮んだ人(R["w"], "差イ")
    四色 = dict(zip(四, ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]))
    な = 回[(回.task == "task2") & (回.群 == "なし")].groupby("turn").分散.agg(["mean", "size"])
    な = な[な["size"] >= 3]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)
    for ax, m in zip(axs, ["なし", "M05"]):
        ax.axhline(め, color="#888", ls="--", lw=1)
        ax.plot(な.index, な["mean"], color="#6e6e6e", lw=3, alpha=0.5, label="メモリなし課題2の平均")
        h = 回[(回.task == "task2") & (回.群 == m)]
        for 人, t in h.groupby("participant_id"):
            if 人 in 四色:
                continue
            ax.plot(t.turn, t.分散, color="#c8c8c8" if m == "M05" else "#6e6e6e",
                    lw=0.9 if m == "M05" else 0.5, alpha=0.7 if m == "M05" else 0.35, zorder=1)
        if m == "M05":
            端 = []
            for 人, 色 in 四色.items():
                t = h[h.participant_id == 人].sort_values("turn")
                ax.plot(t.turn, t.分散, color=色, lw=2.4, marker="o", ms=5, zorder=5)
                端.append((t.分散.iloc[-1], t.turn.iloc[-1], 人, 色))
            右 = h.turn.max() + 0.5                    # ラベルは右に縦に並べ、線の端と細い線で結ぶ
            y置き = []
            for y, *_ in sorted(端):
                y置き.append(max(y, y置き[-1] + 0.55) if y置き else y)
            for ya, (y, x, 人, 色) in zip(y置き, sorted(端)):
                r = w[w.participant_id == 人].iloc[0]
                ax.annotate(f"{人}（ア {r.差ア:+.2f}／イ {r.差イ:+.2f}）", (x, y), xytext=(右, ya),
                            color=色, fontsize=9.5, fontweight="bold", va="center", zorder=6,
                            arrowprops=dict(arrowstyle="-", color=色, lw=0.8, alpha=0.7))
            ax.set_xlim(0.7, h.turn.max() + 4.2)
        二 = g[(g.task == "task2") & (g.群 == m)].set_index("participant_id").分散の平均
        一 = g[(g.task == "task1") & (g.participant_id.isin(二.index))].set_index("participant_id").分散の平均
        小 = int((二 < 一.reindex(二.index)).sum())
        ax.set_title(f"{群の名[m]}　課題2の平均 {二.mean():.2f}／同じ人の課題1 {一.mean():.2f}\n"
                     f"課題1より狭い人 {小}/{len(二)}", fontsize=10.5,
                     color=C.メモリ色[m] if m != "なし" else "black")
        ax.set_ylim(0, max(4.2, 回[回.task == "task2"].分散.max() * 1.05))
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("何回目か（課題2）")
        C.枠を整える(ax)
    axs[0].set_ylabel("AIが見せた5曲の分散")
    axs[0].legend(fontsize=8.5)
    fig.suptitle("図2 と同じグラフで、分散が縮んだ4人（イ 課題で見せた曲すべての分散で縮んだ人）を色で示した。"
                 "薄い灰＝M05 の残りの9人\n"
                 "ラベルのかっこ＝課題2 − 課題1（ア 回ごとの5曲の分散の平均／イ 課題で見せた曲すべての分散）。"
                 "点線＝でたらめに5曲（2.14）", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(先 / "図2b_グラフ_実験1の図6と同じ形_縮んだ4人.png", dpi=125)
    plt.close(fig)


def 図_円(R: dict, 先: Path) -> None:
    """PCA：実験1の結論2と同じ「円」の形。群ごとに課題1（点線）と課題2（実線）の広がり。"""
    import 実験1_一人ずつPCAに描く as P
    w, B = R["w"], R["d"]["B"]
    fig, axs = plt.subplots(2, 2, figsize=(15, 14))
    for i, (名, 列) in enumerate([("ア", "分散の平均"), ("イ", "分散_全曲")]):
        for jj, 群 in enumerate(["なし", "M05"]):
            ax, x = axs[i, jj], w[w.群 == 群]
            P.下じき(ax, B)
            ax.add_patch(Circle((0, 0), np.sqrt(B["でたらめ5曲の分散"]), fill=False, ls="--", color="#555", lw=1.2))
            for 課, 線, 色 in [("課題1", ":", "#555"), ("課題2", "-", "#d62728" if 群 == "M05" else "black")]:
                c = (x[f"重心_第1軸_{課}"].mean(), x[f"重心_第2軸_{課}"].mean())
                v = x[f"{列}_{課}"].mean()
                ax.add_patch(Circle(c, np.sqrt(v), fill=False, ls=線, color=色, lw=2.6,
                                    label=f"{課}　分散の平均 {v:.2f}（半径 {np.sqrt(v):.2f}）"))
                ax.scatter(*c, color=色, s=40, zorder=5, edgecolor="black")
            ax.legend(loc="upper right", fontsize=9)
            ax.set_title(f"{群の名[群]}　{定義名[名]}\n{数の言葉(x, '差' + 名)}", fontsize=10.5)
    fig.suptitle(f"仮説1（PCA の地図、{A印}）　円＝群の平均の広がり（半径＝分散の平方根、中心＝一人ずつの重心の平均）\n"
                 "点線の円＝課題1、実線の円＝課題2、灰の破線＝でたらめに5曲（2.14）。実験1の 結論2 の図と同じ形", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(先 / "図3_PCA_群の円_課題1と課題2.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 結論2
def 予想の印(ax, R: dict, 名前: bool = True) -> None:
    for n, (c, S, 数) in R["予想の点"].items():
        val, vec = np.linalg.eigh(S)
        角 = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
        ax.add_patch(Ellipse(c, 2 * np.sqrt(val[1]), 2 * np.sqrt(val[0]), angle=角, fill=False,
                             color=予想色[n], lw=1.6, ls="-.", zorder=3))
        ax.scatter(*c, marker="*", s=220, color=予想色[n], edgecolor="black", zorder=6)
        if 名前:
            ax.text(c[0], c[1] + 0.22, f"{予想の略[n]}の曲（{数}曲）の中心", color=予想色[n], fontsize=8.5,
                    ha="center", fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))


def 図_一人ずつのPCA(R: dict, 先: Path) -> None:
    """PCA：M05 の13人を1枚ずつ。課題1（灰）と課題2（色＝予想のジャンル）の曲と、広がりの円。"""
    import 実験1_一人ずつPCAに描く as P
    w, g, B = R["w"], R["g"], R["d"]["B"]
    m = w[w.群 == "M05"].sort_values("差ア")
    四 = set(縮んだ人(w, "差イ"))
    fig, axs = plt.subplots(3, 5, figsize=(26, 18.5))
    for ax, (_, r) in zip(axs.flat, m.iterrows()):
        P.下じき(ax, B)
        for t in ax.texts:
            t.set_fontsize(5.5)
        for 課, 線 in [("task1", ":"), ("task2", "-")]:
            x = g[(g.participant_id == r.participant_id) & (g.task == 課)].iloc[0]
            j = sorted(set(x.番号たち))
            Y = B["Y"][j]
            if 課 == "task1":
                ax.scatter(Y[:, 0], Y[:, 1], s=14, color="#9a9a9a", edgecolor="none", alpha=0.8, zorder=4)
            else:
                色 = [予想色.get(R["曲予想"].get(i), "#d62728") for i in j]
                ax.scatter(Y[:, 0], Y[:, 1], s=26, c=色, edgecolor="black", linewidths=0.4, zorder=5)
            c = (x.重心_第1軸, x.重心_第2軸)
            ax.add_patch(Circle(c, np.sqrt(x.分散の平均), fill=False, ls=線, lw=2,
                                color="#555" if 課 == "task1" else "#d62728", zorder=6))
        予想の印(ax, R, 名前=False)
        数 = "・".join(f"{予想の略[n]}{r[n + '_課題1'] * 100:.0f}→{r[n + '_課題2'] * 100:.0f}%"
                     for n in R["TARGETS"])
        ax.set_title(f"{'★ ' if r.participant_id in 四 else ''}{r.participant_id}（課題2 カフェ{r.カフェ}）\n"
                     f"ア {r.分散の平均_課題1:.2f}→{r.分散の平均_課題2:.2f}（{r.差ア:+.2f}）　"
                     f"イ {r.分散_全曲_課題1:.2f}→{r.分散_全曲_課題2:.2f}（{r.差イ:+.2f}）\n{数}",
                     fontsize=8.6, color=縮色 if r.差ア < 0 else "black")
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in list(axs.flat)[len(m):]:
        ax.set_visible(False)
    凡 = axs.flat[len(m)]
    凡.set_visible(True)
    凡.axis("off")
    for n, c in 予想色.items():
        凡.scatter([], [], color=c, s=60, edgecolor="black", label=f"課題2の曲：{n}")
    凡.scatter([], [], color="#d62728", s=60, edgecolor="black", label="課題2の曲：それ以外")
    凡.scatter([], [], color="#9a9a9a", s=30, label="課題1の曲")
    凡.plot([], [], ":", color="#555", lw=2, label="課題1の円（半径＝ア の平方根）")
    凡.plot([], [], "-", color="#d62728", lw=2, label="課題2の円")
    凡.scatter([], [], marker="*", s=200, color="white", edgecolor="black", label="星と一点鎖線＝予想のジャンルの全曲の中心と広がり")
    凡.scatter([], [], s=0, label="ラップと lo-fi の両方に入る曲はラップの色")
    凡.legend(loc="center", fontsize=11, frameon=False)
    fig.subplots_adjust(hspace=0.42)
    fig.suptitle(f"M05 の13人（実験2）一人ずつ：課題1 → 課題2 の AIが見せた曲（PCA の地図、{A印}）\n"
                 "並び＝ア の変化の小さい順（左上ほど縮んだ）。題の赤字＝ア で縮んだ人。★＝イ で縮んだ4人（結論2の4人）。"
                 "下の段の数字＝予想のジャンルの曲の割合（課題1→課題2）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=4.5)
    fig.savefig(先 / "図4_PCA_M05の13人_一人ずつ.png", dpi=100)
    plt.close(fig)


def 図_矢印(R: dict, 先: Path) -> None:
    """PCA：13人の重心の動き（課題1 → 課題2）。縮んだ人を太く。予想のジャンルの中心を星で。"""
    import 実験1_一人ずつPCAに描く as P
    w, B = R["w"], R["d"]["B"]
    m = w[w.群 == "M05"]
    fig, axs = plt.subplots(2, 1, figsize=(20, 23))
    for ax, 差 in zip(axs, ["差ア", "差イ"]):
        P.下じき(ax, B)
        予想の印(ax, R)
        小 = set(縮んだ人(w, 差))
        for _, r in m.iterrows():
            a = np.array([r.重心_第1軸_課題1, r.重心_第2軸_課題1])
            b = np.array([r.重心_第1軸_課題2, r.重心_第2軸_課題2])
            縮 = r.participant_id in 小
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=縮色 if 縮 else "#7a7a7a",
                                                  lw=3 if 縮 else 1.3, alpha=0.95 if 縮 else 0.7), zorder=8)
            ax.text(b[0], b[1] - 0.07, f"{r.participant_id}（{r[差]:+.2f}）", fontsize=8.5,
                    color=縮色 if 縮 else "#555", ha="center", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        ax.set_xlim(-3.0, 1.6)
        ax.set_ylim(-2.0, 0.7)
        for t in ax.texts:
            t.set_clip_on(True)
        ax.set_title(f"{定義名[差[-1]]}で縮んだ {len(小)}人を赤い太い矢印に\n"
                     f"矢印＝その人の、AIが見せた曲の重心の動き（課題1 → 課題2）", fontsize=11)
    fig.suptitle(f"結論2（PCA）　分散が縮んだ人は、予想のジャンル（ラップ・クラシック/ヴァイオリン・lo-fi）の側へ動いたか\n"
                 f"M05 の13人（実験2）。星と一点鎖線＝そのジャンルの全曲の中心と広がり（1標準偏差）。地図の真ん中から左下だけを拡大。{A印}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(先 / "図5_PCA_重心の動きと予想のジャンル.png", dpi=110)
    plt.close(fig)


def 図_散布(R: dict, 先: Path) -> None:
    """グラフ：横＝分散の変化、縦＝課題2の予想のジャンルの割合。課題1の割合を薄く添える。"""
    w = R["w"]
    m = w[w.群 == "M05"]
    fig, axs = plt.subplots(1, 3, figsize=(21, 7), sharey=True)
    for ax, 差, 横 in zip(axs, ["差ア", "差イ", "差区画"],
                         [定義名["ア"], 定義名["イ"], "U-Matrix：回ごとの区画の数の変化"]):
        for _, r in m.iterrows():
            x = r[差]
            一, 二 = r.予想3つ_課題1, r.予想3つ_課題2
            主 = max(R["TARGETS"], key=lambda n: r[n + "_課題2"])
            色 = 予想色[主] if 二 > 0 else "#999"
            ax.plot([x, x], [一, 二], color="#bbb", lw=1, zorder=1)
            ax.scatter(x, 一, s=40, facecolor="white", edgecolor="#888", zorder=2)
            ax.scatter(x, 二, s=110, color=色, edgecolor="black", zorder=3)
            ax.text(x, 二 + 0.025, r.participant_id, fontsize=7.5, ha="center")
        ax.axvline(0, color="black", lw=0.8)
        ax.axvspan(m[差].min() - 0.15, 0, color=縮色, alpha=0.06)
        ax.set_xlabel(f"課題2 − 課題1（左ほど縮んだ）\n{横}")
        ax.set_title(f"縮んだ人 {int((m[差] < 0).sum())}/13", fontsize=11)
        ax.grid(alpha=0.25)
        枠(ax)
    axs[0].set_ylabel("AIが見せた曲のうち、予想の3つのジャンルのどれかに入る曲の割合")
    for n, c in 予想色.items():
        axs[2].scatter([], [], color=c, s=90, edgecolor="black", label=f"課題2の割合（いちばん多いのが {n}）")
    axs[2].scatter([], [], color="#999", s=90, edgecolor="black", label="課題2の割合（予想のジャンルなし）")
    axs[2].scatter([], [], s=40, facecolor="white", edgecolor="#888", label="同じ人の課題1の割合")
    fig.legend(*axs[2].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=10, frameon=False)
    fig.suptitle(f"結論2（グラフ）　分散が縮んだ人ほど、予想のジャンルの曲を多く見せられたか　M05 の13人（実験2）　{A印}",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(先 / "図6_グラフ_分散の変化と予想のジャンルの割合.png", dpi=120)
    plt.close(fig)


def 図_Uマトリクス(R: dict, 先: Path) -> None:
    """U-Matrix：M05 の13人を1枚ずつ。課題1（灰）と課題2（色）の曲が入った区画。距離は使わない。"""
    import Uマトリクス_下じき as U
    d, w, g = R["d"], R["w"], R["g"]
    Mu = d["Mu"]
    P = Mu["位置"]
    曲の場所 = P[Mu["割当"]]
    濃 = np.ones((len(P), 4))
    濃[:, :3] = 0.88
    ます予想 = {}
    for i, n in R["曲予想"].items():                # 予想のジャンルの曲がいちばん多います目をうすく塗る
        ます予想.setdefault(int(Mu["割当"][i]), []).append(n)
    for ます, ns in ます予想.items():
        if Mu["数"][ます] and len(ns) / Mu["数"][ます] >= 0.3:
            n = max(set(ns), key=ns.count)
            濃[ます] = matplotlib.colors.to_rgba(予想色[n], 0.55)
    m = w[w.群 == "M05"].sort_values("差ア")
    四 = set(縮んだ人(w, "差イ"))
    rng = np.random.default_rng(k.種)
    fig, axs = plt.subplots(3, 5, figsize=(34, 16))
    for ax, (_, r) in zip(axs.flat, m.iterrows()):
        U.下じき(ax, Mu, 色=濃, 名前つき=False, 大きさ=16)
        for 課 in ("task1", "task2"):
            x = g[(g.participant_id == r.participant_id) & (g.task == 課)].iloc[0]
            j = sorted(set(x.番号たち))
            xy = 曲の場所[j] + rng.normal(0, 0.35, (len(j), 2))
            if 課 == "task1":
                ax.scatter(xy[:, 0], xy[:, 1], s=30, color="#6a6a6a", edgecolor="none", zorder=4)
            else:
                色 = [予想色.get(R["曲予想"].get(i), "#d62728") for i in j]
                ax.scatter(xy[:, 0], xy[:, 1], s=60, c=色, edgecolor="black", linewidths=0.6, zorder=5)
        ax.set_title(f"{'★ ' if r.participant_id in 四 else ''}{r.participant_id}　回ごとの区画の数 "
                     f"{r.回ごとの区画の数_課題1:.2f}→{r.回ごとの区画の数_課題2:.2f}（{r.差区画:+.2f}）\n"
                     f"ア {r.差ア:+.2f}　イ {r.差イ:+.2f}", fontsize=9.5, color=縮色 if r.差ア < 0 else "black")
    for ax in list(axs.flat)[len(m):]:
        ax.axis("off")
    凡 = axs.flat[len(m)]
    for n, c in 予想色.items():
        凡.scatter([], [], color=c, s=70, edgecolor="black", label=f"課題2の曲：{n}")
        凡.scatter([], [], marker="h", color=matplotlib.colors.to_rgba(c, 0.35), s=150,
                  label=f"色のます＝{n}の曲が3割以上のます")
    凡.scatter([], [], color="#d62728", s=70, edgecolor="black", label="課題2の曲：それ以外")
    凡.scatter([], [], color="#8a8a8a", s=30, label="課題1の曲")
    凡.legend(loc="center", fontsize=11, frameon=False)
    fig.suptitle("M05 の13人（実験2）一人ずつ：U-Matrix の上の、AIが見せた曲（課題1＝灰、課題2＝色）　"
                 f"{A印}\n曲は入ったます目に置いた（重ならないよう少しずらした）。区画の所属だけを使い、地図の上の距離は使わない。"
                 "並び・赤字・★は PCA の一人ずつの図と同じ", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(先 / "図7_Uマトリクス_M05の13人_一人ずつ.png", dpi=95)
    plt.close(fig)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--結合", type=Path, required=True)
    a.add_argument("--出力", type=Path, required=True)
    a.add_argument("--一人ずつの表", type=Path, default=None)
    p = a.parse_args()
    p.出力.mkdir(parents=True, exist_ok=True)
    R = 用意(p.結合)
    w = R["w"]
    図_対の線(R, p.出力)
    図_実験1の図6の形(R, p.出力)
    図_実験1の図6の形_4人(R, p.出力)
    図_円(R, p.出力)
    図_一人ずつのPCA(R, p.出力)
    図_矢印(R, p.出力)
    図_散布(R, p.出力)
    図_Uマトリクス(R, p.出力)
    ま = []
    for 群, x in w.groupby("群"):
        for 差 in ("差ア", "差イ", "差区画"):
            ま.append({"群": 群, "測り方": 差, "人数": len(x), "広がった人": int((x[差] > 0).sum()),
                      "縮んだ人": int((x[差] < 0).sum()), "平均の変化": x[差].mean(), "中央値の変化": x[差].median()})
    pd.DataFrame(ま).to_csv(p.出力 / "群ごとのまとめ.csv", index=False, encoding="utf-8-sig")
    if p.一人ずつの表:
        p.一人ずつの表.parent.mkdir(parents=True, exist_ok=True)
        w.to_csv(p.一人ずつの表, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(ま).round(3).to_string())
    for 差 in ("差ア", "差イ"):
        print(差, "で縮んだ M05:", 縮んだ人(w, 差))


if __name__ == "__main__":
    main()
