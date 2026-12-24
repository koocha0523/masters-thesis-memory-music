"""実験2の仮説2の2つの結果を、課題2だけの値で見る図。2026-12-15 作成。

  → `実験2_仮説2の図.py`（課題2 − 課題1 の変化で見る図）を、課題2の値そのもので作り直した。

どの図も「B 人どうしの隔たり（寄る先）」の図。広がり（A）は扱わない。
群：メモリなし＝実験1のメモリなしの26人の課題2／M05＝実験2の13人の課題2（M05 のメモリが働いた課題）。
割合＝その人の課題2でAIが見せた曲（同じ曲も数える）のうちの割合。一人1つの値にしてから群を比べる。
12/01 に宣言した比べは「課題2 − 課題1」なので、ここに書く p は目安（宣言した比べではない）。
U-Matrix は区画の所属だけを使い、地図の上の距離は使わない。

使い方（分析の道具のフォルダで）
  uv run python 実験2_仮説2の図_課題2だけ.py \
      --結合 ../書き出し/実験2_図用_実験1メモリなしと結合_20261213_1907 \
      --出力 ../実験2_本分析_2026-12-14以降/仮説2の図 \
      --一人ずつの表 ../実験2_本分析_2026-12-14以降/参加者ごと_Gitに入れない/仮説2_課題2_M05の13人_区画ごとの割合.csv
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
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from scipy import stats  # noqa: E402

import 手法_共通 as k  # noqa: E402
import 実験2_仮説1の図 as H  # noqa: E402
import 実験2_仮説2の図 as G  # noqa: E402
import Uマトリクス_下じき as U  # noqa: E402
import 実験2_UMATに全曲を置く as A  # noqa: E402

B印 = G.B印
群の名 = {"なし": "メモリなし（実験1の26人）の課題2", "M05": "M05（実験2の13人）の課題2"}
群の色, 二つ, FOLK, 色 = G.群の色, G.二つ, G.FOLK, G.色
目安 = "p は目安（12/01 に宣言した比べは課題2 − 課題1 の変化）"


# ---------------------------------------------------------------- 共通
def 群の点(ax, P: pd.DataFrame, 列: str, 題: str, p: dict, 単位: str = "割合") -> None:
    """課題2の値を一人1点で並べ、群の平均と95%の幅を添える。"""
    rng = np.random.default_rng(k.種)
    for i, 群 in enumerate(["なし", "M05"]):
        v = P.loc[P.群 == 群, 列].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, color=群の色[群], alpha=0.7, s=40, zorder=3)
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ax.errorbar(i + 0.27, m, yerr=1.96 * se, fmt="D", color="black", ms=8, capsize=6, lw=2, zorder=4)
        ax.text(i + 0.36, m, f"平均 {m:.3f}\n0 より多い人 {int((v > 1e-9).sum())}/{len(v)}", va="center", fontsize=9.5)
    ax.set_xticks([0, 1], [群の名[g] for g in ["なし", "M05"]])
    ax.set_xlim(-0.4, 1.95)
    ax.set_ylim(bottom=-0.02)
    ax.set_ylabel(f"{題}の{単位}（課題2でAIが見せた曲）")
    ax.set_title(f"{題}：一人1点（菱形と線＝平均と95%の幅）\n{G.p文(p)}（{目安}）", fontsize=10)
    G.枠(ax)


def 大きさ(ax, R: dict) -> float:
    """ます目が隙間なく並ぶ大きさ。先に軸の範囲を決めてから測る。"""
    Mu = R["d"]["Mu"]
    U.下じき(ax, Mu, 色=np.zeros((len(Mu["位置"]), 3)), 名前つき=False, 大きさ=1)
    ax.collections[-1].remove()
    return A.ますの大きさ(ax, Mu)


def 順に塗る(ax, R: dict, 値: np.ndarray, 上: float, 大: float | None = None, だけ: list[int] | None = None) -> None:
    """区画ごとの割合（0〜上）で、白→赤茶に塗る。だけ＝塗る区画（ほかはうすい灰）。"""
    Mu = R["d"]["Mu"]
    c = plt.get_cmap("YlOrRd")(Normalize(0, 上)(np.clip(値[Mu["札"]], 0, 上)) * 0.9)
    c[値[Mu["札"]] <= 1e-9] = (0.97, 0.97, 0.97, 1.0)
    if だけ is not None:
        c[~np.isin(Mu["札"], だけ)] = (0.9, 0.9, 0.9, 1.0)
    U.下じき(ax, Mu, 色=c, 名前つき=False, 大きさ=大 or 大きさ(ax, R))


点の色 = {"なし": "#111111", "M05": "#1b7837"}   # 曲の点（地図の黄〜赤の上で見えるよう、M05 は緑）


def 課題2の曲(R: dict, 群: str | None = None, pid: str | None = None) -> np.ndarray:
    """課題2でAIが見せた曲の番号（同じ曲も数える）。群か一人を選ぶ。"""
    g = R["g"]
    x = g[g.task == "task2"]
    x = x[x.群 == 群] if 群 else x[x.participant_id == pid]
    return np.concatenate(list(x.番号たち)).astype(int)


def 点を打つ(ax, R: dict, j: np.ndarray, 色: str, 一曲: float | None = None, 割合で: float | None = None,
           白抜き: bool = False) -> None:
    """曲が入ったます目に丸を打つ。大きさ＝そのます目の曲の数（一曲＝1曲あたりの大きさ）か、群の中の割合（割合で＝割合1あたりの大きさ）。"""
    Mu = R["d"]["Mu"]
    n = np.bincount(Mu["割当"][j], minlength=len(Mu["位置"]))
    い = n > 0
    s = (n[い] * 一曲) if 一曲 else (n[い] / n.sum() * 割合で)
    kw = dict(facecolors="none", edgecolors=色, linewidths=1.3) if 白抜き else dict(color=色, edgecolor="white", linewidths=0.6)
    ax.scatter(Mu["位置"][い, 0], Mu["位置"][い, 1], s=s + 6, alpha=0.8, zorder=7, **kw)


# ---------------------------------------------------------------- 結果1
def 図1_グラフ(R: dict, 先: Path) -> dict:
    P = R["P"]
    fig, axs = plt.subplots(1, 2, figsize=(19, 8))
    out = {}
    for ax, n in zip(axs, 二つ):
        out[n] = G.比べ(P[P.群 == "M05"][f"{n}_2"].to_numpy(), P[P.群 == "なし"][f"{n}_2"].to_numpy())
        群の点(ax, P, f"{n}_2", H.予想の略[n], out[n])
    fig.suptitle("結果1（グラフ、課題2だけ）　クラシック・ヴァイオリンは課題2の割合に群の差は見られなかった。"
                 "ラップは M05 のほうが多く、3つの検定のうち2つが 0.05 を下回った（Welch は下回らない）\n"
                 "ただしラップが多かった M05 の人のうち2人は、課題1（メモリなし）でもラップが多かった。"
                 f"点＝一人の課題2の割合（灰＝メモリなし、赤＝M05）。{B印}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(先 / "図1_グラフ_ラップとヴァイオリンの割合_課題2.png", dpi=110)
    plt.close(fig)
    return out


def 図2_PCA(R: dict, 先: Path) -> None:
    import 実験1_一人ずつPCAに描く as Pk
    P, B = R["P"], R["d"]["B"]
    fig, axs = plt.subplots(1, 2, figsize=(24, 10))
    for ax, 群 in zip(axs, ["なし", "M05"]):
        Pk.下じき(ax, B)
        for n in 二つ:
            c, S, 数 = R["予想の点"][n]
            G.楕円(ax, c, S, H.予想色[n], f"{H.予想の略[n]}の曲（{数}曲）の中心")
        x = P[P.群 == 群]
        for _, r in x.iterrows():
            ra, vi = r["ラップ_2"], r["クラシック・ヴァイオリン_2"]
            c = H.予想色["ラップ"] if ra >= 0.1 and ra >= vi else H.予想色["クラシック・ヴァイオリン"] if vi >= 0.1 else "#777"
            ax.scatter(*r.c2, s=110, color=c, edgecolor="black", zorder=8)
        m = np.stack(x.c2).mean(0)
        ax.scatter(*m, marker="X", s=380, color="black", edgecolor="white", zorder=9)
        ax.text(m[0], m[1] - 0.13, "群の平均", fontsize=10, ha="center", fontweight="bold", zorder=9)
        数r = int((x["ラップ_2"] >= 0.1).sum())
        数v = int((x["クラシック・ヴァイオリン_2"] >= 0.1).sum())
        ax.set_xlim(-3.0, 1.8)
        ax.set_ylim(-2.4, 0.9)
        for t in ax.texts:
            t.set_clip_on(True)
        ax.set_title(f"{群の名[群]}\nラップが課題2の曲の1割以上の人 {数r}/{len(x)}（オレンジ）・"
                     f"クラ・ヴァイオリンが1割以上の人 {数v}/{len(x)}（紫）", fontsize=11)
    fig.suptitle("結果1（PCA、課題2だけ）　課題2でAIが見せた曲の重心（一人1点）。点がラップやクラシック・ヴァイオリンの側へ集まってはいない\n"
                 "点の色＝そのジャンルが課題2の曲の1割以上（灰＝どちらも1割未満）、×＝群の平均。星と一点鎖線＝そのジャンルの曲の中心と広がり（1標準偏差）。"
                 f"地図の左下を拡大。PCA ではラップとクラシックが第1軸のほぼ両端にある。{B印}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(先 / "図2_PCA_ラップとヴァイオリン_課題2.png", dpi=105)
    plt.close(fig)


def 図_U群(R: dict, 先: Path, 名前: str, 札たち: list[int], 太い: set[int], 題: str, 輪: bool) -> None:
    """2つの群の課題2の区画ごとの割合（一人ずつの割合の平均）と、その差。"""
    P = R["P"]
    平 = {g: np.stack(P[P.群 == g].割合2).mean(0) for g in ["なし", "M05"]}
    ある = {g: (np.stack(P[P.群 == g].割合2) > 1e-9).sum(0) for g in ["なし", "M05"]}
    上 = 0.4
    fig, axs = plt.subplots(2, 2, figsize=(30, 19))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.01, wspace=0.03, hspace=0.08)
    for ax, k群 in zip(axs.flat, ["なし", "M05", "差"]):
        v = 平["M05"] - 平["なし"] if k群 == "差" else 平[k群]
        if k群 == "差":
            G.ます目に塗る(ax, R, v, 0.12, 大きさ(ax, R), だけ=札たち if 輪 else None)
        else:
            順に塗る(ax, R, v, 上, だけ=札たち if 輪 else None)
        if 輪:
            G.予想の輪(ax, R)
        for 群 in (["なし", "M05"] if k群 == "差" else [k群]):
            点を打つ(ax, R, 課題2の曲(R, 群), 点の色[群], 割合で=4000, 白抜き=(k群 == "差" and 群 == "なし"))
        for b in 札たち:
            n = R["名"][b].replace("／", "／\n")
            文 = (f"{n}\n差 {v[b]:+.3f}" if k群 == "差" else
                 f"{n}\n{v[b]:.3f}（入った人 {ある[k群][b]}/{int((P.群 == k群).sum())}）")
            G.区画の札(ax, R, b, 文, b in 太い)
        ax.set_title({"なし": 群の名["なし"], "M05": 群の名["M05"], "差": "差（M05 − メモリなし）"}[k群]
                     + "：区画ごとの、課題2でAIが見せた曲の割合（一人ずつの割合の平均）", fontsize=14)
    凡 = axs[1, 1]
    凡.axis("off")
    for 地, cm, nm, 文 in [(0.62, "YlOrRd", Normalize(0, 上), f"割合（白＝0、濃いほど多い。{上} で頭打ち）"),
                          (0.30, "RdBu_r", TwoSlopeNorm(0, -0.12, 0.12), "差（赤＝M05 のほうが多い、青＝少ない。±0.12 で頭打ち）")]:
        cax = 凡.inset_axes([0.08, 地, 0.84, 0.05])
        fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=nm), cax=cax, orientation="horizontal").set_label(文, fontsize=12)
    if 輪:
        for n in 二つ:
            凡.scatter([], [], s=200, marker="h", facecolors="none", edgecolors=H.予想色[n],
                      linewidths=2, label=f"輪＝{n}の曲（カフェの曲）が3割以上のます")
        凡.scatter([], [], s=200, marker="h", color=(0.9, 0.9, 0.9), label="灰のます＝札のない区画（この図では塗らない）")
    for 群 in ["なし", "M05"]:
        凡.scatter([], [], s=120, color=点の色[群], edgecolor="white",
                  label=f"点＝{群の名[群]}でAIが見せた曲（丸が大きいほど、そのます目の曲が多い）")
    凡.scatter([], [], s=120, facecolors="none", edgecolors=点の色["なし"], linewidths=1.3,
              label="差の地図では、メモリなしの曲を白抜き、M05 の曲を緑で重ねた")
    凡.legend(loc="upper center", fontsize=13, frameon=False)
    fig.suptitle(題 + f"\n区画の所属だけを使い、地図の上の距離は使わない。{B印}", fontsize=16)
    fig.savefig(先 / 名前, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- 結果2
def 図4_グラフ(R: dict, 先: Path) -> dict:
    P, 名 = R["P"], R["名"]
    fig = plt.figure(figsize=(19, 13))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.8])
    p = G.比べ(P[P.群 == "M05"].folk2.to_numpy(), P[P.群 == "なし"].folk2.to_numpy())
    群の点(fig.add_subplot(gs[0]), P, "folk2", "folk／indie folk の区画", p)
    ax = fig.add_subplot(gs[1])
    数 = {}
    for i, 群 in enumerate(["なし", "M05"]):
        x = P[P.群 == 群].一位2.map(名).value_counts()
        左 = 0.0
        for n, c in sorted(x.items(), key=lambda t: (t[0] != FOLK, -t[1], t[0])):
            w = c / len(P[P.群 == 群])
            ax.barh(i, w, left=左, color=色(n), edgecolor="white", height=0.6)
            ax.text(左 + w / 2, i, f"{n.replace('／', '／' + chr(10))}\n{c}人", ha="center", va="center",
                    fontsize=8.5, color="white", fontweight="bold")
            左 += w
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
    G.枠(ax)
    fig.suptitle("結果2（グラフ、課題2だけ）　M05 の課題2では、メモリなしの課題2より folk／indie folk の曲が少なかった\n"
                 f"上：一人1点の folk の割合。下：課題2の1位の区画。予想していなかった観察なので、確かめた結果としては書かない。{B印}",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(先 / "図4_グラフ_folkの割合と1位の区画_課題2.png", dpi=110)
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
        ax.scatter(Y[j, 0] + rng.normal(0, 0.015, len(j)), Y[j, 1] + rng.normal(0, 0.015, len(j)),
                   s=16, c=[色(名[b]) for b in 区画[j]], alpha=0.75, edgecolor="none", zorder=4)
        f = Y[区画 == R["番"][FOLK]]
        G.楕円(ax, f.mean(0), np.cov(f.T), G.区画の色[FOLK], f"folk／indie folk の区画の全曲（{len(f)}曲）の中心")
        for _, r in P[P.群 == 群].iterrows():
            ax.scatter(*r.c2, s=120, color=色(名[r.一位2]), edgecolor="black", lw=1.4, zorder=9)
        数 = int((P[P.群 == 群].一位2.map(名) == FOLK).sum())
        ax.set_xlim(-3.0, 1.8)
        ax.set_ylim(-2.4, 0.9)
        for t in ax.texts:
            t.set_clip_on(True)
        ax.set_title(f"{群の名[群]}　1位の区画が folk の人 {数}/{len(P[P.群 == 群])}", fontsize=12)
    for n, cc in list(G.区画の色.items()) + [("その他の区画", G.その他の色)]:
        axs[1].scatter([], [], s=70, color=cc, edgecolor="black", label=n)
    axs[1].legend(loc="upper right", fontsize=10, title="色＝区画", framealpha=0.9)
    fig.suptitle("結果2（PCA、課題2だけ）　小さな点＝課題2でAIが見せた曲（色＝その曲の区画）。黒い縁の大きな点＝一人の課題2の重心、色＝その人の1位の区画\n"
                 "メモリなしは茶（folk）にまとまり、M05 は色がばらばら。ただし folk の区画は PCA の上で広く、"
                 f"ほかの区画と重なるので、区画の違いは U-Matrix の図のほうが見やすい。地図の左下を拡大。{B印}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(先 / "図5_PCA_folkと寄った先_課題2.png", dpi=105)
    plt.close(fig)


def 札(ax, R: dict, b: int, 文: str, 字: float = 10) -> None:
    """区画の札。地図の端では内側へ寄せ、前の札と重なるなら上下にずらす（図7用）。"""
    Mu = R["d"]["Mu"]
    c = Mu["位置"][Mu["札"] == b].mean(axis=0).copy()
    x0, x1 = ax.get_xlim()
    ha = "right" if c[0] > x1 - 9 else "left" if c[0] < x0 + 9 else "center"
    c[0] = min(c[0], x1 - 0.5) if ha == "right" else max(c[0], x0 + 0.5) if ha == "left" else c[0]
    置いた = ax.__dict__.setdefault("_札の場所", [])
    for _ in range(8):
        if not any(abs(c[0] - q[0]) < 12 and abs(c[1] - q[1]) < 6 for q in 置いた):
            break
        c = c + np.array([0, 6.0 if c[1] < 25 else -6.0])
    置いた.append(c)
    縁 = 色(R["名"][b])
    ax.text(c[0], c[1], 文, ha=ha, va="center", fontsize=字, fontweight="bold", color=縁, zorder=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=縁, lw=1.6, alpha=0.9))


def 図7_U一人ずつ(R: dict, 先: Path) -> None:
    """上に2つの群をまとめた大きな地図、下に M05 の13人。どの地図にも、課題2でAIが見せた曲の点を打つ。"""
    P, 名, 番 = R["P"], R["名"], R["番"]
    m = P[P.群 == "M05"].sort_values("folk2")
    fig = plt.figure(figsize=(34, 31))
    外 = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.75], left=0.01, right=0.99, top=0.93, bottom=0.05, hspace=0.08)
    上 = 外[0].subgridspec(1, 2, wspace=0.03)
    下 = 外[1].subgridspec(3, 5, wspace=0.04, hspace=0.2)
    for i, 群 in enumerate(["M05", "なし"]):
        ax = fig.add_subplot(上[i])
        x = P[P.群 == 群]
        v = np.stack(x.割合2).mean(0)
        順に塗る(ax, R, v, 0.5)
        点を打つ(ax, R, 課題2の曲(R, 群), 点の色[群], 割合で=6000)
        for b in [番[FOLK]] + [int(b) for b in np.argsort(-v) if b != 番[FOLK]][:4]:
            札(ax, R, b, f"{名[b].replace('／', '／' + chr(10))}\n{v[b]:.2f}", 13)
        ax.set_title(f"【まとめ】{群の名[群]}（{len(x)}人）　地の色＝一人ずつの割合の平均、点＝AIが見せた {len(課題2の曲(R, 群))}曲\n"
                     "札＝folk と、ほかに多い4区画", fontsize=15, fontweight="bold",
                     color=G.群の色[群] if 群 == "M05" else "black")
    for k, (_, r) in enumerate(m.iterrows()):
        ax = fig.add_subplot(下[k // 5, k % 5])
        順に塗る(ax, R, r.割合2, 0.5)
        点を打つ(ax, R, 課題2の曲(R, pid=r.participant_id), 点の色["M05"], 一曲=22)
        札(ax, R, 番[FOLK], f"folk {r.folk2:.2f}")
        b = int(r.一位2)
        if b != 番[FOLK]:
            札(ax, R, b, f"{名[b].replace('／', '／' + chr(10))}\n{r.割合2[b]:.2f}")
        ax.set_title(f"{r.participant_id}（課題2 カフェ{r.カフェ}）　{len(課題2の曲(R, pid=r.participant_id))}曲\n"
                     f"1位の区画：{名[b]}（{r.割合2[b]:.2f}）", fontsize=11)
    cax = fig.add_axes([0.62, 0.11, 0.33, 0.012])
    fig.colorbar(plt.cm.ScalarMappable(cmap="YlOrRd", norm=Normalize(0, 0.5)), cax=cax, orientation="horizontal").set_label(
        "地の色＝課題2の曲の割合（白＝0、濃いほど多い。0.5 で頭打ち）\n点＝AIが見せた曲（丸が大きいほど、そのます目の曲が多い。緑＝M05、黒＝メモリなし）",
        fontsize=12)
    fig.suptitle("結果2（U-Matrix、課題2だけ）　上＝群のまとめ（左 M05 の13人、右 メモリなしの26人）、下＝M05 の一人ずつ（folk が少ない順）\n"
                 "M05 の1位の区画は人によって違う。区画の所属だけを使い、地図の上の距離は使わない。"
                 f"{B印}", fontsize=17)
    fig.savefig(先 / "図7_Uマトリクス_M05の13人_課題2の区画.png", dpi=80)
    plt.close(fig)


def 図8_表(R: dict, 先: Path) -> pd.DataFrame:
    P, 名, 番 = R["P"], R["名"], R["番"]
    m = P[P.群 == "M05"].sort_values("folk2")
    D = np.stack(m.割合2)
    列 = [番[FOLK]] + [b for b in np.argsort(-D.max(0)) if b != 番[FOLK] and D[:, b].max() >= 0.15]
    T = np.vstack([D, D.mean(0), np.stack(P[P.群 == "なし"].割合2).mean(0)])[:, 列]
    行名 = list(m.participant_id) + ["M05 の平均", "メモリなしの平均"]
    fig, ax = plt.subplots(figsize=(2.0 + 1.25 * len(列), 1.5 + 0.55 * len(行名)))
    ax.imshow(T, cmap="YlOrRd", norm=Normalize(0, 0.6), aspect="auto")
    for i in range(T.shape[0]):
        for jj in range(T.shape[1]):
            if T[i, jj] >= 0.005:
                ax.text(jj, i, f"{T[i, jj]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if T[i, jj] > 0.4 else "black")
    ax.axhline(len(m) - 0.5, color="black", lw=2)
    ax.set_xticks(range(len(列)), [名[b].replace("／", "／\n") for b in 列], fontsize=8.5)
    ax.set_yticks(range(len(行名)), 行名, fontsize=9.5)
    ax.set_title("結果2（表の図、課題2だけ）　M05 の13人：区画ごとの、課題2でAIが見せた曲の割合\n"
                 f"左端＝folk、右＝だれか一人でも 0.15 以上の区画。多い区画は人によって違う。{B印}", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(先 / "図8_グラフ_M05の13人_課題2の区画ごとの割合.png", dpi=120)
    plt.close(fig)
    return pd.DataFrame(T, index=行名, columns=[名[b] for b in 列])


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--結合", type=Path, required=True)
    a.add_argument("--出力", type=Path, required=True)
    a.add_argument("--一人ずつの表", type=Path, default=None, help="一人ずつの表の置き場所（Git に入れないフォルダ）")
    p = a.parse_args()
    p.出力.mkdir(parents=True, exist_ok=True)
    R = G.用意(p.結合)
    番, P = R["番"], R["P"]
    p1 = 図1_グラフ(R, p.出力)
    図2_PCA(R, p.出力)
    予想の区画 = []
    for n in 二つ:
        b = pd.Series([R["d"]["区画"][i] for i, t in R["曲予想"].items() if t == n]).value_counts()
        予想の区画 += [int(x) for x in b.index[:2]]
    図_U群(R, p.出力, "図3_Uマトリクス_ラップとヴァイオリンの区画_課題2.png", 予想の区画, set(予想の区画),
          "結果1（U-Matrix、課題2だけ）　ラップ・クラシック/ヴァイオリンの曲がいちばん多く入った4区画（札）の、課題2の割合\n"
          "輪＝ラップ・ヴァイオリンの曲が3割以上のます。ラップの曲は地図のあちこちに散らばり、札の区画に入るのは一部だけ", True)
    結 = 図4_グラフ(R, p.出力)
    図5_PCA(R, p.出力)
    図_U群(R, p.出力, "図6_Uマトリクス_folkと寄った先_課題2.png", [番[n] for n in G.区画の色 if n in 番], {番[FOLK]},
          "結果2（U-Matrix、課題2だけ）　課題2の folk／indie folk（茶の太い札）は、メモリなしで多く、M05 で少ない。"
          "M05 で多い区画は小さく、いくつにも分かれる", False)
    図7_U一人ずつ(R, p.出力)
    T = 図8_表(R, p.出力)
    if p.一人ずつの表:
        p.一人ずつの表.parent.mkdir(parents=True, exist_ok=True)
        T.to_csv(p.一人ずつの表, encoding="utf-8-sig")
    for n in 二つ:
        print(n, P.groupby("群")[f"{n}_2"].mean().round(4).to_dict(), {x: round(v, 4) for x, v in p1[n].items()})
    print("folk2", P.groupby("群").folk2.mean().round(4).to_dict(), {x: round(v, 4) for x, v in 結["p"].items()},
          "Fisher", round(結["Fisher"], 4), 結["数"])
    平 = {g: np.stack(P[P.群 == g].割合2).mean(0) for g in ["なし", "M05"]}
    d = 平["M05"] - 平["なし"]
    for b in np.argsort(d):
        if abs(d[b]) >= 0.01:
            print(f"  {R['名'][b]}: なし {平['なし'][b]:.3f} M05 {平['M05'][b]:.3f} 差 {d[b]:+.3f}")
    M = P[P.群 == "M05"]
    print("M05 1位:", M.一位2.map(R["名"]).value_counts().to_dict())


if __name__ == "__main__":
    main()
