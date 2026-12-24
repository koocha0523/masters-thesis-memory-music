"""メモリなしと M05 の、AIが見せた全ての曲を U-Matrix の上に置き、どの区画が多い・少ないかを色で見る図。2026-12-15 作成。

どの図も「B 人どうしの隔たり（寄る先）」の図。広がり（A）は扱わない。
群：メモリなし＝実験1のメモリなしの26人／M05＝実験2の13人。
曲：AIが見せた曲を、同じ曲がまた出ても数える（`実験2_仮説2の図.py` の割合と同じ数え方）。
課題：M05 のメモリが働いたのは課題2だけ（課題1はどの人もメモリなし）なので、課題2を主の図にする。
      課題1は、2つの群がもともと同じ所にいたかを見る参考の図にする。課題1と2を合わせた図も作る（`--合わせる`）。
U-Matrix は区画（ジャンルのおおよその領域）の所属だけを使い、地図の上の距離は使わない。
図は群の全曲をまとめた割合。一人ずつの重みをそろえた割合（一人ずつの割合の平均）も表に書き、向きが同じかを確かめる。

使い方（分析の道具のフォルダで）
  uv run python 実験2_UMATに全曲を置く.py \
      --結合 ../書き出し/実験2_図用_実験1メモリなしと結合_20261213_1907 \
      --出力 ../実験2_本分析_2026-12-14以降/仮説2の図/全曲をUMATに置く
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
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

import 実験2_仮説2の図 as G2  # noqa: E402
import Uマトリクス_下じき as U  # noqa: E402

B印 = G2.B印
群の名 = G2.群の名
群の色 = G2.群の色
点の色 = {"なし": "#111111", "M05": "#d62728"}   # 地図の灰色の尾根と見分けるため、メモリなしは黒
幅 = 0.10                     # 差の色の頭打ち（割合の差 ±0.10）
札の下限 = 0.02               # 差の地図に札を書く区画：差の大きさがこれ以上
置く札の下限 = 0.03           # 分布の地図に札を書く区画：どちらかの群で割合がこれ以上
課題の名 = {"task1": "課題1（どちらの群もメモリなし）", "task2": "課題2（メモリなし ／ M05）", "両方": "課題1と課題2を合わせた全部"}


# ---------------------------------------------------------------- 下じき
def 尾根の色(Mu: dict, 地: np.ndarray, 強さ: float = 0.78) -> np.ndarray:
    """地の色（n×3）に、尾根（U の高い所）を濃い灰で重ねる。対話を見る道具の U-Matrix と同じ決め方。"""
    Uh = Mu["U"].astype(float)
    q50, q97 = np.percentile(Uh, 50), np.percentile(Uh, 97)
    尾根 = np.clip((Uh - q50) / (q97 - q50), 0, 1) ** 1.3
    濃 = np.array([0.23, 0.24, 0.26])
    return 地 * (1 - 強さ * 尾根[:, None]) + 濃 * 強さ * 尾根[:, None]


def 区画の地の色(Mu: dict) -> np.ndarray:
    うす = U.区画のうすい色(Mu)
    return 1 - うす[:, 3:4] * (1 - うす[:, :3])            # 白の上に重ねた色


def 境の線(ax, Mu: dict) -> None:
    """区画の境に白い線。"""
    P, 札 = Mu["位置"], Mu["札"]
    rr = 1 / np.sqrt(3)
    線 = []
    for i, j in Mu["組"]:
        d = P[j] - P[i]
        L = float(np.hypot(*d))
        if 札[i] == 札[j] or L > 1.2:
            continue
        mid, n = (P[i] + P[j]) / 2, np.array([-d[1], d[0]]) / L * rr / 2
        線.append([mid - n, mid + n])
    ax.add_collection(LineCollection(線, colors="white", linewidths=0.9, zorder=2))


def ますの大きさ(ax, Mu: dict) -> float:
    """ます目どうしが隙間なく並ぶ六角形の大きさ（点の2乗）。軸の幅から決める。"""
    P = Mu["位置"]
    fig = ax.figure
    fig.canvas.draw()
    幅pt = ax.get_window_extent().width * 72 / fig.dpi
    高pt = ax.get_window_extent().height * 72 / fig.dpi
    一 = min(幅pt / (np.ptp(P[:, 0]) + 2), 高pt / (np.ptp(P[:, 1]) + 2))   # 1 目盛りの長さ（点）
    return (一 * 1.16) ** 2


def 地図(ax, Mu: dict, 地: np.ndarray, 強さ: float = 0.78) -> None:
    U.下じき(ax, Mu, 色=np.zeros((len(Mu["位置"]), 3)), 名前つき=False, 大きさ=1)   # 軸の範囲を決める
    ax.collections[-1].remove()
    U.下じき(ax, Mu, 色=np.clip(尾根の色(Mu, 地, 強さ), 0, 1), 名前つき=False, 大きさ=ますの大きさ(ax, Mu))
    境の線(ax, Mu)


def 札を置く(ax, Mu: dict, b: int, 文: str, 縁: str, 太: bool = False) -> None:
    """区画の真ん中に札。前の札と重なるなら上下にずらす。"""
    c = Mu["位置"][Mu["札"] == b].mean(axis=0)
    置いた = ax.__dict__.setdefault("_札の場所", [])
    for _ in range(8):
        if not any(abs(c[0] - q[0]) < 12 and abs(c[1] - q[1]) < 4.2 for q in 置いた):
            break
        c = c + np.array([0, 4.4 if c[1] < 25 else -4.4])
    置いた.append(c)
    ax.text(c[0], c[1], 文, ha="center", va="center", fontsize=10.5 if 太 else 9.5,
            fontweight="bold" if 太 else "normal", color="#111", zorder=9, linespacing=1.05,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=縁, lw=2.0 if 太 else 1.0, alpha=0.9))


# ---------------------------------------------------------------- 数
def 群の曲(R: dict, 群: str, 課題: str) -> np.ndarray:
    g = R["g"]
    x = g[g.群 == 群] if 課題 == "両方" else g[(g.群 == 群) & (g.task == 課題)]
    return np.concatenate(list(x.番号たち)).astype(int)


def 一人ずつの平均(R: dict, 群: str, 課題: str) -> np.ndarray:
    g, 区画, nb = R["g"], R["d"]["区画"], R["nb"]
    x = g[g.群 == 群] if 課題 == "両方" else g[(g.群 == 群) & (g.task == 課題)]
    人 = [np.bincount(区画[np.concatenate(list(y.番号たち)).astype(int)], minlength=nb) /
         len(np.concatenate(list(y.番号たち))) for _, y in x.groupby("participant_id")]
    return np.mean(人, axis=0)


def 数える(R: dict, 課題: str) -> dict:
    Mu, 区画, nb = R["d"]["Mu"], R["d"]["区画"], R["nb"]
    out = {}
    for 群 in ["なし", "M05"]:
        j = 群の曲(R, 群, 課題)
        out[群] = {"曲": j, "ます": np.bincount(Mu["割当"][j], minlength=len(Mu["位置"])),
                  "区画": np.bincount(区画[j], minlength=nb) / len(j),
                  "人": int(R["g"][R["g"].群 == 群].participant_id.nunique()),
                  "一人ずつ": 一人ずつの平均(R, 群, 課題)}
    return out


# ---------------------------------------------------------------- 図
def 図_分布(R: dict, N: dict, 課題: str, 先: Path, 名前: str) -> None:
    """2つの群の全曲を、それぞれ U-Matrix の上に置く。丸の大きさ＝そのます目に入った曲の割合。"""
    Mu, 名 = R["d"]["Mu"], R["名"]
    P = Mu["位置"]
    地 = 区画の地の色(Mu)
    最大 = max(N[g]["ます"].max() / N[g]["ます"].sum() for g in N)
    札たち = [b for b in range(R["nb"]) if max(N[g]["区画"][b] for g in N) >= 置く札の下限]
    札たち.sort(key=lambda b: -max(N[g]["区画"][b] for g in N))
    fig, axs = plt.subplots(1, 2, figsize=(30, 11.5))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.10, wspace=0.03)
    for ax, 群 in zip(axs, ["なし", "M05"]):
        地図(ax, Mu, 地, 強さ=0.5)
        n = N[群]["ます"]
        い = n > 0
        割 = n[い] / n.sum()
        ax.scatter(P[い, 0], P[い, 1], s=20 + 900 * 割 / 最大, color=点の色[群], alpha=0.72,
                   edgecolor="white", linewidths=0.9, zorder=5)
        for b in 札たち:
            v = N[群]["区画"][b]
            札を置く(ax, Mu, b, f"{名[b].replace('／', '／' + chr(10))}\n{v * 100:.0f}%", 群の色[群], v >= 0.10)
        曲 = N[群]["曲"]
        ax.set_title(f"{群の名[群]}　{課題の名[課題]}\nAIが見せた曲 {len(曲)}曲（同じ曲も数える。ちがう曲は {len(set(曲))}曲）・"
                     f"曲が入ったます目 {int(い.sum())}", fontsize=14)
    for v, t in [(0.005, "0.5%"), (0.02, "2%"), (最大, f"{最大 * 100:.0f}%")]:
        axs[1].scatter([], [], s=20 + 900 * v / 最大, color="#888", alpha=0.6, edgecolor="white", label=t)
    fig.legend(*axs[1].get_legend_handles_labels(), loc="lower center", ncol=3, title="丸の大きさ＝そのます目の曲の割合",
               fontsize=11, title_fontsize=11, frameon=False, columnspacing=3)
    fig.suptitle(f"U-Matrix の上に、AIが見せた全ての曲を置いた図（{課題の名[課題]}）\n"
                 "丸＝曲が入ったます目（大きいほど多い）。地の色＝区画（ジャンルのおおよその領域）、濃い灰＝尾根（区画を分ける壁）、白い線＝区画の境。"
                 f"札＝どちらかの群で {置く札の下限 * 100:.0f}% 以上の区画と、その群での割合。{B印}", fontsize=14)
    fig.savefig(先 / 名前, dpi=90)
    plt.close(fig)


def 図_差(R: dict, N: dict, 課題: str, 先: Path, 名前: str) -> pd.DataFrame:
    """同じ地図を複製し、区画ごとの割合の差（M05 − メモリなし）で塗る。右に区画ごとの棒。"""
    Mu, 名 = R["d"]["Mu"], R["名"]
    a, m = N["なし"]["区画"], N["M05"]["区画"]
    d = m - a
    d人 = N["M05"]["一人ずつ"] - N["なし"]["一人ずつ"]
    表 = pd.DataFrame({"区画": [名[b] for b in range(R["nb"])], "メモリなし": a, "M05": m, "差": d,
                      "差_一人ずつの平均": d人}).sort_values("差")
    fig = plt.figure(figsize=(30, 12.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.05, 1], left=0.01, right=0.98, top=0.85, bottom=0.08, wspace=0.13)
    ax = fig.add_subplot(gs[0])
    地 = plt.get_cmap("RdBu_r")(TwoSlopeNorm(0, -幅, 幅)(np.clip(d[Mu["札"]], -幅, 幅)))[:, :3]
    地図(ax, Mu, 地, 強さ=0.55)
    for b in sorted(range(R["nb"]), key=lambda b: -abs(d[b])):
        if abs(d[b]) < 札の下限:
            break
        縁 = "#b2182b" if d[b] > 0 else "#2166ac"
        札を置く(ax, Mu, b, f"{名[b].replace('／', '／' + chr(10))}\n{'多い' if d[b] > 0 else '少ない'} {d[b] * 100:+.1f}\n"
                          f"（なし {a[b] * 100:.0f}% → M05 {m[b] * 100:.0f}%）", 縁, abs(d[b]) >= 0.05)
    ax.set_title(f"区画ごとの、AIが見せた曲の割合の差（M05 − メモリなし）　{課題の名[課題]}\n"
                 f"赤＝M05 のほうが多い、青＝M05 のほうが少ない、白に近い＝ほぼ同じ（±{幅 * 100:.0f} ポイントで頭打ち）。"
                 f"札＝差が {札の下限 * 100:.0f} ポイント以上の区画", fontsize=13)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=TwoSlopeNorm(0, -幅 * 100, 幅 * 100))
    fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.01, aspect=50).set_label(
        "割合の差（ポイント）。M05 の割合 − メモリなしの割合", fontsize=11)
    bx = fig.add_subplot(gs[1])
    t = 表[表.差.abs() >= 0.01].sort_values("差")
    y = np.arange(len(t))
    bx.barh(y, t.差 * 100, color=["#b2182b" if v > 0 else "#2166ac" for v in t.差], height=0.65)
    bx.scatter(t.差_一人ずつの平均 * 100, y, marker="|", s=260, color="black", zorder=4,
               label="一人ずつの割合の平均でみた差")
    for yy, (_, r) in zip(y, t.iterrows()):
        bx.text(0.98, yy, f"なし {r.メモリなし * 100:.1f}%　M05 {r.M05 * 100:.1f}%", transform=bx.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, color="#444")
    bx.set_yticks(y, t.区画, fontsize=10)
    bx.axvline(0, color="#666", lw=1)
    lo = min(-幅 * 100, t.差.min() * 100 - 1, t.差_一人ずつの平均.min() * 100 - 1)
    bx.set_xlim(lo, max(幅 * 100, t.差.max() * 100 + 1) + 9)
    bx.set_xlabel("割合の差（ポイント）　← M05 のほうが少ない　｜　M05 のほうが多い →")
    bx.legend(loc="lower right", fontsize=9.5, framealpha=0.9)
    bx.set_title(f"差が 1 ポイント以上の区画（{len(t)}区画）\n棒＝全曲をまとめた割合の差、縦の線＝一人ずつの割合の平均でみた差",
                 fontsize=11)
    G2.枠(bx)
    fig.suptitle(f"同じ U-Matrix を複製して、どの区画（ジャンル）が M05 で多く、どれが少なかったかを塗った図（{課題の名[課題]}）\n"
                 f"割合＝その群でAIが見せた全ての曲（同じ曲も数える）のうち、その区画に入った曲の割合。"
                 f"区画の所属だけを使い、地図の上の距離は使わない。検定はしていない。{B印}", fontsize=14)
    fig.savefig(先 / 名前, dpi=90)
    plt.close(fig)
    return 表


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--結合", type=Path, required=True)
    a.add_argument("--出力", type=Path, required=True)
    p = a.parse_args()
    p.出力.mkdir(parents=True, exist_ok=True)
    R = G2.用意(p.結合)
    番号 = {"task2": ("1", "2"), "task1": ("3", "4"), "両方": ("5", "6")}
    for 課題, (i, j) in 番号.items():
        短 = {"task2": "課題2", "task1": "課題1_参考", "両方": "課題1と2を合わせて"}[課題]
        N = 数える(R, 課題)
        図_分布(R, N, 課題, p.出力, f"図{i}_Uマトリクス_全曲の分布_{短}.png")
        表 = 図_差(R, N, 課題, p.出力, f"図{j}_Uマトリクス_多い区画と少ない区画_{短}.png")
        表.round(4).to_csv(p.出力 / f"区画ごとの割合_{短}.csv", index=False, encoding="utf-8-sig")
        print(f"== {短}", {g: len(N[g]["曲"]) for g in N})
        print(表[表.差.abs() >= 0.01].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
