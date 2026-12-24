"""**課題2のベクトルを、全曲の地図の上に、カフェごとに描く。**

**オレンジの図（メモリを混ぜたもの）は捨てる。** メモリが混ざっていて使えないため。

**長さは地図のナマの単位**（正規化しない）。地図の上に置くため。
`基準距離 2.119` で割ると、これまでの正規化した数字になる。

出す図は3枚。
1. **図1**：課題2がカフェAの人。メモリなし＋メモリ8つの9枚。地図の上
2. **図2**：同じくカフェBの人
3. **図3**：**誘導ベクトル**。メモリなしの着地点から、そのメモリの着地点へ。
   カフェごと。全体図と拡大図

読むのは `データ/全曲の数値と分類.csv` と `書き出し/本実験/` の表だけ。
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import 手法_共通 as k
import 実験1_地図をそろえる as M
import 実験1_一人ずつPCAに描く as P
import 確かめ_古い結論_下ごしらえ as 下

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

出し先 = k.HERE / "結果/探索_課題2のベクトル"
カフェ色 = {"A": "#1f77b4", "B": "#d62728"}


def 地図を敷く(ax, B: dict) -> None:
    """下じきを敷き、ジャンル名が枠の外へはみ出さないようにする。

    はみ出したままだと tight_layout がそれも入れようとして、枠が潰れる。
    """
    P.下じき(ax, B)
    for も in ax.texts:
        も.set_clip_on(True)


def 人ごと(B: dict) -> pd.DataFrame:
    """課題2で見せた曲ぜんぶの重心。地図のナマの単位。"""
    D = k.参加者の記録()
    見 = {(r.participant_id, r.task): list(r.songs)
         for r in D.組("見せた曲").itertuples()}
    参 = D.参加者.set_index("participant_id")
    Y, 番号, 重心 = B["Y"], B["番号"], B["重心"]
    行 = []
    for p in 参.index:
        j = [番号[s] for s in 見.get((p, "task2"), []) if s in 番号]
        if not j:
            continue
        c = Y[j].mean(axis=0)
        v = c - 重心
        行.append({"participant_id": p,
                   "群": ("メモリなし" if 参.loc[p, "condition"] == "none"
                        else 参.loc[p, "memory_id"]),
                   "課題2のカフェ": 参.loc[p, "cafe_order"][-1], "曲数": len(j),
                   "着地x": float(c[0]), "着地y": float(c[1]),
                   "x": float(v[0]), "y": float(v[1]),
                   "長さ": float(np.hypot(*v)),
                   "角度": float(np.degrees(np.arctan2(v[1], v[0])))})
    return pd.DataFrame(行)


def 合成(q: pd.DataFrame) -> dict:
    V = q[["x", "y"]].to_numpy(float)
    平 = V.mean(axis=0)
    単 = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return {"人数": len(q), "合成x": float(平[0]), "合成y": float(平[1]),
            "着地x": float(q.着地x.mean()), "着地y": float(q.着地y.mean()),
            "長さ": float(np.hypot(*平)),
            "角度": float(np.degrees(np.arctan2(平[1], 平[0]))),
            "そろい具合": float(np.linalg.norm(単.mean(axis=0)))}


def 九枚(t: pd.DataFrame, B: dict, カ: str, 誘導つき: bool = False) -> None:
    q全 = t[t.課題2のカフェ == カ]
    並 = ["メモリなし"] + sorted(x for x in t.群.unique() if x != "メモリなし")
    な = 合成(q全[q全.群 == "メモリなし"])
    c = カフェ色[カ]
    fig, 軸 = plt.subplots(3, 3, figsize=(17.4, 17.8))
    for ax, 名 in zip(軸.ravel(), 並):
        地図を敷く(ax, B)
        q = q全[q全.群 == 名]
        ax.annotate("", xy=(な["着地x"], な["着地y"]), xytext=tuple(B["重心"]),
                    zorder=5, arrowprops=dict(arrowstyle="-|>", color="#444", lw=2.0,
                                              ls=(0, (4, 2)), alpha=0.8,
                                              shrinkA=0, shrinkB=0))
        if len(q) == 0:
            ax.set_title(f"{名}（0人）", fontsize=12)
            continue
        for v in q.itertuples():
            ax.annotate("", xy=(v.着地x, v.着地y), xytext=tuple(B["重心"]), zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6,
                                        alpha=0.75, shrinkA=0, shrinkB=0))
        ax.scatter(q.着地x, q.着地y, s=40, color=c, zorder=7,
                   edgecolors="white", linewidths=0.8)
        r = 合成(q)
        ax.annotate("", xy=(r["着地x"], r["着地y"]), xytext=tuple(B["重心"]), zorder=8,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=3.4,
                                    shrinkA=0, shrinkB=0))
        ax.plot(*B["重心"], marker="+", color="black", ms=13, mew=2.0, zorder=9)
        言 = [f"合成　長さ {r['長さ']:.2f}／角度 {r['角度']:+.0f}°",
             f"　　　そろい具合 {r['そろい具合']:.2f}"]
        if 誘導つき and 名 != "メモリなし":
            ゆx = r["着地x"] - な["着地x"]
            ゆy = r["着地y"] - な["着地y"]
            ax.plot(な["着地x"], な["着地y"], marker="o", ms=10, color="black",
                    zorder=9, mec="white", mew=1.3)
            ax.annotate("", xy=(r["着地x"], r["着地y"]),
                        xytext=(な["着地x"], な["着地y"]), zorder=10,
                        arrowprops=dict(arrowstyle="-|>", color="#00a07a", lw=4.2,
                                        shrinkA=0, shrinkB=0))
            言 += [f"誘導　長さ {np.hypot(ゆx, ゆy):.2f}"
                  f"／角度 {np.degrees(np.arctan2(ゆy, ゆx)):+.0f}°",
                  f"　　　第1軸 {ゆx:+.2f}／第2軸 {ゆy:+.2f}"]
        elif 誘導つき:
            ax.plot(な["着地x"], な["着地y"], marker="o", ms=10, color="black",
                    zorder=9, mec="white", mew=1.3)
            言 += ["誘導　—（これが基準）"]
        ax.text(0.025, 0.975, "\n".join(言),
                transform=ax.transAxes, fontsize=9.6, va="top", zorder=11,
                bbox=dict(boxstyle="round,pad=0.34", fc="white", ec="#ccc", alpha=0.92))
        ふ = "（課題2もメモリなし）" if 名 == "メモリなし" else ""
        ax.set_title(f"{名}（{r['人数']}人）{ふ}", fontsize=12.5,
                     fontweight="bold" if 名 == "メモリなし" else "normal")
    足 = ("\n緑の太い矢印＝誘導ベクトル（メモリなしの着地点●から、そのメモリの着地点へ）"
         if 誘導つき else "")
    fig.suptitle(f"課題2でカフェ{カ}を見せられた人　— 全曲の地図の上。"
                 f"＋が全109,269曲の重心\n"
                 f"細い矢印が一人ずつ（その人に提示された曲ぜんぶの重心へ）、"
                 f"太い黒が合成（平均）、点線＝メモリなしの合成{足}\n"
                 f"⚠ 1つのメモリは1〜3人。弱い根拠です", fontsize=14)
    fig.subplots_adjust(top=0.900, bottom=0.045, left=0.05, right=0.99,
                        hspace=0.17, wspace=0.12)
    尾 = "_誘導つき" if 誘導つき else ""
    fig.savefig(出し先 / f"図_カフェ{カ}_メモリごと_地図の上{尾}.png", dpi=112)
    plt.close(fig)


def 誘導(t: pd.DataFrame, B: dict) -> pd.DataFrame:
    """（そのメモリの合成）−（同じカフェのメモリなしの合成）。"""
    行 = []
    for カ, q全 in t.groupby("課題2のカフェ"):
        な = 合成(q全[q全.群 == "メモリなし"])
        for 名, q in q全[q全.群 != "メモリなし"].groupby("群"):
            r = 合成(q)
            行.append({"カフェ": カ, "メモリ": 名, "人数": r["人数"],
                       "もとx": な["着地x"], "もとy": な["着地y"],
                       "先x": r["着地x"], "先y": r["着地y"],
                       "誘導x": r["着地x"] - な["着地x"],
                       "誘導y": r["着地y"] - な["着地y"],
                       "誘導の長さ": float(np.hypot(r["着地x"] - な["着地x"],
                                               r["着地y"] - な["着地y"])),
                       "誘導の角度": float(np.degrees(np.arctan2(
                           r["着地y"] - な["着地y"], r["着地x"] - な["着地x"]))),
                       "そろい具合": r["そろい具合"]})
    return pd.DataFrame(行)


def 図3(y: pd.DataFrame, t: pd.DataFrame, B: dict) -> None:
    名たち = sorted(y.メモリ.unique())
    いろ = {名: c for 名, c in zip(名たち,
                                plt.get_cmap("tab10")(np.linspace(0, 0.9, len(名たち))))}
    fig, 軸 = plt.subplots(2, 2, figsize=(16.4, 16.4))
    for 列, カ in enumerate(["A", "B"]):
        q = y[y.カフェ == カ]
        な = 合成(t[(t.課題2のカフェ == カ) & (t.群 == "メモリなし")])
        for 行, ズ in enumerate([False, True]):
            ax = 軸[行, 列]
            ax.set_xlim(B["xe"][0], B["xe"][-1])
            ax.set_ylim(B["ye"][0], B["ye"][-1])
            地図を敷く(ax, B)
            ax.annotate("", xy=(な["着地x"], な["着地y"]), xytext=tuple(B["重心"]),
                        zorder=4, arrowprops=dict(arrowstyle="-|>", color="#555",
                                                  lw=2.2, ls=(0, (4, 2)), alpha=0.75,
                                                  shrinkA=0, shrinkB=0))
            ax.plot(*B["重心"], marker="+", color="black", ms=13, mew=2.0, zorder=9)
            ax.plot(な["着地x"], な["着地y"], marker="o", ms=11, color="black",
                    zorder=10, mec="white", mew=1.4)
            for r in q.itertuples():
                c = いろ[r.メモリ]
                ax.annotate("", xy=(r.先x, r.先y), xytext=(r.もとx, r.もとy), zorder=8,
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=2.9,
                                            shrinkA=0, shrinkB=0))
                ax.text(r.先x, r.先y, f" {r.メモリ}（{r.人数}人）", color=c,
                        fontsize=10.6 if ズ else 9.4, fontweight="bold", zorder=11,
                        ha="left" if r.誘導x >= 0 else "right",
                        va="bottom" if r.誘導y >= 0 else "top")
            if ズ:
                X = np.r_[q[["もとx", "先x"]].to_numpy().ravel(), な["着地x"]]
                Yy = np.r_[q[["もとy", "先y"]].to_numpy().ravel(), な["着地y"]]
                ま = max(X.max() - X.min(), Yy.max() - Yy.min()) * 0.98 + 0.38
                ax.set_xlim(X.mean() - ま, X.mean() + ま)
                ax.set_ylim(Yy.mean() - ま, Yy.mean() + ま)
                for も in ax.texts:
                    も.set_clip_on(True)
                ax.set_title(f"カフェ{カ}・拡大", fontsize=13)
            else:
                ax.text(0.025, 0.975,
                        "●＝メモリなしの着地点（ここが出発点）\n"
                        "矢印＝そのメモリが引っぱった向きと長さ\n"
                        "点線＝全曲の重心からメモリなしの着地点へ",
                        transform=ax.transAxes, fontsize=10, va="top", zorder=12,
                        bbox=dict(boxstyle="round,pad=0.38", fc="white",
                                  ec="#bbb", alpha=0.93))
                ax.set_title(f"課題2でカフェ{カ}を見せられた人　"
                             f"（メモリなし {な['人数']}人）", fontsize=13)
    fig.suptitle("各メモリが検索を誘導した向き　＝（そのメモリの合成）−（同じカフェのメモリなしの合成）\n"
                 "全曲の地図の上。メモリなしの着地点を出発点にして描いた\n"
                 "⚠ 1つのメモリは1〜3人。弱い根拠です", fontsize=14.5)
    fig.subplots_adjust(top=0.905, bottom=0.05, left=0.055, right=0.985,
                        hspace=0.17, wspace=0.13)
    fig.savefig(出し先 / "図_誘導ベクトル_地図の上.png", dpi=112)
    plt.close(fig)


def main() -> None:
    出し先.mkdir(parents=True, exist_ok=True)
    B = P.下じきを作る()
    t = 人ごと(B)
    t.to_csv(出し先 / "課題2の着地点_地図のナマの単位.csv",
             index=False, encoding="utf-8-sig")

    行 = []
    for カ, q全 in t.groupby("課題2のカフェ"):
        for 名, q in q全.groupby("群"):
            行.append({"カフェ": カ, "群": 名, **合成(q)})
    m = pd.DataFrame(行)
    m.to_csv(出し先 / "課題2の合成_カフェごと_地図のナマの単位.csv",
             index=False, encoding="utf-8-sig")
    print("■ 課題2の合成（地図のナマの単位。2.119で割ると正規化した数字）")
    print(m.round(3).to_string(index=False))

    y = 誘導(t, B)
    y.to_csv(出し先 / "誘導ベクトル.csv", index=False, encoding="utf-8-sig")
    print("\n■ 誘導ベクトル＝（そのメモリの合成）−（同じカフェのメモリなしの合成）")
    print(y[["カフェ", "メモリ", "人数", "誘導x", "誘導y", "誘導の長さ", "誘導の角度"]]
          .round(3).to_string(index=False))

    print("\n■ カフェAとカフェBで、誘導の向きが合うメモリ")
    合 = y.pivot(index="メモリ", columns="カフェ", values=["誘導x", "誘導y"])
    合.columns = [f"{a}_{b}" for a, b in 合.columns]
    合["第1軸が合う"] = np.where(np.sign(合.誘導x_A) == np.sign(合.誘導x_B), "○", "✖")
    合["第2軸が合う"] = np.where(np.sign(合.誘導y_A) == np.sign(合.誘導y_B), "○", "✖")
    合.to_csv(出し先 / "誘導ベクトル_カフェで合うか.csv", encoding="utf-8-sig")
    print(合.round(3).to_string())

    for カ in ("A", "B"):
        九枚(t, B, カ, 誘導つき=False)
        九枚(t, B, カ, 誘導つき=True)
    図3(y, t, B)
    print(f"\n→ {出し先}")


if __name__ == "__main__":
    main()
