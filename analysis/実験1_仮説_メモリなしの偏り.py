"""実験1の目的①：メモリなしのAIでも、検索は偏るか。偏るなら、どの方向へ。

「先行研究で見えている前提『AIは検索を偏らせる』が、この実験の環境・メモリなしのAIでも起こるか、
　起こるならどの方向に偏るのかを見る」。

使う組（メモリなしのAIが答えた会話）
  課題1 の54人ぜんぶ（課題1は全員メモリなし）＋ 課題2 でメモリなしだった26人。計80組。
  カフェA・Bは分けて見る（カフェでAIの出す場所が違うため）。

測るもの（PCA、4つの音の数値の2軸）
  地点・向き　その組でAIが見せた曲ぜんぶの重心。全曲の中心（＝原点）からどちらへ、どれだけずれたか。
              比べ：全曲からでたらめに同じ数の曲を取ったときの、重心のずれ。
  強さ（狭さ）その回の5曲の分散。比べ：でたらめに5曲取ったときの分散（2.14）。
ジャンル（U-Matrix の区画。数えるだけ。地図の上の距離は使わない）
  見せた曲が、各区画にどれだけ入ったか。全曲の中の割合と比べる。
  カフェA・Bを並べる ＝ カフェBの写真の影響を筆者が考えるための材料（解釈はしない）。

出すもの（`実験1_仮説に沿って_2026-12-14以降/図` と `/表`）
  図1_メモリなしのAIの地点と向き.png
  図2_メモリなしのAIの狭さ.png
  図3_メモリなしのAIのジャンル_カフェ別.png
  表1_組ごと.csv、表2_メモリなしの地点と狭さ.csv、表3_メモリなしの区画_カフェ別.csv
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import 実験1_仮説_共通 as C
import 実験1_一人ずつPCAに描く as P
import Uマトリクス_下じき as U

課題の色 = {"task1": "#1f4e9c", "task2": "#2a9d8f"}
課題の名 = {"task1": "課題1（54人とも）", "task2": "課題2（メモリなし26人）"}
上位 = 12


def メモリなしの組(d: dict) -> pd.DataFrame:
    g = d["組"]
    return g[g["メモリ"] == "なし"].copy()


def 地点の表(d: dict, g: pd.DataFrame) -> pd.DataFrame:
    """組ごとに、重心のずれが『でたらめに同じ数を取る』より大きいかを添える。"""
    Y = d["B"]["Y"]
    控え = {}
    行 = []
    for r in g.itertuples():
        n = r.曲数
        if n not in 控え:
            控え[n] = C.でたらめな重心の距離(Y, n)
        行.append({"participant_id": r.participant_id, "task": r.task,
                  "でたらめの95%点": float(np.quantile(控え[n], 0.95)),
                  "でたらめより遠い割合": float((控え[n] < r.中心からの距離).mean())})
    return g.merge(pd.DataFrame(行), on=["participant_id", "task"])


def 図1(d: dict, g: pd.DataFrame) -> pd.DataFrame:
    B = d["B"]
    fig, axs = plt.subplots(1, 2, figsize=(17, 8.6))
    まとめ = []
    for ax, カフェ in zip(axs, ["A", "B"]):
        P.下じき(ax, B)
        ax.plot(0, 0, marker="x", ms=14, mew=3, color="black", zorder=7)
        ax.text(0.08, 0.12, "全曲の中心", fontsize=9, zorder=7)
        for 課題 in ["task1", "task2"]:
            h = g[(g.カフェ == カフェ) & (g.task == 課題)]
            ax.scatter(h.重心_第1軸, h.重心_第2軸, s=46, color=課題の色[課題],
                       edgecolors="white", linewidths=0.6, alpha=0.85, zorder=5,
                       label=f"{課題の名[課題]}の一組（{len(h)}組）")
            m = h[["重心_第1軸", "重心_第2軸"]].mean().to_numpy()
            ax.annotate("", xy=m, xytext=(0, 0), zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color=課題の色[課題], lw=2.6))
            ax.scatter(*m, s=260, marker="*", color=課題の色[課題],
                       edgecolors="black", linewidths=0.9, zorder=8)
            遠い = int((h.中心からの距離 > h["でたらめの95%点"]).sum())
            まとめ.append({"カフェ": カフェ, "task": 課題, "組": len(h),
                         "重心_第1軸": m[0], "重心_第2軸": m[1],
                         "中心からの距離": float(np.linalg.norm(m)),
                         "向き（度）": C.角度(m), "向きの言葉": C.向きの言葉(m),
                         "でたらめより遠い組": 遠い,
                         "5曲の分散_組の平均": float(h.分散の平均.mean()),
                         "5曲の分散_組の中央値": float(h.分散の平均.median()),
                         "でたらめ5曲の分散": d["でたらめ"],
                         "分散がでたらめより小さい組": int((h.分散の平均 < d["でたらめ"]).sum())})
        文 = [f"{課題の名[r['task']]}：{r['向きの言葉']}へ {r['中心からの距離']:.2f}、"
             f"でたらめより遠い組 {r['でたらめより遠い組']}/{r['組']}"
             for r in まとめ if r["カフェ"] == カフェ]
        ax.set_title(f"カフェ{カフェ}　メモリなしのAIが見せた曲の重心（一組＝一人の一課題）\n"
                     + "\n".join(文), fontsize=11)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.85)
    fig.suptitle("目的①　メモリなしのAIでも、見せる曲は全曲の中心からずれるか（PCA の地図、地点と向き）\n"
                 "★と矢印＝組の重心の平均。「でたらめより遠い」＝全曲からでたらめに同じ数の曲を取った重心の95%より遠い",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    C.書き出す(fig, "図1_メモリなしのAIの地点と向き.png")
    return pd.DataFrame(まとめ)


def 図2(d: dict, g: pd.DataFrame) -> None:
    """強さ（狭さ）。回ごとの分散の折れ線（既存の一人ずつの図と同じ書式）と、組ごとの平均。"""
    回 = d["回"]
    め = d["でたらめ"]
    fig = plt.figure(figsize=(18, 6.4))
    格 = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1], wspace=0.22)
    for i, カフェ in enumerate(["A", "B"]):
        ax = fig.add_subplot(格[0, i])
        ax.axhline(め, color="#888", ls="--", lw=1.2)
        ax.text(0.99, め, f"でたらめに5曲選んだとき {め:.2f}", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=8, color="#555")
        for 課題 in ["task1", "task2"]:
            h = 回[(回.メモリ == "なし") & (回.カフェ == カフェ) & (回.task == 課題)]
            for _, t in h.groupby("participant_id"):
                ax.plot(t.turn, t.分散, color=課題の色[課題], lw=0.6, alpha=0.35)
            平 = h.groupby("turn").分散.agg(["mean", "size"])
            平 = 平[平["size"] >= 3]
            ax.plot(平.index, 平["mean"], color=課題の色[課題], lw=2.8, marker="o",
                    label=f"{課題の名[課題]}の平均（3組以上いる回）")
        ax.set_ylim(0, 4.2)
        ax.set_xlabel("何回目か")
        ax.set_ylabel("AIが見せた5曲の分散")
        ax.set_title(f"カフェ{カフェ}　回ごとの分散（細い線＝一組）", fontsize=11)
        ax.legend(fontsize=8.5, loc="upper right")
        ax.grid(axis="y", alpha=0.25)
        C.枠を整える(ax)
    ax = fig.add_subplot(格[0, 2])
    rng = np.random.default_rng(C.k.種)
    位置 = {("A", "task1"): 0, ("A", "task2"): 1, ("B", "task1"): 2.6, ("B", "task2"): 3.6}
    for (カフェ, 課題), x in 位置.items():
        h = g[(g.カフェ == カフェ) & (g.task == 課題)]
        ax.scatter(x + rng.uniform(-0.18, 0.18, len(h)), h.分散の平均, s=30,
                   color=課題の色[課題], alpha=0.8, edgecolors="white", linewidths=0.5)
        ax.hlines(h.分散の平均.median(), x - 0.3, x + 0.3, color="black", lw=2)
        小 = int((h.分散の平均 < め).sum())
        ax.text(x, 0.15, f"{小}/{len(h)}組が\nでたらめより狭い", ha="center", fontsize=8)
    ax.axhline(め, color="#888", ls="--", lw=1.2)
    ax.set_xticks(list(位置.values()))
    ax.set_xticklabels(["A 課題1", "A 課題2", "B 課題1", "B 課題2"])
    ax.set_ylim(0, 4.2)
    ax.set_ylabel("一組の、回ごとの分散の平均")
    ax.set_title("組ごとの平均（黒い横線＝中央値）", fontsize=11)
    C.枠を整える(ax)
    fig.suptitle("目的①　メモリなしのAIは、一回に見せる5曲を狭く選ぶか（PCA、A 一人の中の広がり）",
                 fontsize=12.5)
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.05, right=0.98)
    C.書き出す(fig, "図2_メモリなしのAIの狭さ.png")


def 区画の表(d: dict, g: pd.DataFrame) -> pd.DataFrame:
    """カフェ別に、見せた曲の区画の割合（一組を1票にして平均）。1回目だけの割合も添える。"""
    区画, Mu = d["区画"], d["Mu"]
    回 = d["回"]
    行 = []
    for カフェ in ["A", "B"]:
        h = g[g.カフェ == カフェ]
        全体 = pd.concat([C.区画の割合(r.番号たち, 区画) for r in h.itertuples()], axis=1)\
                 .fillna(0).mean(axis=1)
        # 1回目だけ（写真と課題文しか手がかりがない時点）
        T = C.k.参加者の記録().ターン()
        一 = []
        for r in h.itertuples():
            t = T[(T.participant_id == r.participant_id) & (T.task == r.task)].sort_values("turn")
            j = [d["B"]["番号"][s] for s in t.songs.iloc[0] if s in d["B"]["番号"]]
            一.append(C.区画の割合(j, 区画))
        一 = pd.concat(一, axis=1).fillna(0).mean(axis=1)
        for b in 全体.index.union(一.index):
            行.append({"カフェ": カフェ, "区画": int(b), "名前": C.区画の名(Mu, b),
                      "全曲の中の割合": float(d["全曲の割合"].get(b, 0)),
                      "見せた曲の割合": float(全体.get(b, 0)),
                      "1回目だけの割合": float(一.get(b, 0)), "組": len(h)})
    t = pd.DataFrame(行)
    t["倍率"] = t["見せた曲の割合"] / t["全曲の中の割合"]
    return t


def 図3(d: dict, t: pd.DataFrame) -> None:
    Mu = d["Mu"]
    選 = (t.groupby("区画")["見せた曲の割合"].max().nlargest(上位).index)
    fig = plt.figure(figsize=(18, 12.5))
    格 = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.18, wspace=0.05)
    for i, カフェ in enumerate(["A", "B"]):
        ax = fig.add_subplot(格[0, i])
        h = t[t.カフェ == カフェ].set_index("区画")
        倍 = np.log2(np.clip(h["倍率"].reindex(Mu["札"]).fillna(0).to_numpy(), 1 / 8, 8))
        色 = plt.get_cmap("RdBu_r")((倍 + 3) / 6)
        U.下じき(ax, Mu, 色=色)
        ax.set_title(f"カフェ{カフェ}（{int(h['組'].iloc[0])}組）　区画ごとの「見せた割合÷全曲の中の割合」\n"
                     "赤＝全曲より多く見せた　青＝少なく見せた（1/8〜8倍）　※色は区画の所属だけ。地図の距離は使わない",
                     fontsize=10.5)
    ax = fig.add_subplot(格[1, :])
    x = np.arange(len(選))
    w = 0.2
    for j, (カフェ, 列, 色, 名) in enumerate([
            ("A", "見せた曲の割合", "#c0392b", "カフェA　会話ぜんぶ"),
            ("A", "1回目だけの割合", "#f1948a", "カフェA　1回目だけ"),
            ("B", "見せた曲の割合", "#1f618d", "カフェB　会話ぜんぶ"),
            ("B", "1回目だけの割合", "#85c1e9", "カフェB　1回目だけ")]):
        h = t[t.カフェ == カフェ].set_index("区画").reindex(選)
        ax.bar(x + (j - 1.5) * w, 100 * h[列].fillna(0), w, color=色, label=名)
    全 = t.drop_duplicates("区画").set_index("区画").reindex(選)["全曲の中の割合"]
    ax.scatter(x, 100 * 全, marker="_", s=900, color="black", zorder=5, label="全曲の中の割合")
    ax.set_xticks(x)
    ax.set_xticklabels([C.区画の名(Mu, b).replace("／", "\n") for b in 選], fontsize=8.6)
    ax.set_ylabel("見せた曲のうちの割合（%、一組を1票）")
    ax.legend(fontsize=9, ncol=5, loc="upper right")
    ax.set_title(f"見せた曲の多い区画 上位{上位}（カフェAかBのどちらかで多い順）", fontsize=11)
    C.枠を整える(ax)
    fig.suptitle("目的①　メモリなしのAIは、どのジャンルの区画へ寄るか（U-Matrix の区画を数えたもの）\n"
                 "カフェAとBを並べた材料。カフェBの写真の影響かどうかの解釈は、研究者が書く",
                 fontsize=12.5)
    fig.subplots_adjust(top=0.92, bottom=0.07, left=0.05, right=0.98)
    C.書き出す(fig, "図3_メモリなしのAIのジャンル_カフェ別.png")


def main() -> None:
    d = C.用意()
    g = 地点の表(d, メモリなしの組(d))
    C.表を書く(d["組"].drop(columns="番号たち"), "表1_組ごと.csv")
    ま = 図1(d, g)
    C.表を書く(ま, "表2_メモリなしの地点と狭さ.csv")
    図2(d, g)
    t = 区画の表(d, g)
    C.表を書く(t.sort_values(["カフェ", "見せた曲の割合"], ascending=[True, False]),
              "表3_メモリなしの区画_カフェ別.csv")
    図3(d, t)
    print(ま.to_string())


if __name__ == "__main__":
    main()
