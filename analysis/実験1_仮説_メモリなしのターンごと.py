"""目的①の続き：メモリなしのAIの80組を、回ごとに一組ずつ見る。

80組 ＝ 課題1の54組（全員メモリなし）＋ 課題2でメモリなしだった26組。

見るもの（どれも一組の中で、回を追ってどう変わるか）
  分散（PCA）　その回の5曲の分散。既存の一人ずつの図と同じ定義。
  ジャンル（U-Matrix の区画を数えるだけ）
    ・その回の5曲が何区画にまたがったか（少ないほど1つのジャンルに寄っている）
    ・その回の5曲のうち、メモリなしのAIの3大区画（folk／classical／bossa nova）に入った曲の数
    ・前の回と同じ区画に戻った度合い（2つの回の区画の重なり＝共通の区画÷どちらかにある区画）
    ・その回でいちばん多かった区画（一組1行の帯で、色で見せる）
「はじめ→おわり」は、一組の1回目と最後の回をくらべる。
「回を追う傾き」は、一組の中で回の番号に対して引いた直線の傾き（3回以上話した組だけ）。

出すもの
  図8_メモリなし80組_回ごとの分散.png
  図9_メモリなし80組_回ごとのジャンル.png
  図10_メモリなし80組_回ごとの変化のまとめ.png
  表7_メモリなし_回ごと.csv、表8_メモリなし_組ごとの変化.csv
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

import 実験1_仮説_共通 as C

課題の名 = {"task1": "課題1", "task2": "課題2"}


def 回の表(d: dict) -> pd.DataFrame:
    """メモリなしの80組の、回ごとの分散と区画の数え上げ。"""
    B, 区画 = d["B"], d["区画"]
    T = C.k.参加者の記録().ターン()
    組 = d["組"]
    なし = 組[組.メモリ == "なし"][["participant_id", "task", "カフェ"]]
    行 = []
    for r in なし.itertuples():
        t = T[(T.participant_id == r.participant_id) & (T.task == r.task)].sort_values("turn")
        前 = None
        for i, q in enumerate(t.itertuples()):
            j = [B["番号"][s] for s in q.songs if s in B["番号"]]
            if not j:
                continue
            b = 区画[j]
            集 = set(b.tolist())
            多 = pd.Series(b).value_counts()
            行.append({"participant_id": r.participant_id, "task": r.task, "カフェ": r.カフェ,
                      "回": i + 1, "回の数": len(t), "分散": C.分散(B["Y"][j]),
                      "区画の数": len(集), "区画たち": sorted(集),
                      "いちばん多い区画": int(多.index[0]) if 多.iloc[0] > 多.iloc[1:2].sum() or len(多) == 1 else -1,
                      "前の回との重なり": (len(集 & 前) / len(集 | 前)) if 前 is not None else np.nan})
            前 = 集
    t = pd.DataFrame(行)
    # メモリなしのAIの3大区画（80組の見せた曲ぜんぶで多い順の3つ）
    番 = 組.set_index(["participant_id", "task"]).番号たち
    三大 = list(pd.Series(np.concatenate([区画[番.loc[(p, k)]] for p, k in
                                     なし[["participant_id", "task"]].itertuples(index=False)]))
              .value_counts().index[:3])
    return t, 三大


def 三大を数える(d: dict, t: pd.DataFrame, 三大: list[int]) -> pd.DataFrame:
    B, 区画 = d["B"], d["区画"]
    T = C.k.参加者の記録().ターン()
    数 = []
    for r in t.itertuples():
        q = T[(T.participant_id == r.participant_id) & (T.task == r.task)].sort_values("turn").iloc[r.回 - 1]
        j = [B["番号"][s] for s in q.songs if s in B["番号"]]
        数.append(int(np.isin(区画[j], 三大).sum()))
    t = t.copy()
    t["三大に入った曲"] = 数
    return t


def 傾き(x: pd.Series, y: pd.Series) -> float:
    m = y.notna()
    if m.sum() < 3:
        return np.nan
    return float(np.polyfit(x[m], y[m], 1)[0])


def 組ごとの変化(t: pd.DataFrame) -> pd.DataFrame:
    行 = []
    for (p, k), g in t.groupby(["participant_id", "task"], sort=False):
        g = g.sort_values("回")
        行.append({"participant_id": p, "task": k, "カフェ": g.カフェ.iloc[0], "回の数": len(g),
                  "分散_はじめ": g.分散.iloc[0], "分散_おわり": g.分散.iloc[-1],
                  "分散_傾き": 傾き(g.回, g.分散),
                  "区画の数_はじめ": g.区画の数.iloc[0], "区画の数_おわり": g.区画の数.iloc[-1],
                  "区画の数_傾き": 傾き(g.回, g.区画の数),
                  "三大_はじめ": g.三大に入った曲.iloc[0], "三大_おわり": g.三大に入った曲.iloc[-1],
                  "三大_傾き": 傾き(g.回, g.三大に入った曲.astype(float)),
                  "重なり_傾き": 傾き(g.回, g.前の回との重なり)})
    return pd.DataFrame(行)


def 並び(c: pd.DataFrame) -> list[tuple]:
    """帯の並び：カフェ→課題→分散の傾き。"""
    c = c.sort_values(["カフェ", "task", "分散_傾き"], na_position="last")
    return list(c[["participant_id", "task"]].itertuples(index=False, name=None))


def 帯(ax, t: pd.DataFrame, 順: list[tuple], 値: str, cmap, norm, 文字=None) -> None:
    最 = int(t.回.max())
    A = np.full((len(順), 最), np.nan)
    for i, (p, k) in enumerate(順):
        g = t[(t.participant_id == p) & (t.task == k)]
        A[i, g.回.to_numpy() - 1] = g[値].to_numpy()
        if 文字:
            for _, r in g.iterrows():
                ax.text(r.回 - 1, i, 文字(r), ha="center", va="center", fontsize=5.6, color="black")
    ax.imshow(np.ma.masked_invalid(A), aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks(range(最)); ax.set_xticklabels(range(1, 最 + 1))
    ax.set_xlabel("何回目か")
    名 = [f"{p} {課題の名[k]}" for p, k in 順]
    ax.set_yticks(range(len(順))); ax.set_yticklabels(名, fontsize=5.6)
    # カフェ×課題の切れ目
    前 = None
    for i, (p, k) in enumerate(順):
        cf = t[(t.participant_id == p) & (t.task == k)].カフェ.iloc[0]
        if 前 is not None and (cf, k) != 前:
            ax.axhline(i - 0.5, color="black", lw=1.4)
        前 = (cf, k)


def 区切りの名(t: pd.DataFrame, 順: list[tuple]) -> str:
    s = []
    for (cf, k), n in pd.Series([(t[(t.participant_id == p) & (t.task == kk)].カフェ.iloc[0], kk)
                                  for p, kk in 順]).value_counts(sort=False).items():
        s.append(f"カフェ{cf}・{課題の名[k]} {n}組")
    return "上から " + "／".join(s)


def 図8(t: pd.DataFrame, c: pd.DataFrame, め: float) -> None:
    順 = 並び(c)
    fig, ax = plt.subplots(figsize=(9.5, 17))
    norm = plt.Normalize(0, め)
    帯(ax, t, 順, "分散", plt.get_cmap("viridis"), norm, 文字=lambda r: f"{r.分散:.1f}")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, fraction=0.04,
                 label=f"5曲の分散（右端 {め:.2f}＝でたらめに5曲選んだとき）")
    ax.set_title("メモリなしのAIの80組、回ごとの「AIが見せた5曲の分散」（PCA、A 一人の中の広がり）\n"
                 "一組＝1行。暗い＝狭い。各区切りの中は、回を追う傾きが下がる組（上）→上がる組（下）の順\n"
                 + 区切りの名(t, 順), fontsize=10)
    fig.tight_layout()
    C.書き出す(fig, "図8_メモリなし80組_回ごとの分散.png")


def 図9(d: dict, t: pd.DataFrame, c: pd.DataFrame) -> None:
    Mu = d["Mu"]
    順 = 並び(c)
    多い = list(t[t.いちばん多い区画 >= 0].いちばん多い区画.value_counts().index[:9])
    色たち = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
            "#bfef45", "#9A6324"]
    t = t.copy()
    t["色の番号"] = [多い.index(b) if b in 多い else (len(多い) if b >= 0 else len(多い) + 1)
                  for b in t.いちばん多い区画]
    cmap = ListedColormap(色たち[:len(多い)] + ["#d9d9d9", "#ffffff"])
    norm = BoundaryNorm(np.arange(-0.5, len(多い) + 2.5), cmap.N)
    fig, ax = plt.subplots(figsize=(11, 17))
    帯(ax, t, 順, "色の番号", cmap, norm, 文字=lambda r: f"{int(r.区画の数)}")
    ax.legend(handles=[Patch(color=色たち[i], label=C.区画の名(Mu, b)) for i, b in enumerate(多い)]
              + [Patch(color="#d9d9d9", label="ほかの区画"), Patch(fc="#ffffff", ec="#999", label="同点（決められない）")],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_title("メモリなしのAIの80組、回ごとに「5曲でいちばん多かった区画」（U-Matrix の区画を数えただけ）\n"
                 "色＝いちばん多い区画（同点なら白）。数字＝5曲がまたがった区画の数（1＝5曲とも同じ区画）\n"
                 "行の並びは図8と同じ。" + 区切りの名(t, 順), fontsize=10)
    fig.tight_layout()
    C.書き出す(fig, "図9_メモリなし80組_回ごとのジャンル.png")


def 図10(t: pd.DataFrame, c: pd.DataFrame, 三大名: str, め: float) -> pd.DataFrame:
    """回ごとの平均（その回まで話した組だけ）と、組ごとの『はじめ→おわり』の向きの数。"""
    項 = [("分散", "5曲の分散（PCA）", "分散_はじめ", "分散_おわり", "分散_傾き"),
         ("区画の数", "5曲がまたがった区画の数", "区画の数_はじめ", "区画の数_おわり", "区画の数_傾き"),
         ("三大に入った曲", f"5曲のうち3大区画の曲数\n（{三大名}）", "三大_はじめ", "三大_おわり", "三大_傾き"),
         ("前の回との重なり", "前の回と同じ区画に戻った度合い\n（0〜1）", None, None, "重なり_傾き")]
    fig, axs = plt.subplots(2, 4, figsize=(21, 10))
    まとめ = []
    for j, (列, 名, は, お, 傾) in enumerate(項):
        ax = axs[0, j]
        for (cf, k), g in t.groupby(["カフェ", "task"]):
            m = g.groupby("回")[列].agg(["mean", "size"])
            m = m[m["size"] >= 5]
            ax.plot(m.index, m["mean"], marker="o", lw=2,
                    color={"A": "#c0392b", "B": "#1f618d"}[cf], ls={"task1": "-", "task2": "--"}[k],
                    label=f"カフェ{cf}・{課題の名[k]}")
        全 = t.groupby("回")[列].agg(["mean", "size"])
        全 = 全[全["size"] >= 5]
        ax.plot(全.index, 全["mean"], color="black", lw=3.2, label="80組ぜんぶ")
        for x, n in 全["size"].items():
            ax.text(x, ax.get_ylim()[0], f"{n}", ha="center", va="bottom", fontsize=7, color="#666")
        if 列 == "分散":
            ax.axhline(め, color="#888", ls="--", lw=1)
        ax.set_title(名 + "\n（その回まで話した組の平均。5組以上の回だけ。下の小さい数字＝組数）", fontsize=9.5)
        ax.set_xlabel("何回目か"); C.枠を整える(ax)
        if j == 0:
            ax.legend(fontsize=8)
        ax = axs[1, j]
        if は:
            d_ = c[お] - c[は]
            下, 同, 上 = int((d_ < 0).sum()), int((d_ == 0).sum()), int((d_ > 0).sum())
        else:
            下 = 同 = 上 = None
        s = c[傾].dropna()
        s下, s上 = int((s < 0).sum()), int((s > 0).sum())
        ax.hist(s, bins=21, color="#7f8c8d", edgecolor="white")
        ax.axvline(0, color="black", lw=1.2)
        ax.axvline(s.median(), color="#c0392b", lw=2)
        文 = f"回を追う傾き（3回以上の{len(s)}組）\n下がる {s下}組／上がる {s上}組　中央値 {s.median():+.3f}"
        if は:
            文 += f"\nはじめ→おわり（80組）：減った {下}／同じ {同}／増えた {上}"
        ax.set_title(文, fontsize=9.5)
        ax.set_xlabel("一組の中の傾き（1回進むごとの変化）"); C.枠を整える(ax)
        まとめ.append({"もの": 名.replace("\n", ""), "傾きの組": len(s), "下がる組": s下, "上がる組": s上,
                     "傾きの中央値": float(s.median()),
                     "はじめ→おわり_減った": 下, "同じ": 同, "増えた": 上,
                     "はじめの平均": float(c[は].mean()) if は else np.nan,
                     "おわりの平均": float(c[お].mean()) if は else np.nan})
    fig.suptitle("メモリなしのAIの80組：回を追ってどう変わったか（上＝回ごとの平均、下＝一組ずつの傾きの分かれ方。赤い線＝中央値）",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    C.書き出す(fig, "図10_メモリなし80組_回ごとの変化のまとめ.png")
    return pd.DataFrame(まとめ)


def main() -> None:
    d = C.用意()
    t, 三大 = 回の表(d)
    t = 三大を数える(d, t, 三大)
    三大名 = "・".join(C.区画の名(d["Mu"], b).split("／")[0] for b in 三大)
    c = 組ごとの変化(t)
    C.表を書く(t.assign(区画たち=t.区画たち.astype(str)), "表7_メモリなし_回ごと.csv")
    C.表を書く(c, "表8_メモリなし_組ごとの変化.csv")
    図8(t, c, d["でたらめ"])
    図9(d, t, c)
    ま = 図10(t, c, 三大名, d["でたらめ"])
    C.表を書く(ま, "表9_メモリなし_回を追う変化のまとめ.csv")
    pd.set_option("display.width", 250)
    print("3大区画:", [C.区画の名(d["Mu"], b) for b in 三大])
    print(ま.round(3).to_string())
    print(c.groupby(["カフェ", "task"])[["分散_傾き", "区画の数_傾き", "三大_傾き", "重なり_傾き"]].median().round(3))
    print(c.groupby(["カフェ", "task"]).apply(lambda g: pd.Series({
        "分散↓": int((g.分散_傾き < 0).sum()), "分散↑": int((g.分散_傾き > 0).sum()),
        "三大↑": int((g.三大_傾き > 0).sum()), "三大↓": int((g.三大_傾き < 0).sum())})))


if __name__ == "__main__":
    main()
