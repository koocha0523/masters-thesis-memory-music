"""実験1の結論を1つずつ、全体の地図（PCA か U-Matrix）の上に描く。原因を分ける確かめも出す。

対象はメモリなしのAIの80組（課題1の54組＋課題2のメモリなし26組）。結論6だけ課題2のメモリごと。
「はじめの2回」「おわりの2回」を比べる結論3は、4回以上話した組だけ（2つが重ならないため）。

結論の図
  結論1　4つ（カフェ×課題）とも「遅い・穏やか・暗い・落ち着く」側へ偏った         PCA
  結論2　会話を重ねても、AIが見せた5曲の分散は強まらない                          PCA（回ごとの円）
  結論3　はじめの2回 → おわりの2回で「暗い・落ち着く」側へ動く                     PCA
  結論4　はじめの2回 → 参加者が最後に選んだ8曲で「遅い・穏やか」側へ動く           PCA
  結論5　ジャンルは folk・classical・bossa nova に集中                              U-Matrix（区画だけ）
  結論6　8つのうち6つのメモリは、メモリなしの偏りと反対の向きへ                     PCA
原因を分ける確かめ
  原因1　「落ち着いた音楽」と聞き手がタグを付けた曲（課題が求める音楽の代わり）はどこにあるか
  原因2　曲を探す道具の仕組み（人気の順に並べる・一度出した曲は出さない）の跡があるか
  原因3　結論3の動きは、参加者の選んだ向きと一緒に動いているか

読むのは `データ/` と `書き出し/本実験/` の表だけ（発言・AIの文・メモリの文章は読まない）。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

import 実験1_仮説_共通 as C
import 実験1_一人ずつPCAに描く as P
import Uマトリクス_下じき as U

カフェ色 = {"A": "#c0392b", "B": "#1f618d"}
落ち着いたタグ = ["cafe", "coffee", "coffeehouse", "chill", "mellow", "relaxing", "lounge"]


def 用意() -> dict:
    d = C.用意()
    D = C.k.参加者の記録()
    T = D.ターン()
    番 = d["B"]["番号"]
    最後 = D.層["最後の8曲"].groupby(["participant_id", "task"]).song_id.apply(list)
    行 = []
    for r in d["組"][d["組"].メモリ == "なし"].itertuples():
        t = T[(T.participant_id == r.participant_id) & (T.task == r.task)].sort_values("turn")
        回 = [[番[s] for s in q if s in 番] for q in t.songs]
        八 = [番[s] for s in 最後.get((r.participant_id, r.task), []) if s in 番]
        行.append({"participant_id": r.participant_id, "task": r.task, "カフェ": r.カフェ,
                  "回": 回, "最後の8曲": 八})
    d["なし"] = pd.DataFrame(行)
    曲 = pd.read_csv(C.k.曲の表, usecols=["id", "tags", "popularity"]).drop_duplicates("id")
    曲 = 曲.set_index("id").reindex(list(番.keys()))
    d["人気"] = 曲.popularity.to_numpy(float)
    tg = 曲.tags.fillna("").str.lower()
    pat = r"(?<![a-z])(?:" + "|".join(落ち着いたタグ) + r")(?![a-z])"
    d["落ち着いた曲"] = np.where(tg.str.contains(pat, regex=True).to_numpy())[0]
    return d


def 重心(Y, j) -> np.ndarray:
    return Y[j].mean(axis=0)


def 地図(ax, B, 題: str) -> None:
    P.下じき(ax, B)
    ax.plot(0, 0, marker="x", ms=13, mew=3, color="black", zorder=9)
    ax.text(0.07, 0.1, "全曲の中心", fontsize=8.5, zorder=9)
    ax.set_title(題, fontsize=10.5)


def 矢印たち(ax, 始: np.ndarray, 終: np.ndarray, 色, 太さ=1.0, 透明=0.55) -> None:
    for a, b in zip(始, 終):
        ax.annotate("", xy=b, xytext=a, zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=色, lw=太さ, alpha=透明, shrinkA=0, shrinkB=0))


def 差の言葉(D: np.ndarray) -> str:
    """一組ずつの動き D（n×2）の平均と、向きの人数、符号順位検定（添えるだけ）。"""
    m = D.mean(axis=0)
    p1 = wilcoxon(D[:, 0]).pvalue if len(D) >= 6 else np.nan
    p2 = wilcoxon(D[:, 1]).pvalue if len(D) >= 6 else np.nan
    return (f"第1軸 {m[0]:+.2f}（左へ {int((D[:, 0] < 0).sum())}/{len(D)}組、p={p1:.3f}）　"
            f"第2軸 {m[1]:+.2f}（下へ {int((D[:, 1] < 0).sum())}/{len(D)}組、p={p2:.3f}）")


# ───────────────────────── 結論の図 ─────────────────────────

def 結論1(d: dict) -> None:
    B, g = d["B"], d["組"][d["組"].メモリ == "なし"]
    fig, ax = plt.subplots(figsize=(11, 9.6))
    地図(ax, B, "")
    印 = {"task1": "o", "task2": "s"}
    for (cf, k), h in g.groupby(["カフェ", "task"]):
        ax.scatter(h.重心_第1軸, h.重心_第2軸, s=26, marker=印[k], color=カフェ色[cf], alpha=0.45,
                   edgecolors="none", zorder=4)
        m = h[["重心_第1軸", "重心_第2軸"]].mean().to_numpy()
        ax.annotate("", xy=m, xytext=(0, 0), zorder=7,
                    arrowprops=dict(arrowstyle="-|>", color=カフェ色[cf], lw=2.6,
                                    ls="-" if k == "task1" else "--"))
        ax.scatter(*m, s=170, marker=印[k], color=カフェ色[cf], edgecolors="black", zorder=8,
                   label=f"カフェ{cf}・{'課題1' if k == 'task1' else '課題2'}（{len(h)}組）"
                         f"　{C.向きの言葉(m)}へ {np.linalg.norm(m):.2f}")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("結論1　メモリなしのAIが見せた曲の重心は、カフェ×課題の4つとも「遅い・穏やか・暗い・落ち着く」側\n"
                 "小さい印＝一組（一人の一課題）、大きい印と矢印＝4つの平均。80組中77組が、でたらめに同じ数を取ったときより中心から遠い",
                 fontsize=10.5)
    fig.tight_layout()
    C.書き出す(fig, "結論1_4つとも同じ側へ偏る_PCA.png")


def 結論2(d: dict) -> pd.DataFrame:
    """4回以上話した組で、1〜4回目と最後の回。円の半径＝5曲の分散の平方根（5曲の重心からの平均的な離れ）。"""
    B, n = d["B"], d["なし"]
    Y = B["Y"]
    h = n[n.回.map(len) >= 4]
    fig, ax = plt.subplots(figsize=(11, 9.6))
    地図(ax, B, "")
    色 = plt.get_cmap("viridis")(np.linspace(0, 0.92, 5))
    行 = []
    for i, 名 in enumerate(["1回目", "2回目", "3回目", "4回目", "最後の回"]):
        回たち = [r[i] if i < 4 else r[-1] for r in h.回]
        c = np.array([重心(Y, j) for j in 回たち])
        v = np.array([C.分散(Y[j]) for j in 回たち])
        m, 半 = c.mean(axis=0), float(np.sqrt(v.mean()))
        ax.add_patch(plt.Circle(m, 半, fill=False, color=色[i], lw=2.4, zorder=6))
        ax.scatter(*m, s=60, color=色[i], edgecolors="black", zorder=7,
                   label=f"{名}　分散の平均 {v.mean():.2f}（中央値 {np.median(v):.2f}）")
        行.append({"回": 名, "組": len(h), "分散の平均": float(v.mean()), "分散の中央値": float(np.median(v)),
                  "重心_第1軸": m[0], "重心_第2軸": m[1]})
    半 = float(np.sqrt(d["でたらめ"]))
    ax.add_patch(plt.Circle((0, 0), 半, fill=False, color="#555", ls="--", lw=1.4, zorder=6))
    ax.text(半 * 0.72, 半 * 0.72, f"でたらめに5曲（分散 {d['でたらめ']:.2f}）", fontsize=9, color="#555")
    ax.legend(loc="upper right", fontsize=9, title="円の色", title_fontsize=9)
    傾 = pd.read_csv(C.表の場所 / "表8_メモリなし_組ごとの変化.csv").分散_傾き.dropna()
    ax.set_title(f"結論2　会話を重ねても、AIが見せた5曲の分散は強まらない（4回以上話した{len(h)}組。同じ組だけで比べる）\n"
                 "円＝その回の5曲の広がり（半径＝分散の平方根。中心＝その回の5曲の重心の平均）。色は回の順\n"
                 f"一組ずつの傾き（3回以上の{len(傾)}組）：下がる {int((傾 < 0).sum())}組／上がる {int((傾 > 0).sum())}組",
                 fontsize=10.5)
    fig.tight_layout()
    C.書き出す(fig, "結論2_分散は回を追って強まらない_PCA.png")
    return pd.DataFrame(行)


def 二つの重心(d: dict, 終: str) -> pd.DataFrame:
    Y = d["B"]["Y"]
    行 = []
    for r in d["なし"].itertuples():
        if 終 == "おわりの2回" and len(r.回) < 4:
            continue
        if 終 == "最後の8曲" and not r.最後の8曲:
            continue
        a = 重心(Y, r.回[0] + r.回[1])
        b = 重心(Y, r.回[-2] + r.回[-1]) if 終 == "おわりの2回" else 重心(Y, r.最後の8曲)
        行.append({"participant_id": r.participant_id, "task": r.task, "カフェ": r.カフェ,
                  "はじめ_1": a[0], "はじめ_2": a[1], "終_1": b[0], "終_2": b[1]})
    return pd.DataFrame(行)


def 動きの図(d: dict, t: pd.DataFrame, 終名: str, 名: str, 題: str) -> list[str]:
    B = d["B"]
    fig, axs = plt.subplots(1, 2, figsize=(19, 9))
    文 = []
    for ax, cf in zip(axs, "AB"):
        h = t[t.カフェ == cf]
        A_ = h[["はじめ_1", "はじめ_2"]].to_numpy()
        Z = h[["終_1", "終_2"]].to_numpy()
        D = Z - A_
        地図(ax, B, "")
        左 = D[:, 0] < 0 if "おわり" in 終名 else D[:, 1] < 0
        矢印たち(ax, A_[左], Z[左], "#1f4e9c", 1.1)
        矢印たち(ax, A_[~左], Z[~左], "#e67e22", 1.1)
        ma, mz = A_.mean(axis=0), Z.mean(axis=0)
        ax.annotate("", xy=mz, xytext=ma, zorder=9,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=3.4, shrinkA=0, shrinkB=0))
        ax.scatter(*ma, s=90, color="white", edgecolors="black", zorder=10)
        s = 差の言葉(D)
        文.append(f"カフェ{cf}（{len(h)}組）：{s}")
        ax.set_title(f"カフェ{cf}（{len(h)}組）\n{s}", fontsize=9.8)
        ax.set_xlim(-3.4, 2.4); ax.set_ylim(-3.0, 1.6)
        for 字 in ax.texts:
            字.set_clip_on(True)
    D = t[["終_1", "終_2"]].to_numpy() - t[["はじめ_1", "はじめ_2"]].to_numpy()
    文.append(f"まとめて（{len(t)}組）：{差の言葉(D)}")
    色の意味 = "青＝左（暗い・落ち着く）へ動いた組、橙＝右へ" if "おわり" in 終名 else "青＝下（遅い・穏やか）へ動いた組、橙＝上へ"
    fig.suptitle(f"{題}\n細い矢印＝一組の「はじめの2回の重心 → {終名}の重心」。{色の意味}。黒い太い矢印＝平均（白丸が起点）\n"
                 f"{文[-1]}（p は符号順位検定。添えるだけ）", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    C.書き出す(fig, 名)
    return 文


def 結論5(d: dict) -> pd.DataFrame:
    Mu, 区画 = d["Mu"], d["区画"]
    n = d["なし"]
    割 = pd.concat([C.区画の割合(sum(r.回, []), 区画) for r in n.itertuples()], axis=1).fillna(0).mean(axis=1)
    全 = d["全曲の割合"]
    倍 = (割 / 全).reindex(Mu["札"]).fillna(0).to_numpy()
    fig, ax = plt.subplots(figsize=(15, 8.6))
    色 = plt.get_cmap("RdBu_r")((np.log2(np.clip(倍, 1 / 8, 8)) + 3) / 6)
    U.下じき(ax, Mu, 色=色, 名前つき=False)
    上 = 割.nlargest(6)
    for b, v in 上.items():
        い = Mu["札"] == b
        c = Mu["位置"][い].mean(axis=0)
        ax.text(c[0], c[1], f"{C.区画の名(Mu, b)}\n見せた曲の {100 * v:.0f}%（全曲では {100 * 全.get(b, 0):.1f}%）",
                ha="center", va="center", fontsize=9.5, fontweight="bold" if v > 0.1 else "normal", zorder=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.85))
    三 = 上.iloc[:3].sum()
    ax.set_title(f"結論5　メモリなしのAIが見せた曲（80組、一組を1票）は、folk・classical・bossa nova の3区画に {100 * 三:.0f}%"
                 f"（全曲では {100 * 全.reindex(上.index[:3]).sum():.0f}%）\n"
                 "U-Matrix の区画ごとに「見せた割合 ÷ 全曲の中の割合」（赤＝多く見せた、青＝少ない、1/8〜8倍）。"
                 "区画の所属だけを使い、地図の上の距離は使わない", fontsize=10.5)
    fig.tight_layout()
    C.書き出す(fig, "結論5_3つの区画に集中_Uマトリクス.png")
    return pd.DataFrame({"区画": 上.index, "名前": [C.区画の名(Mu, b) for b in 上.index],
                         "見せた割合": 上.values, "全曲の割合": 全.reindex(上.index).values})


def 結論6(d: dict) -> None:
    B = d["B"]
    q = pd.read_csv(C.表の場所 / "表4_メモリごとの向き強さ地点.csv").set_index("メモリ")
    g2 = pd.read_csv(C.表の場所 / "表5_課題2の一人ずつのずれ.csv")
    な = q.loc["なし", ["地点_第1軸", "地点_第2軸"]].to_numpy(float)
    fig, ax = plt.subplots(figsize=(11.5, 9.6))
    地図(ax, B, "")
    ax.annotate("", xy=な, xytext=(0, 0), zorder=7,
                arrowprops=dict(arrowstyle="-|>", color="#444", lw=3, ls="--"))
    ax.scatter(*な, s=300, marker="*", color="#6e6e6e", edgecolors="black", zorder=9)
    ax.text(な[0] - 0.15, な[1] - 0.28, "メモリなし（課題2、26人）", fontsize=9.5, ha="right", zorder=9)
    for m in C.メモリたち:
        h = g2[g2.群 == m]
        v = h[["ずれ_第1軸", "ずれ_第2軸"]].mean().to_numpy()
        色 = C.メモリ色[m]
        for r in h.itertuples():
            ax.scatter(な[0] + r.ずれ_第1軸, な[1] + r.ずれ_第2軸, s=22, color=色, alpha=0.6, zorder=6)
        ax.annotate("", xy=な + v, xytext=な, zorder=8,
                    arrowprops=dict(arrowstyle="-|>", color=色, lw=2.6, shrinkA=0, shrinkB=0))
        余 = q.loc[m, "メモリなしと同じ向きか（余弦）"]
        ax.text(*(な + v * 1.12 + np.array([0, 0.06 * (C.メモリたち.index(m) % 3 - 1)])),
                f"{m}（{int(q.loc[m, '人'])}人）{'' if 余 < -0.5 else ' ←同じ向き' if 余 > 0.5 else ' ←ずれ小'}",
                color=色, fontsize=9.5, fontweight="bold", zorder=9)
    ax.set_xlim(-3.0, 2.4); ax.set_ylim(-2.6, 1.6)
    for 字 in ax.texts:
        字.set_clip_on(True)
    ax.set_title("結論6　課題2で、8つのうち6つのメモリは、メモリなしの偏り（灰の点線の矢印）と反対の向きへ動いた\n"
                 "色の矢印＝そのメモリの人の重心の、同じカフェのメモリなしからのずれの平均（★を起点に描いた）。点＝一人ずつ\n"
                 "1つのメモリは2〜5人。動きの大きさは比べない。" + C.M05の注, fontsize=10)
    fig.tight_layout()
    C.書き出す(fig, "結論6_6つのメモリは反対の向き_PCA.png")


# ───────────────────────── 原因を分ける確かめ ─────────────────────────

def 原因1(d: dict, t4: pd.DataFrame) -> pd.DataFrame:
    """課題が求める音楽の代わり：聞き手が『落ち着いた系』のタグを付けた曲。"""
    B, Y = d["B"], d["B"]["Y"]
    n = d["なし"]
    L = d["落ち着いた曲"]
    点 = {
        "全曲（109,269曲）": np.zeros(2),
        f"「落ち着いた系」のタグの曲（{len(L):,}曲）": Y[L].mean(axis=0),
        "AIが見せた曲・1回目（80組）": np.mean([重心(Y, r.回[0]) for r in n.itertuples()], axis=0),
        "AIが見せた曲・会話ぜんぶ（80組）": np.mean([重心(Y, sum(r.回, [])) for r in n.itertuples()], axis=0),
        "参加者が最後に選んだ8曲（80組）": t4[["終_1", "終_2"]].mean().to_numpy(),
    }
    色 = ["black", "#8e44ad", "#16a085", "#2c3e50", "#d35400"]
    印 = ["x", "D", "o", "s", "^"]
    fig, axs = plt.subplots(1, 2, figsize=(20, 9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    地図(ax, B, "")
    H, xe, ye = np.histogram2d(Y[L, 0], Y[L, 1], bins=40, range=[[B["xe"][0], B["xe"][-1]], [B["ye"][0], B["ye"][-1]]])
    ax.contour((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, H.T, levels=4, colors="#8e44ad", linewidths=1.1, zorder=5)
    for (名, p), c, m in zip(点.items(), 色, 印):
        ax.scatter(*p, s=220 if m != "x" else 160, marker=m, color=c, edgecolors="white" if m != "x" else None,
                   linewidths=1.2, zorder=9, label=f"{名}　({p[0]:+.2f}, {p[1]:+.2f})")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"紫の等高線＝聞き手が {'・'.join(落ち着いたタグ)} のどれかのタグを付けた曲の濃さ\n"
                 "（Music4All のタグ。AIもこの研究も作っていない、人が付けた言葉）", fontsize=10)
    ax = axs[1]
    区画, Mu = d["区画"], d["Mu"]
    見 = pd.concat([C.区画の割合(sum(r.回, []), 区画) for r in n.itertuples()], axis=1).fillna(0).mean(axis=1)
    落 = C.区画の割合(list(L), 区画)
    全 = d["全曲の割合"]
    選 = list(見.nlargest(8).index)
    x = np.arange(len(選))
    for k, (s, c, 名) in enumerate([(全, "#bbbbbb", "全曲"), (落, "#8e44ad", "「落ち着いた系」タグの曲"),
                                   (見, "#2c3e50", "メモリなしのAIが見せた曲")]):
        ax.bar(x + (k - 1) * 0.27, 100 * s.reindex(選).fillna(0), 0.27, color=c, label=名)
    ax.set_xticks(x)
    ax.set_xticklabels([C.区画の名(Mu, b).replace("／", "\n") for b in 選], fontsize=8.5)
    ax.set_ylabel("その区画に入る割合（%）")
    ax.legend(fontsize=9)
    ax.set_title("同じ区画（U-Matrix）で、3つの曲の集まりをくらべる", fontsize=10)
    C.枠を整える(ax)
    fig.suptitle("原因1　「カフェの選曲という課題」で説明できる部分：人が「落ち着いた音楽」と呼ぶ曲は、地図のどこにあるか",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    C.書き出す(fig, "原因1_課題が求める音楽はどこにあるか_PCAとUマトリクス.png")
    out = pd.DataFrame([{"もの": k, "第1軸": v[0], "第2軸": v[1]} for k, v in 点.items()])
    out2 = pd.DataFrame({"区画": 選, "名前": [C.区画の名(Mu, b) for b in 選], "全曲": 全.reindex(選).values,
                         "落ち着いた系タグ": 落.reindex(選).fillna(0).values, "AIが見せた曲": 見.reindex(選).values})
    C.表を書く(out2, "表11_原因1_区画の割合.csv")
    return out


def 原因2(d: dict) -> pd.DataFrame:
    """道具の仕組みの跡：見せた曲の人気（Music4All の popularity）。回ごと。"""
    B, 人気 = d["B"], d["人気"]
    n = d["なし"]
    Y = B["Y"]
    行 = []
    for r in n.itertuples():
        for i, j in enumerate(r.回):
            行.append({"回": i + 1, "人気": float(np.nanmean(人気[j])), "組": f"{r.participant_id}{r.task}"})
    t = pd.DataFrame(行)
    L = d["落ち着いた曲"]
    fig, axs = plt.subplots(1, 2, figsize=(19, 8.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    P.下じき(ax, B)
    全見 = np.unique(np.concatenate([np.concatenate(r.回) for r in n.itertuples()]).astype(int))
    sc = ax.scatter(Y[全見, 0], Y[全見, 1], c=人気[全見], cmap="plasma", s=9, vmin=0, vmax=80, zorder=5)
    fig.colorbar(sc, ax=ax, fraction=0.04, label="人気（Music4All の popularity、0〜100）")
    ax.set_title(f"メモリなしのAIが見せた曲（{len(全見):,}曲）を、人気の色で置いた", fontsize=10)
    ax = axs[1]
    m = t.groupby("回").人気.agg(["mean", "size"])
    m = m[m["size"] >= 5]
    for _, g in t.groupby("組"):
        ax.plot(g.回, g.人気, color="#999", lw=0.5, alpha=0.35)
    ax.plot(m.index, m["mean"], color="black", lw=3, marker="o", label="その回まで話した組の平均")
    for nm, v, c in [("全曲の平均", np.nanmean(人気), "#888"), ("「落ち着いた系」タグの曲の平均", np.nanmean(人気[L]), "#8e44ad")]:
        ax.axhline(v, color=c, ls="--", lw=1.5, label=f"{nm} {v:.1f}")
    ax.set_xlabel("何回目か"); ax.set_ylabel("その回の5曲の人気の平均")
    ax.legend(fontsize=9); C.枠を整える(ax)
    fig.suptitle("原因2　「その他（曲を探す道具）」の跡：検索の結果は、当てはまった語の数 → 点数 → 人気の順に並ぶ。一度見せた曲は二度と出ない",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    C.書き出す(fig, "原因2_道具の仕組みの跡_人気_PCA.png")
    return t


def 原因3(d: dict, t3: pd.DataFrame, t4: pd.DataFrame) -> dict:
    """結論3の動き（AI：はじめ→おわり）と、参加者が選んだ向き（はじめ→最後の8曲）が、一組の中で一緒に動くか。"""
    t = t3.merge(t4, on=["participant_id", "task", "カフェ"], suffixes=("", "_8"))
    ai = t[["終_1", "終_2"]].to_numpy() - t[["はじめ_1", "はじめ_2"]].to_numpy()
    人 = t[["終_1_8", "終_2_8"]].to_numpy() - t[["はじめ_1_8", "はじめ_2_8"]].to_numpy()
    r1, p1 = spearmanr(ai[:, 0], 人[:, 0])
    r2, p2 = spearmanr(ai[:, 1], 人[:, 1])
    # 数え方から自動で生じる分を除く：最後の8曲から、おわりの2回に見せた曲を抜いて測り直す
    Y = d["B"]["Y"]
    n = d["なし"].set_index(["participant_id", "task"])
    抜, 残る組 = [], []
    for i, r in enumerate(t.itertuples()):
        q = n.loc[(r.participant_id, r.task)]
        後 = set(q.回[-2] + q.回[-1])
        八 = [j for j in q.最後の8曲 if j not in 後]
        if len(八) >= 2:
            抜.append(重心(Y, 八) - 重心(Y, q.回[0] + q.回[1]))
            残る組.append(i)
    抜 = np.array(抜)
    r1b, p1b = spearmanr(ai[残る組, 0], 抜[:, 0])
    r2b, p2b = spearmanr(ai[残る組, 1], 抜[:, 1])
    fig, axs = plt.subplots(1, 2, figsize=(15, 7))
    for ax, k, r, p, 名 in [(axs[0], 0, r1, p1, "第1軸（暗い・落ち着く ← → 明るい・踊れる）"),
                            (axs[1], 1, r2, p2, "第2軸（遅い・穏やか ← → 速い・勢いがある）")]:
        ax.scatter(人[:, k], ai[:, k], c=[カフェ色[c] for c in t.カフェ], s=36, alpha=0.8)
        ax.axhline(0, color="#ccc"); ax.axvline(0, color="#ccc")
        ax.set_xlabel("参加者：はじめの2回 → 最後に選んだ8曲 の動き")
        ax.set_ylabel("AI：はじめの2回 → おわりの2回 の動き")
        rb, pb = (r1b, p1b) if k == 0 else (r2b, p2b)
        ax.set_title(f"{名}\n順位相関 {r:+.2f}（p={p:.3f}、{len(t)}組）　"
                     f"おわりの2回の曲を8曲から抜くと {rb:+.2f}（p={pb:.3f}、{len(残る組)}組）", fontsize=10)
        C.枠を整える(ax)
    fig.suptitle("原因3　AIの「はじめ→おわり」の動きは、参加者が選んだ向きと一緒に動いているか（一組＝1点、赤＝カフェA、青＝カフェB）\n"
                 "注意：最後の8曲には、おわりの回に見せた曲が入りうる。そのため、相関の一部は数え方から自動的に生じる",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    C.書き出す(fig, "原因3_AIの動きと参加者の向き.png")
    return {"組": len(t), "第1軸の順位相関": r1, "p1": p1, "第2軸の順位相関": r2, "p2": p2,
            "抜いた組": len(残る組), "抜いた第1軸": r1b, "p1b": p1b, "抜いた第2軸": r2b, "p2b": p2b}


def main() -> None:
    d = 用意()
    pd.set_option("display.width", 250)
    結論1(d)
    print(結論2(d).round(3).to_string())
    t3 = 二つの重心(d, "おわりの2回")
    t4 = 二つの重心(d, "最後の8曲")
    for s in 動きの図(d, t3, "おわりの2回", "結論3_はじめからおわりへ暗い側_PCA.png",
                     "結論3　AIが見せた曲の、はじめの2回 → おわりの2回（メモリなし、4回以上話した組）：カフェAでは「暗い・落ち着く」側へ動いた。カフェBでは見られなかった"):
        print("結論3", s)
    for s in 動きの図(d, t4, "最後に選んだ8曲", "結論4_はじめから選んだ8曲へ遅い側_PCA.png",
                     "結論4　AIがはじめの2回に見せた曲 → 参加者が最後に選んだ8曲（メモリなし80組）：「遅い・穏やか」側へ。「暗い・落ち着く」側へも動いた"):
        print("結論4", s)
    print(結論5(d).round(3).to_string())
    結論6(d)
    print(原因1(d, t4).round(3).to_string())
    t = 原因2(d)
    print("人気 回ごと", t.groupby("回").人気.mean().round(1).head(8).tolist(),
          "全曲", round(float(np.nanmean(d["人気"])), 1), "落ち着いた", round(float(np.nanmean(d["人気"][d["落ち着いた曲"]])), 1))
    傾 = t.groupby("組").apply(lambda g: np.polyfit(g.回, g.人気, 1)[0] if len(g) >= 3 else np.nan).dropna()
    print("人気の傾き 下がる", int((傾 < 0).sum()), "上がる", int((傾 > 0).sum()), "中央値", round(float(傾.median()), 2))
    print(原因3(d, t3, t4))
    t3.to_csv(C.表の場所 / "表10_結論3と4の重心.csv", index=False, encoding="utf-8-sig")
    t4.to_csv(C.表の場所 / "表10b_結論4の重心.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
