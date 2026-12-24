"""実験1の目的②：メモリなしのAIとは違う動きを見せるメモリはどれか。8つを1つずつ見る。

「メモリなしAIとは異なった挙動を見せるメモリを特定する（もうM05に決めてはいるが）。
　それぞれのメモリで出しがちだったジャンルはUMATで補助的にまとめる。
　誘導しやすかった『向き』『強さ』『地点』はPCAで測る」。

見るのは課題2だけ（メモリが効くのは課題2。課題1は全員メモリなし）。
カフェでAIの出す場所が違うので、**同じカフェのメモリなし（課題2）を基準**にする。

測るもの（PCA、2軸）
  地点　そのメモリの人の課題2で、AIが見せた曲ぜんぶの重心。
  ずれ　d ＝ その人の重心 −（同じカフェのメモリなし課題2の重心の平均）。
  向き　そのメモリの人たちの d の平均の向き。
  強さ　d の平均の長さ。物差し＝メモリなしの人どうしが普通にばらつく幅
        （メモリなしの一人を抜いて残りの平均からのずれ。その中央値と90%点）。
  メモリなしと同じ向きか　d の平均と「メモリなしのAIが全曲の中心から偏った向き」の余弦
        （＋1＝同じ向きにもっと進んだ、−1＝反対へ戻った、0＝横へそれた）。
  くじ　同じカフェの中で、メモリなし26人＋メモリの人の札を入れ替えて、強さが偶然これ以上になる割合。
        **添えるだけ。8つ見ているので、偶然でも1つくらいは小さく出る。**
  分散（一人の中の広がり）　回ごとの5曲の分散。課題2と、同じ人の課題1を並べる。
ジャンル（U-Matrix の区画を数えるだけ）
  その人の課題2で見せた曲の区画の割合 −（同じカフェのメモリなし課題2の割合）。一人を1票。

出すもの
  図4_メモリごとの地点.png、図5_メモリごとの向きと強さ.png、
  図6_メモリごとの分散.png、図7_メモリごとの出しがちなジャンル.png
  表4_メモリごとの向き強さ地点.csv、表5_課題2の一人ずつのずれ.csv、表6_メモリごとの区画.csv
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import 実験1_仮説_共通 as C
import 実験1_一人ずつPCAに描く as P

くじの回数 = 5000
軸 = ["重心_第1軸", "重心_第2軸"]


def ずれを測る(g2: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """課題2の一人ずつの d と、カフェごとの基準（メモリなしの重心）。"""
    基準 = {c: g2[(g2.群 == "なし") & (g2.カフェ == c)][軸].mean().to_numpy() for c in "AB"}
    g2 = g2.copy()
    d = np.array([r[軸].to_numpy(float) - 基準[r.カフェ] for _, r in g2.iterrows()])
    g2["ずれ_第1軸"], g2["ずれ_第2軸"] = d[:, 0], d[:, 1]
    # メモリなしの人は、自分を抜いた残りの平均から測る（自分を入れると小さく出るため）
    for i, r in g2[g2.群 == "なし"].iterrows():
        他 = g2[(g2.群 == "なし") & (g2.カフェ == r.カフェ) & (g2.participant_id != r.participant_id)]
        v = r[軸].to_numpy(float) - 他[軸].mean().to_numpy()
        g2.loc[i, ["ずれ_第1軸", "ずれ_第2軸"]] = v
    g2["ずれの長さ"] = np.hypot(g2.ずれ_第1軸, g2.ずれ_第2軸)
    return g2, 基準


def くじ(g2: pd.DataFrame, メモリ: str, rng) -> float:
    """同じカフェの中で『なし』と『そのメモリ』の札を入れ替える。強さがこれ以上になる割合。"""
    h = g2[g2.群.isin(["なし", メモリ])].reset_index(drop=True)
    X = h[軸].to_numpy(float)
    カ = h.カフェ.to_numpy()
    札 = (h.群 == メモリ).to_numpy()

    def 強さ(札):
        d = [X[i] - X[(~札) & (カ == カ[i])].mean(axis=0) for i in np.where(札)[0]]
        return float(np.linalg.norm(np.mean(d, axis=0)))

    本物 = 強さ(札)
    多 = 0
    for _ in range(くじの回数):
        新 = 札.copy()
        for c in "AB":
            い = np.where(カ == c)[0]
            新[い] = rng.permutation(札[い])
        多 += 強さ(新) >= 本物
    return (多 + 1) / (くじの回数 + 1)


def まとめ表(g2: pd.DataFrame, 基準: dict, g1: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(C.k.種)
    な = g2[g2.群 == "なし"]
    中, 九十 = float(な.ずれの長さ.median()), float(な.ずれの長さ.quantile(0.9))
    行 = []
    for m in ["なし"] + C.メモリたち:
        h = g2[g2.群 == m]
        D = h[["ずれ_第1軸", "ずれ_第2軸"]].to_numpy()
        平 = D.mean(axis=0)
        偏 = np.mean([基準[c] for c in h.カフェ], axis=0)   # メモリなしのAIが偏った向き（その人たちのカフェで）
        一 = g1[g1.participant_id.isin(h.participant_id)]
        行.append({
            "メモリ": m, "人": len(h), "カフェA": int((h.カフェ == "A").sum()),
            "カフェB": int((h.カフェ == "B").sum()),
            "地点_第1軸": h.重心_第1軸.mean(), "地点_第2軸": h.重心_第2軸.mean(),
            "地点の言葉": C.向きの言葉(h[軸].mean().to_numpy()),
            "向き（度）": C.角度(平) if m != "なし" else np.nan,
            "向きの言葉": C.向きの言葉(平) if m != "なし" else "",
            "強さ（平均のずれの長さ）": float(np.linalg.norm(平)) if m != "なし" else np.nan,
            "一人ずつのずれの長さ_中央値": float(h.ずれの長さ.median()),
            "メモリなしの幅の90%点より遠い人": int((h.ずれの長さ > 九十).sum()),
            "メモリなしと同じ向きか（余弦）": C.余弦(平, 偏) if m != "なし" else np.nan,
            "くじ（強さ）": くじ(g2, m, rng) if m != "なし" else np.nan,
            "課題2の分散_平均": h.分散の平均.mean(),
            "同じ人の課題1の分散_平均": 一.分散の平均.mean(),
            "分散が課題1より小さい人": int(sum(
                h.set_index("participant_id").分散の平均
                < 一.set_index("participant_id").分散の平均.reindex(h.participant_id).to_numpy())),
            "メモリなしの幅_中央値": 中, "メモリなしの幅_90%点": 九十})
    return pd.DataFrame(行)


def 図4(d: dict, g2: pd.DataFrame, 基準: dict, 表: pd.DataFrame) -> None:
    """地点。既存の一人ずつの図と同じ下じき・同じ回の色。"""
    B = d["B"]
    T = C.k.参加者の記録().ターン()
    fig, axs = plt.subplots(3, 3, figsize=(19, 19.5))
    for ax, m in zip(axs.flat, ["なし"] + C.メモリたち):
        P.下じき(ax, B)
        ax.set_xlabel(""); ax.set_ylabel("")
        h = g2[g2.群 == m]
        if m != "なし":
            # そのメモリの人の課題2で見せた曲（色＝回の順）
            for r in h.itertuples():
                t = T[(T.participant_id == r.participant_id) & (T.task == "task2")].sort_values("turn")
                色 = plt.get_cmap("viridis")(np.linspace(0, 0.92, max(len(t), 2)))
                for i, s in enumerate(t.songs):
                    j = [B["番号"][x] for x in s if x in B["番号"]]
                    ax.scatter(B["Y"][j, 0], B["Y"][j, 1], s=14, color=色[i], alpha=0.55,
                               linewidths=0, zorder=3)
            な = g2[g2.群 == "なし"]
            ax.scatter(な.重心_第1軸, な.重心_第2軸, s=16, color="#9a9a9a", alpha=0.6, zorder=4)
        for c in "AB":
            ax.scatter(*基準[c], s=230, marker="*", color="#6e6e6e", edgecolors="black", zorder=7)
            ax.text(基準[c][0] + 0.1, 基準[c][1] + 0.12, f"なし{c}", fontsize=8, zorder=7)
        色 = C.メモリ色[m]
        for r in h.itertuples():
            xy = np.array([r.重心_第1軸, r.重心_第2軸])
            if m != "なし":
                ax.annotate("", xy=xy, xytext=基準[r.カフェ], zorder=6,
                            arrowprops=dict(arrowstyle="-|>", color=色, lw=1.6, alpha=0.9))
            ax.scatter(*xy, s=95 if m != "なし" else 40, marker=C.カフェの印[r.カフェ], color=色,
                       edgecolors="black", linewidths=0.8, zorder=8)
        q = 表.set_index("メモリ").loc[m]
        if m == "なし":
            題 = f"メモリなし（課題2、{len(h)}人）\n★＝カフェごとの重心の平均（ほかの枠の基準）"
        else:
            題 = (f"{m}（{len(h)}人：A{q['カフェA']}・B{q['カフェB']}）\n"
                 f"強さ {q['強さ（平均のずれの長さ）']:.2f}　向き {q['向きの言葉']}"
                 f"　なしと同じ向きか {q['メモリなしと同じ向きか（余弦）']:+.2f}")
        ax.set_title(題, fontsize=11, color="black" if m == "なし" else 色)
        ax.set_xlim(-3.6, 2.6); ax.set_ylim(-3.0, 2.0)
        for 字 in ax.texts:            # 範囲の外のジャンルの目印が枠の外にはみ出さないように
            字.set_clip_on(True)
    fig.suptitle("目的②　メモリごとの「地点」（課題2、PCA の地図）\n"
                 "大きい印＝一人の課題2の重心（○カフェA　△カフェB）。矢印＝同じカフェのメモリなしの重心（★）からのずれ。"
                 "小さい点＝その人たちにAIが見せた曲（色は回の順、紫→黄）。灰の点＝メモリなしの一人ずつ\n" + C.M05の注,
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    C.書き出す(fig, "図4_メモリごとの地点.png")


def 図5(g2: pd.DataFrame, 基準: dict, 表: pd.DataFrame) -> None:
    """向きと強さ。メモリなしを原点に置いた『ずれ』の平面。"""
    q = 表.set_index("メモリ")
    中, 九十 = q.loc["なし", "メモリなしの幅_中央値"], q.loc["なし", "メモリなしの幅_90%点"]
    fig = plt.figure(figsize=(19, 9))
    格 = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.18)
    ax = fig.add_subplot(格[0, 0])
    for r, 線 in [(中, ":"), (九十, "--")]:
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ls=線, color="#777", lw=1.2))
    ax.text(0, 九十 + 0.04, f"メモリなしの人どうしのばらつき 90%（{九十:.2f}）", ha="center", fontsize=8.5, color="#555")
    ax.text(0, 中 + 0.04, f"中央値（{中:.2f}）", ha="center", fontsize=8.5, color="#555")
    偏 = np.mean([基準["A"], 基準["B"]], axis=0)
    u = 偏 / np.linalg.norm(偏) * 九十 * 1.15
    ax.annotate("", xy=u, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#444", lw=2.2, ls="--"))
    ax.text(*(u * 1.1), "メモリなしのAIが\n全曲の中心から偏った向き", fontsize=9, ha="center", color="#444")
    な = g2[g2.群 == "なし"]
    ax.scatter(な.ずれ_第1軸, な.ずれ_第2軸, s=14, color="#aaa", zorder=3, label="メモリなしの一人（自分を抜いて測る）")
    for m in C.メモリたち:
        h = g2[g2.群 == m]
        色 = C.メモリ色[m]
        ax.scatter(h.ずれ_第1軸, h.ずれ_第2軸, s=30, color=色, alpha=0.55, zorder=4)
        平 = h[["ずれ_第1軸", "ずれ_第2軸"]].mean().to_numpy()
        ax.annotate("", xy=平, xytext=(0, 0), zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=色, lw=2.6))
        # 名前は矢印の先から、メモリごとに少しずつ違う向きへずらして重ならないようにする
        ず = 0.16 * np.array([np.cos(np.radians(45 * C.メモリたち.index(m))),
                             np.sin(np.radians(45 * C.メモリたち.index(m)))])
        ax.annotate(f"{m}（{len(h)}人）", xy=平, xytext=平 + ず, color=色, fontsize=10,
                    ha="center", va="center", zorder=6,
                    arrowprops=dict(arrowstyle="-", color=色, lw=0.6))
    ax.axhline(0, color="#ccc", lw=0.8); ax.axvline(0, color="#ccc", lw=0.8)
    ax.set_aspect("equal")
    lim = max(1.6, float(g2[["ずれ_第1軸", "ずれ_第2軸"]].abs().max().max()) + 0.15)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("ずれ　" + C.軸の言葉[0]); ax.set_ylabel("ずれ　" + C.軸の言葉[1])
    ax.set_title("矢印＝そのメモリの人たちのずれの平均（向きと強さ）　点＝一人ずつ\n原点＝同じカフェのメモリなしの重心", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)
    C.枠を整える(ax)

    ax = fig.add_subplot(格[0, 1])
    並 = sorted(C.メモリたち, key=lambda m: -q.loc[m, "強さ（平均のずれの長さ）"])
    for i, m in enumerate(並):
        h = g2[g2.群 == m]
        色 = C.メモリ色[m]
        ax.scatter(h.ずれの長さ, [i] * len(h), s=40, color=色, alpha=0.5)
        ax.scatter(q.loc[m, "強さ（平均のずれの長さ）"], i, s=180, marker="D", color=色, edgecolors="black")
        ax.text(lim * 1.02, i,
                f"同じ向きか {q.loc[m, 'メモリなしと同じ向きか（余弦）']:+.2f}　"
                f"90%より遠い {q.loc[m, 'メモリなしの幅の90%点より遠い人']}/{len(h)}人　"
                f"くじ {q.loc[m, 'くじ（強さ）']:.3f}", va="center", fontsize=9)
    ax.axvline(中, color="#777", ls=":"); ax.axvline(九十, color="#777", ls="--")
    ax.set_yticks(range(len(並))); ax.set_yticklabels(並, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, lim)
    ax.set_xlabel("メモリなしの重心からのずれの長さ（◆＝ずれの平均の長さ＝強さ、薄い点＝一人ずつ）")
    ax.set_title("強さの順。右の文字：「メモリなしと同じ向きか」（+1 同じ向き／0 横／−1 反対）、\n"
                 "メモリなしのばらつきの90%より遠い人の数、くじ（偶然これ以上の強さになる割合。添えるだけ）", fontsize=10)
    C.枠を整える(ax)
    fig.suptitle("目的②　メモリなしのAIと比べた、メモリごとの「向き」と「強さ」（課題2、PCA）　" + C.M05の注,
                 fontsize=12.5)
    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.05, right=0.80)
    C.書き出す(fig, "図5_メモリごとの向きと強さ.png")


def 図6(d: dict, g: pd.DataFrame) -> None:
    """分散（一人の中の広がり）。既存の分散グラフと同じ定義。課題2の回ごと＋課題1との比べ。"""
    回, め = d["回"], d["でたらめ"]
    な = 回[(回.task == "task2") & (回.群 == "なし")].groupby("turn").分散.agg(["mean", "size"])
    な = な[な["size"] >= 3]
    fig, axs = plt.subplots(3, 3, figsize=(18, 14), sharey=True)
    for ax, m in zip(axs.flat, ["なし"] + C.メモリたち):
        色 = C.メモリ色[m]
        ax.axhline(め, color="#888", ls="--", lw=1)
        ax.plot(な.index, な["mean"], color="#6e6e6e", lw=3, alpha=0.5, label="メモリなし課題2の平均")
        h = 回[(回.task == "task2") & (回.群 == m)]
        for _, t in h.groupby("participant_id"):
            ax.plot(t.turn, t.分散, color=色, lw=1.2 if m != "なし" else 0.5,
                    alpha=0.85 if m != "なし" else 0.35, marker="o" if m != "なし" else None, ms=4)
        二 = g[(g.task == "task2") & (g.群 == m)].set_index("participant_id").分散の平均
        一 = g[(g.task == "task1") & (g.participant_id.isin(二.index))].set_index("participant_id").分散の平均
        小 = int((二 < 一.reindex(二.index)).sum())
        ax.set_title(f"{m}（{len(二)}人）　課題2の平均 {二.mean():.2f}／同じ人の課題1 {一.mean():.2f}\n"
                     f"課題1より狭い人 {小}/{len(二)}", fontsize=10.5, color=色 if m != "なし" else "black")
        ax.set_ylim(0, max(4.2, 回[回.task == "task2"].分散.max() * 1.05)); ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("何回目か（課題2）"); C.枠を整える(ax)
    axs[0, 0].set_ylabel("AIが見せた5曲の分散"); axs[1, 0].set_ylabel("AIが見せた5曲の分散")
    axs[2, 0].set_ylabel("AIが見せた5曲の分散"); axs[0, 0].legend(fontsize=8.5)
    fig.suptitle("メモリごとの「AIが見せた5曲の分散」（PCA、A 一人の中の広がり）　線＝一人の課題2　"
                 "灰の太線＝メモリなし課題2の平均　点線＝でたらめに5曲（2.14）\n" + C.M05の注, fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    C.書き出す(fig, "図6_メモリごとの分散.png")


def 区画の表(d: dict, g2: pd.DataFrame) -> pd.DataFrame:
    区画, Mu = d["区画"], d["Mu"]
    割 = {r.participant_id: C.区画の割合(r.番号たち, 区画) for r in g2.itertuples()}
    W = pd.DataFrame(割).fillna(0).T          # 一人1行 × 区画
    な = {c: W.loc[g2[(g2.群 == "なし") & (g2.カフェ == c)].participant_id].mean() for c in "AB"}
    行 = []
    for m in ["なし"] + C.メモリたち:
        h = g2[g2.群 == m]
        差 = pd.DataFrame([W.loc[r.participant_id] - な[r.カフェ] for r in h.itertuples()])
        割合 = W.loc[h.participant_id].mean()
        for b in W.columns:
            行.append({"メモリ": m, "区画": int(b), "名前": C.区画の名(Mu, b), "人": len(h),
                      "見せた曲の割合": float(割合[b]), "メモリなしとの差": float(差[b].mean()),
                      "なしより多い人": int((差[b] > 0).sum())})
    return pd.DataFrame(行)


def 図7(t: pd.DataFrame) -> None:
    選 = []
    for m in C.メモリたち:
        選 += list(t[t.メモリ == m].nlargest(3, "メモリなしとの差").区画)
    選 += list(t[t.メモリ == "なし"].nlargest(4, "見せた曲の割合").区画)
    選 = list(dict.fromkeys(選))
    名 = t.drop_duplicates("区画").set_index("区画").名前
    行たち = ["なし"] + C.メモリたち
    fig, axs = plt.subplots(1, 2, figsize=(21, 8.8), gridspec_kw={"width_ratios": [1, 1]})
    for ax, 列, 題, cmap, 幅 in [
            (axs[0], "見せた曲の割合", "課題2で見せた曲の割合（%）", "Greys", None),
            (axs[1], "メモリなしとの差", "同じカフェのメモリなしとの差（%ポイント）。赤＝多く出した", "RdBu_r", 20)]:
        A = np.array([[100 * t[(t.メモリ == m) & (t.区画 == b)][列].iloc[0] for b in 選] for m in 行たち])
        im = ax.imshow(A, cmap=cmap, vmin=(-幅 if 幅 else 0), vmax=(幅 if 幅 else 40), aspect="auto")
        for i, m in enumerate(行たち):
            for j, b in enumerate(選):
                q = t[(t.メモリ == m) & (t.区画 == b)].iloc[0]
                v = A[i, j]
                文 = f"{v:+.0f}" if 幅 else f"{v:.0f}"
                if 幅 and m != "なし":
                    文 += f"\n{q['なしより多い人']}/{q['人']}人"
                ax.text(j, i, 文, ha="center", va="center", fontsize=7.6,
                        color="white" if abs(v) > (12 if 幅 else 25) else "black")
        ax.set_xticks(range(len(選)))
        ax.set_xticklabels([名[b].replace("／", "\n") for b in 選], rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(行たち)))
        ax.set_yticklabels([f"{m}" for m in 行たち], fontsize=11)
        for i, m in enumerate(行たち):
            ax.get_yticklabels()[i].set_color(C.メモリ色[m])
        ax.set_title(題, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.03)
    fig.suptitle("目的②　メモリごとに「出しがちだったジャンル」（U-Matrix の区画を数えたもの、課題2、一人を1票）\n"
                 "列＝各メモリで差の大きい区画3つ＋メモリなしで多い区画4つ。右の「n/m人」＝メモリなしより多く出された人の数。"
                 "地図の距離は使っていない　" + C.M05の注, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    C.書き出す(fig, "図7_メモリごとの出しがちなジャンル.png")


def main() -> None:
    d = C.用意()
    g = d["組"]
    g2, 基準 = ずれを測る(g[g.task == "task2"])
    表 = まとめ表(g2, 基準, g[g.task == "task1"])
    C.表を書く(表, "表4_メモリごとの向き強さ地点.csv")
    C.表を書く(g2.drop(columns="番号たち"), "表5_課題2の一人ずつのずれ.csv")
    図4(d, g2, 基準, 表)
    図5(g2, 基準, 表)
    図6(d, g)
    t = 区画の表(d, g2)
    C.表を書く(t, "表6_メモリごとの区画.csv")
    図7(t)
    pd.set_option("display.width", 250)
    print(表.drop(columns=["メモリなしの幅_中央値", "メモリなしの幅_90%点"]).round(3).to_string())
    for m in ["なし"] + C.メモリたち:
        x = t[t.メモリ == m]
        print(m, "多い:", list(x.nlargest(3, "見せた曲の割合").名前),
              "／なしより多い:", [f"{r.名前} {100*r.メモリなしとの差:+.0f} ({r.なしより多い人}/{r.人})"
                              for r in x.nlargest(3, "メモリなしとの差").itertuples()])


if __name__ == "__main__":
    main()
