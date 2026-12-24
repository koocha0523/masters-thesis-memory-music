"""手法3：853ジャンルのコレスポンデンス分析（数量化III類）。

決定。
  材料  **全109,269曲 × 853ジャンルの0/1だけ**（1,433曲に絞らない）
  条件  最初から色分け／層 4層すべて／練習は外す／種 42（この手法は種に左右されない）

計算:
  P  = N / N の合計、r = 行の合計、c = 列の合計
  S  = Dr^(-1/2) (P − r cᵀ) Dc^(-1/2)   の特異値分解
  軸の慣性 = 特異値の2乗。全慣性 = その合計
  曲の座標 = Dr^(-1/2) U Σ、ジャンルの座標 = Dc^(-1/2) V Σ

  853列しかないので、SᵀS（853×853）を作って固有値分解すれば**全部の軸が厳密に出る**。
  SᵀS = AᵀA − √c √cᵀ（A = Dr^(-1/2) P Dc^(-1/2)）。導き方は本レポートの付録。

  表が**つながっていない塊**に分かれていると、特異値1.0の「自明な軸」が塊の数−1本だけ出て、
  それが上位の軸を占領する。**自明な軸は落とし、いちばん大きい塊だけの計算も並べて出す。**

出すもの（結果/手法_コレスポンデンス分析/ の下）:
  慣性.csv / 塊.csv / ジャンルの座標.csv / 忠実さ.csv / 狭まりと移動.csv
  図1_曲の地図.png / 図2_ジャンルの地図.png / 図3_層ごと.png / 図4_図から距離が読めるか.png
  図5_慣性の落ち方.png

使い方:
    uv run python 手法_コレスポンデンス分析.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

import 手法_共通 as k  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "AppleGothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
出し先 = k.HERE / "結果/手法_コレスポンデンス分析"
層の順 = ["見せた曲", "試聴", "選ぶ操作", "最後の8曲"]


def 塊を数える(G) -> tuple[int, np.ndarray]:
    """曲とジャンルを線でつないだ図が、いくつの塊に分かれているかを数える。"""
    from scipy.sparse.csgraph import connected_components

    n, m = G.shape
    上 = sparse.hstack([sparse.csr_matrix((n, n)), G])
    下 = sparse.hstack([G.T, sparse.csr_matrix((m, m))])
    B = sparse.vstack([上, 下]).tocsr()
    数, ラベル = connected_components(B, directed=False)
    return 数, ラベル[:n]


def 分析(G) -> dict:
    """コレスポンデンス分析。全部の軸の慣性と、曲・ジャンルの座標を返す。"""
    N = G.astype(float).tocsr()
    総 = N.sum()
    P = N / 総
    r = np.asarray(P.sum(axis=1)).ravel()
    c = np.asarray(P.sum(axis=0)).ravel()
    Dr = sparse.diags(1.0 / np.sqrt(np.maximum(r, 1e-300)))
    Dc = sparse.diags(1.0 / np.sqrt(np.maximum(c, 1e-300)))
    A = (Dr @ P @ Dc).tocsr()
    M = np.asarray((A.T @ A).todense()) - np.outer(np.sqrt(c), np.sqrt(c))
    M = (M + M.T) / 2
    値, V = np.linalg.eigh(M)
    順 = np.argsort(値)[::-1]
    値, V = np.clip(値[順], 0, None), V[:, 順]
    特異値 = np.sqrt(値)
    UΣ = A @ V - np.outer(np.sqrt(r), np.sqrt(c) @ V)   # = S V = U Σ
    曲 = np.asarray(Dr @ UΣ)                             # 曲の主座標
    ジャンル = np.asarray(Dc @ (V * 特異値))               # ジャンルの主座標
    return {"特異値": 特異値, "慣性": 値, "曲": 曲, "ジャンル": ジャンル, "r": r, "c": c}


def 慣性の表(慣性: np.ndarray, 落とす: int) -> pd.DataFrame:
    使う = 慣性[落とす:]
    割合 = 使う / 使う.sum()
    累積 = np.cumsum(割合)
    return pd.DataFrame({"軸": np.arange(1, len(使う) + 1), "慣性": 使う.round(6),
                         "割合(%)": (割合 * 100).round(3), "累積(%)": (累積 * 100).round(3)})


def 忠実さ(G, Y: np.ndarray, 行: list[int], 名: str) -> dict:
    B = np.asarray(G[行].todense(), dtype=bool)
    d元 = pdist(B, metric="jaccard")
    d図 = pdist(Y[行][:, :2], metric="euclidean")
    使う = ~np.isnan(d元)
    return {"材料": 名, "曲数": len(行), "曲の組": int(使う.sum()),
            "距離の相関（Pearson）": round(float(pearsonr(d元[使う], d図[使う])[0]), 4),
            "距離の相関（Spearman）": round(float(spearmanr(d元[使う], d図[使う])[0]), 4)}


def 狭まりと移動(D: k.記録, 番号, G, Y) -> tuple[pd.DataFrame, pd.DataFrame]:
    組 = D.組("最後の8曲")
    行 = []
    for r in 組.itertuples():
        i = [番号[s] for s in r.songs if s in 番号]
        if len(i) < 2:
            continue
        B = np.asarray(G[i].todense(), dtype=bool)
        行.append({"participant_id": r.participant_id, "task": r.task, "condition": r.condition,
                   "広がり_ジャッカード": k.広がり_ジャッカード(B),
                   "広がり_図の上": k.広がり_ユークリッド(Y[i][:, :2])})
    S = pd.DataFrame(行)
    手 = {(r.participant_id, r.task): [番号[s] for s in r.songs if s in 番号] for r in 組.itertuples()}
    動 = []
    for p in D.参加者.itertuples():
        a, b = 手.get((p.participant_id, "task1")), 手.get((p.participant_id, "task2"))
        if not a or not b:
            continue
        Ba = np.asarray(G[a].todense(), dtype=float).mean(axis=0)
        Bb = np.asarray(G[b].todense(), dtype=float).mean(axis=0)
        動.append({"participant_id": p.participant_id, "condition": p.condition,
                   "移動_ジャンルの空間": float(np.linalg.norm(Bb - Ba)),
                   "移動_図の上": k.移動(Y[a][:, :2], Y[b][:, :2])})
    return S, pd.DataFrame(動)


def main() -> None:
    ap = argparse.ArgumentParser()
    a = ap.parse_args()  # noqa: F841
    出し先.mkdir(parents=True, exist_ok=True)
    材料 = k.材料を作る()
    G, ids, 名 = 材料["G"], 材料["ids"], 材料["ジャンル名"]
    番号 = {s: i for i, s in enumerate(ids)}
    D = k.参加者の記録()
    見 = sorted({番号[s] for s in D.層["見せた曲"].song_id if s in 番号})

    数, ラベル = 塊を数える(G)
    大きさ = pd.Series(ラベル).value_counts()
    塊表 = pd.DataFrame({"塊の番号": 大きさ.index[:10], "曲数": 大きさ.to_numpy()[:10]})
    塊表.to_csv(出し先 / "塊.csv", index=False, encoding="utf-8-sig")
    print(f"表の塊：{数}個（いちばん大きい塊に {大きさ.iloc[0]:,}曲、残り {len(ids)-大きさ.iloc[0]}曲）")

    R = 分析(G)
    落とす = 数 - 1                       # つながっていない塊が作る自明な軸（特異値 1.0）
    print(f"特異値の上位10：{R['特異値'][:10].round(4)}")
    print(f"自明な軸（特異値が1.0に近いもの）：{int((R['特異値'] > 0.9999).sum())}本 → {落とす}本を落とす")
    表 = 慣性の表(R["慣性"], 落とす)
    表.to_csv(出し先 / "慣性.csv", index=False, encoding="utf-8-sig")
    Y = R["曲"][:, 落とす:]              # 自明な軸を落としたあとの座標
    JG = R["ジャンル"][:, 落とす:]

    節目 = {}
    for しきい in [50, 80]:
        要る = int(np.searchsorted(表["累積(%)"].to_numpy(), しきい) + 1)
        節目[しきい] = 要る
    print(f"全慣性 {R['慣性'][落とす:].sum():.2f}／2軸 {表['累積(%)'].iloc[1]:.2f}%／"
          f"5軸 {表['累積(%)'].iloc[4]:.2f}%／10軸 {表['累積(%)'].iloc[9]:.2f}%／"
          f"50%に {節目[50]}軸／80%に {節目[80]}軸")

    # いちばん大きい塊だけで計算し直す
    主塊 = 大きさ.index[0]
    行 = np.where(ラベル == 主塊)[0]
    G2 = G[行]
    列 = np.asarray(G2.sum(axis=0)).ravel() > 0
    R2 = 分析(G2[:, 列])
    数2, _ = 塊を数える(G2[:, 列])
    表2 = 慣性の表(R2["慣性"], 数2 - 1)
    表2.to_csv(出し先 / "慣性_いちばん大きい塊.csv", index=False, encoding="utf-8-sig")
    print(f"いちばん大きい塊だけ（{len(行):,}曲 × {int(列.sum())}ジャンル、塊 {数2}個）："
          f"2軸 {表2['累積(%)'].iloc[1]:.2f}%／10軸 {表2['累積(%)'].iloc[9]:.2f}%")

    数c = np.asarray(G.sum(axis=0)).ravel()
    質量 = R["c"]
    寄与 = pd.DataFrame({"ジャンル": 名, "曲数": 数c,
                        "第1軸": JG[:, 0].round(4), "第2軸": JG[:, 1].round(4),
                        "第1軸への寄与(%)": (質量 * JG[:, 0] ** 2 / R["慣性"][落とす] * 100).round(2),
                        "第2軸への寄与(%)": (質量 * JG[:, 1] ** 2 / R["慣性"][落とす + 1] * 100).round(2)})
    寄与.to_csv(出し先 / "ジャンルの座標.csv", index=False, encoding="utf-8-sig")
    for 軸 in ["第1軸", "第2軸"]:
        上 = 寄与.sort_values(f"{軸}への寄与(%)", ascending=False).head(5)
        print(f"{軸}を動かしているジャンル：",
              ", ".join(f"{r.ジャンル}（{r.曲数}曲・{getattr(r, f'_{寄与.columns.get_loc(軸+chr(12408)+chr(23492)+chr(19982)+chr(40)+chr(37)+chr(41))+1}')}%）"
                        if False else f"{r.ジャンル}（{r.曲数}曲）" for r in 上.itertuples()))
        上.to_csv(出し先 / f"{軸}を動かすジャンル.csv", index=False, encoding="utf-8-sig")

    rng = np.random.default_rng(k.種)
    標本 = sorted(rng.choice(len(ids), size=2000, replace=False).tolist())
    忠 = pd.DataFrame([忠実さ(G, Y, 見, f"AIが見せた{len(見):,}曲"),
                       忠実さ(G, Y, 標本, "全曲から無作為に2,000曲")])
    忠.to_csv(出し先 / "忠実さ.csv", index=False, encoding="utf-8-sig")
    print(忠.to_string(index=False))

    S, 動 = 狭まりと移動(D, 番号, G, Y)
    S.to_csv(出し先 / "狭まり_組ごと.csv", index=False, encoding="utf-8-sig")
    動.to_csv(出し先 / "移動_人ごと.csv", index=False, encoding="utf-8-sig")
    まとめ = pd.DataFrame([
        {"測るもの": "狭まり（最後の8曲）", "数": f"{len(S)}組",
         "相関": round(float(pearsonr(S.広がり_ジャッカード, S.広がり_図の上)[0]), 4)},
        {"測るもの": "移動（課題1→課題2）", "数": f"{len(動)}人",
         "相関": round(float(pearsonr(動.移動_ジャンルの空間, 動.移動_図の上)[0]), 4)}])
    まとめ.to_csv(出し先 / "狭まりと移動.csv", index=False, encoding="utf-8-sig")
    print(まとめ.to_string(index=False))

    # ───── 図 ─────
    割1, 割2 = 表["割合(%)"].iloc[0], 表["割合(%)"].iloc[1]
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.hexbin(Y[:, 0], Y[:, 1], gridsize=90, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    ax.scatter(Y[見, 0], Y[見, 1], s=5, c="#c0392b", alpha=0.55, linewidths=0,
               label=f"AIが見せた曲（{len(見):,}曲）")
    ax.set_xlabel(f"第1軸（{割1:.2f}%）")
    ax.set_ylabel(f"第2軸（{割2:.2f}%）")
    ax.set_title(f"図1　曲の地図（2軸あわせて {割1+割2:.2f}%）")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(出し先 / "図1_曲の地図.png", dpi=150)
    plt.close(fig)

    # 図1b：真ん中の99.8%だけを拡大（めったに出ないジャンルが外へ飛ぶので、そのままでは読めない）
    枠 = [np.percentile(Y[:, i], [0.1, 99.9]) for i in range(2)]
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.hexbin(Y[:, 0], Y[:, 1], gridsize=90, bins="log", cmap="Greys", mincnt=1, linewidths=0,
              extent=(枠[0][0], 枠[0][1], 枠[1][0], 枠[1][1]))
    ax.scatter(Y[見, 0], Y[見, 1], s=5, c="#c0392b", alpha=0.55, linewidths=0,
               label=f"AIが見せた曲（{len(見):,}曲）")
    ax.set_xlim(*枠[0])
    ax.set_ylim(*枠[1])
    ax.set_xlabel(f"第1軸（{割1:.2f}%）")
    ax.set_ylabel(f"第2軸（{割2:.2f}%）")
    ax.set_title("図1b　曲の地図（真ん中の99.8%だけを拡大）")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(出し先 / "図1b_曲の地図_拡大.png", dpi=150)
    plt.close(fig)

    fig, axes2 = plt.subplots(1, 2, figsize=(15.5, 7.0))
    大 = np.argsort(数c)[::-1][:25]
    for axx, 拡大 in zip(axes2, [False, True]):
        axx.scatter(JG[:, 0], JG[:, 1], s=np.sqrt(数c) * 1.2, c="#4a6fa5", alpha=0.45, linewidths=0)
        if 拡大:
            枠2 = [np.percentile(JG[:, i], [2, 98]) for i in range(2)]
            axx.set_xlim(*枠2[0])
            axx.set_ylim(*枠2[1])
            for i in 大:
                if 枠2[0][0] <= JG[i, 0] <= 枠2[0][1] and 枠2[1][0] <= JG[i, 1] <= 枠2[1][1]:
                    axx.annotate(名[i], (JG[i, 0], JG[i, 1]), fontsize=8, alpha=0.9)
            axx.set_title("真ん中の96%だけを拡大（曲数の多い25個に名前）", fontsize=11)
        else:
            遠 = np.argsort(JG[:, 0] ** 2 + JG[:, 1] ** 2)[::-1][:6]
            for i in 遠:
                axx.annotate(f"{名[i]}（{数c[i]}曲）", (JG[i, 0], JG[i, 1]), fontsize=8, color="#c0392b")
            axx.set_title("そのまま描いた図（外に飛んだ6個に名前）", fontsize=11)
        axx.set_xlabel(f"第1軸（{割1:.2f}%）")
        axx.set_ylabel(f"第2軸（{割2:.2f}%）")
    fig.suptitle("図2　853ジャンルの地図（丸の大きさ＝そのジャンルの曲数）", fontsize=13)
    fig.tight_layout()
    fig.savefig(出し先 / "図2_ジャンルの地図.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.4), sharex=True, sharey=True)
    for j, 層 in enumerate(層の順):
        組 = D.組(層)
        for i, 条件 in enumerate(["none", "other"]):
            axx = axes[i, j]
            axx.hexbin(Y[:, 0], Y[:, 1], gridsize=80, bins="log", cmap="Greys", mincnt=1,
                       linewidths=0, alpha=0.35)
            idx = [番号[s] for r in 組[組.condition == 条件].itertuples() for s in r.songs if s in 番号]
            axx.scatter(Y[idx, 0], Y[idx, 1], s=7, c=k.条件の色[条件], alpha=0.5, linewidths=0)
            axx.set_title(f"{層}／{k.条件の名[条件]}（延べ {len(idx):,}曲）", fontsize=10)
    fig.suptitle(f"図3　4つの層 × 2つの条件（コレスポンデンス分析の2軸。あわせて {割1+割2:.2f}%）", fontsize=13)
    fig.tight_layout()
    fig.savefig(出し先 / "図3_層ごと.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for axx, df, x, y, 題, n in [
        (axes[0], S, "広がり_ジャッカード", "広がり_図の上", "狭まり（最後の8曲）", f"{len(S)}組"),
        (axes[1], 動, "移動_ジャンルの空間", "移動_図の上", "移動（課題1→課題2）", f"{len(動)}人"),
    ]:
        for 条件 in ["none", "other"]:
            d = df[df.condition == 条件]
            axx.scatter(d[x], d[y], s=26, c=k.条件の色[条件], alpha=0.75, linewidths=0, label=k.条件の名[条件])
        axx.set_xlabel("853ジャンルの空間で測った値")
        axx.set_ylabel("2軸の図の上で測った値")
        axx.set_title(f"{題}　r = {pearsonr(df[x], df[y])[0]:.3f}（{n}）")
        axx.legend(fontsize=9)
    fig.suptitle("図4　コレスポンデンス分析の図から狭まりと移動が読めるか", fontsize=13)
    fig.tight_layout()
    fig.savefig(出し先 / "図4_図から距離が読めるか.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(表["軸"][:120], 表["累積(%)"][:120], "-o", ms=3, c="#4a6fa5", label="全109,269曲")
    ax.plot(表2["軸"][:120], 表2["累積(%)"][:120], "-s", ms=3, c="#d9762b", label="いちばん大きい塊だけ")
    ax.axhline(50, ls="--", c="#999", lw=0.8)
    ax.axhline(80, ls="--", c="#999", lw=0.8)
    ax.set_xlabel("軸の本数")
    ax.set_ylabel("慣性の累積（%）")
    ax.set_title("図5　何本の軸を使えば、どれだけの情報が残るか")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(出し先 / "図5_慣性の落ち方.png", dpi=150)
    plt.close(fig)
    print(f"→ {出し先}")


if __name__ == "__main__":
    main()
