"""手法2：853ジャンルの UMAP。

決定。
  材料  **全109,269曲 × 853ジャンルの0/1だけ**（1,433曲に絞らない）
  距離  **ジャッカード**
  近傍  **15・50・200 の3つを並べる**（1つだけ出すと「選んだ」ことになる）
  種    42（UMAPは種で図が変わる）
  条件  最初から色分け／層 4層すべて／練習は外す

**この手法の図から、狭まりと移動を読んではいけない**。
それを示すために、このプログラムは「読めなさ」そのものも測って出す。

出すもの（結果/手法_UMAP/ の下）:
  配置_近傍<N>.npy        2次元の座標（109269×2）
  図1_近傍の比べ.png       3つの近傍での地図
  図2_層ごと.png / 図3_ターンの道すじ.png
  図4_図から距離が読めるか.png   ← 読めないことの証拠
  忠実さ.csv / 狭まりと移動.csv / ジャンルの重なり.csv

使い方:
    uv run python 手法_UMAP.py                # 3つの近傍すべて
    uv run python 手法_UMAP.py --近傍 15      # 1つだけ
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

import 手法_共通 as k  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "AppleGothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
出し先 = k.HERE / "結果/手法_UMAP"
層の順 = ["見せた曲", "試聴", "選ぶ操作", "最後の8曲"]
近傍の既定 = [15, 50, 200]


def 配置(G, 近傍: int, 作り直す: bool = False) -> np.ndarray:
    """UMAP で2次元に落とす。計算した結果は保存して使い回す。"""
    箱 = 出し先 / f"配置_近傍{近傍}.npy"
    if 箱.exists() and not 作り直す:
        return np.load(箱)
    import umap

    t0 = time.time()
    # compatibility_layout=True：umap-learn 0.6 の既定（0.5.x と同じ並べ方）を明示して固定する。
    # 既定のままにすると将来の版で図が変わるため、再現のために書いておく。
    u = umap.UMAP(n_components=2, n_neighbors=近傍, min_dist=0.1, metric="jaccard",
                  random_state=k.種, compatibility_layout=True, verbose=False)
    Y = u.fit_transform(G).astype(np.float32)
    出し先.mkdir(parents=True, exist_ok=True)
    np.save(箱, Y)
    print(f"  近傍 {近傍}：{time.time()-t0:.1f}秒")
    return Y


def 座標あり(Y: np.ndarray, 行) -> list[int]:
    """UMAPが座標を付けられた曲だけを残す。

    ジャンルが誰とも重ならない曲（ジャッカード距離がどの近傍とも1）は、UMAPが
    「つながっていない点」として切り捨て、座標が nan になる。
    """
    return [i for i in 行 if np.isfinite(Y[i]).all()]


def 忠実さ(G, Y: np.ndarray, 行: list[int], 名: str) -> dict:
    """もとのジャッカード距離と、図の上のユークリッド距離がどれだけ一致するか。"""
    元の数 = len(行)
    行 = 座標あり(Y, 行)
    B = np.asarray(G[行].todense(), dtype=bool)
    d元 = pdist(B, metric="jaccard")
    d図 = pdist(Y[行], metric="euclidean")
    使う = ~np.isnan(d元)
    同じ = float((d元[使う] == 0).mean())
    return {"材料": 名, "曲数": len(行), "座標が付かず外した曲": 元の数 - len(行), "曲の組": int(使う.sum()),
            "距離の相関（Pearson）": round(float(pearsonr(d元[使う], d図[使う])[0]), 4),
            "距離の相関（Spearman）": round(float(spearmanr(d元[使う], d図[使う])[0]), 4),
            "ジャッカード距離が0の組の割合": round(同じ, 4)}


def 狭まりと移動(D: k.記録, 番号, G, Y) -> tuple[pd.DataFrame, pd.DataFrame]:
    組 = D.組("最後の8曲")
    行 = []
    for r in 組.itertuples():
        i = 座標あり(Y, [番号[s] for s in r.songs if s in 番号])
        if len(i) < 2:
            continue
        B = np.asarray(G[i].todense(), dtype=bool)
        行.append({"participant_id": r.participant_id, "task": r.task, "condition": r.condition,
                   "広がり_ジャッカード": k.広がり_ジャッカード(B),
                   "広がり_図の上": k.広がり_ユークリッド(Y[i])})
    S = pd.DataFrame(行)
    手 = {(r.participant_id, r.task): 座標あり(Y, [番号[s] for s in r.songs if s in 番号])
         for r in 組.itertuples()}
    動 = []
    for p in D.参加者.itertuples():
        a, b = 手.get((p.participant_id, "task1")), 手.get((p.participant_id, "task2"))
        if not a or not b:
            continue
        Ba = np.asarray(G[a].todense(), dtype=float).mean(axis=0)
        Bb = np.asarray(G[b].todense(), dtype=float).mean(axis=0)
        動.append({"participant_id": p.participant_id, "condition": p.condition,
                   "移動_ジャンルの空間": float(np.linalg.norm(Bb - Ba)),
                   "移動_図の上": k.移動(Y[a], Y[b])})
    return S, pd.DataFrame(動)


def 図1(Y群: dict[int, np.ndarray], 見: list[int], path: Path) -> None:
    fig, axes = plt.subplots(1, len(Y群), figsize=(6.4 * len(Y群), 6.2))
    axes = np.atleast_1d(axes)
    for ax, (近傍, Y) in zip(axes, sorted(Y群.items())):
        良 = np.isfinite(Y).all(1)
        見2 = 座標あり(Y, 見)
        ax.hexbin(Y[良, 0], Y[良, 1], gridsize=110, bins="log", cmap="Greys", mincnt=1, linewidths=0)
        ax.scatter(Y[見2, 0], Y[見2, 1], s=4, c="#c0392b", alpha=0.5, linewidths=0,
                   label=f"AIが見せた曲（{len(見2):,}曲）")
        ax.set_title(f"近傍 {近傍}（種 42。座標の付かない曲 {int((~良).sum()):,}曲は描けない）", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=9)
    fig.suptitle("図1　853ジャンルの UMAP：近傍の数で地図がどう変わるか（軸に意味はない）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def 図2(D: k.記録, 番号, Y, path: Path, 近傍: int) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.4), sharex=True, sharey=True)
    for j, 層 in enumerate(層の順):
        組 = D.組(層)
        for i, 条件 in enumerate(["none", "other"]):
            ax = axes[i, j]
            良 = np.isfinite(Y).all(1)
            ax.hexbin(Y[良, 0], Y[良, 1], gridsize=80, bins="log", cmap="Greys", mincnt=1,
                      linewidths=0, alpha=0.35)
            ids = [s for r in 組[組.condition == 条件].itertuples() for s in r.songs]
            idx = 座標あり(Y, [番号[s] for s in ids if s in 番号])
            ax.scatter(Y[idx, 0], Y[idx, 1], s=7, c=k.条件の色[条件], alpha=0.5, linewidths=0)
            ax.set_title(f"{層}／{k.条件の名[条件]}（延べ {len(idx):,}曲・ちがう曲 {len(set(idx)):,}）", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"図2　4つの層 × 2つの条件（UMAP 近傍 {近傍}。軸に意味はない）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def 図3(D: k.記録, 番号, Y, path: Path, 近傍: int) -> None:
    ターン = D.ターン()
    fig, axes = plt.subplots(2, 2, figsize=(13, 12.4), sharex=True, sharey=True)
    for i, 条件 in enumerate(["none", "other"]):
        for j, 課題 in enumerate(["task1", "task2"]):
            ax = axes[i, j]
            良 = np.isfinite(Y).all(1)
            ax.hexbin(Y[良, 0], Y[良, 1], gridsize=80, bins="log", cmap="Greys", mincnt=1,
                      linewidths=0, alpha=0.30)
            t = ターン[(ターン.condition == 条件) & (ターン.task == 課題)]
            n = 0
            for _, g in t.groupby("participant_id"):
                g = g.sort_values("turn")
                中 = [Y[座標あり(Y, [番号[s] for s in r.songs if s in 番号])].mean(axis=0)
                     for r in g.itertuples()
                     if 座標あり(Y, [番号[s] for s in r.songs if s in 番号])]
                if len(中) < 2:
                    continue
                中 = np.asarray(中)
                ax.plot(中[:, 0], 中[:, 1], "-", c=k.条件の色[条件], lw=0.9, alpha=0.5)
                ax.scatter(中[0, 0], 中[0, 1], s=22, facecolors="none", edgecolors=k.条件の色[条件], lw=1.0)
                n += 1
            ax.set_title(f"{k.条件の名[条件]}／{'課題1' if 課題=='task1' else '課題2'}（{n}人）", fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"図3　回ごとの5曲の重心の道すじ（UMAP 近傍 {近傍}）\n"
                 "⚠ この図の線の長さと向きに意味はない。UMAPは距離を保たない", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def 図4(S: pd.DataFrame, 動: pd.DataFrame, path: Path, 近傍: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, df, x, y, 題, n in [
        (axes[0], S, "広がり_ジャッカード", "広がり_図の上", "狭まり（最後の8曲の広がり）", f"{len(S)}組"),
        (axes[1], 動, "移動_ジャンルの空間", "移動_図の上", "移動（課題1→課題2）", f"{len(動)}人"),
    ]:
        for 条件 in ["none", "other"]:
            d = df[df.condition == 条件]
            ax.scatter(d[x], d[y], s=26, c=k.条件の色[条件], alpha=0.75, linewidths=0, label=k.条件の名[条件])
        r = pearsonr(df[x], df[y])[0]
        ax.set_xlabel("853ジャンルの空間で測った値")
        ax.set_ylabel("UMAPの図の上で測った値")
        ax.set_title(f"{題}　r = {r:.3f}（{n}）")
        ax.legend(fontsize=9)
    fig.suptitle(f"図4　UMAPの図から狭まりと移動が読めるか（近傍 {近傍}）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--近傍", type=int, nargs="*", default=近傍の既定)
    ap.add_argument("--作り直す", action="store_true")
    a = ap.parse_args()
    出し先.mkdir(parents=True, exist_ok=True)
    材料 = k.材料を作る()
    G, ids = 材料["G"], 材料["ids"]
    番号 = {s: i for i, s in enumerate(ids)}
    D = k.参加者の記録()
    見 = sorted({番号[s] for s in D.層["見せた曲"].song_id if s in 番号})

    # ジャンルの重なり（UMAPの前に必ず見ておく数）
    行数 = [tuple(G.indices[G.indptr[i]:G.indptr[i + 1]]) for i in range(G.shape[0])]
    ちがう組 = len(set(行数))
    n = np.asarray(G.sum(axis=1)).ravel()
    重 = pd.DataFrame([{"曲数": G.shape[0], "ジャンル数": G.shape[1],
                        "1曲のジャンル数（平均）": round(float(n.mean()), 2),
                        "1曲のジャンル数（中央）": float(np.median(n)),
                        "ちがうジャンルの組み合わせ": ちがう組,
                        "ほかの曲と同じ組み合わせの曲": G.shape[0] - ちがう組,
                        "その割合": round((G.shape[0] - ちがう組) / G.shape[0], 4)}])
    重.to_csv(出し先 / "ジャンルの重なり.csv", index=False, encoding="utf-8-sig")
    print(重.to_string(index=False))

    Y群 = {nn: 配置(G, nn, a.作り直す) for nn in a.近傍}

    rng = np.random.default_rng(k.種)
    標本 = sorted(rng.choice(len(ids), size=2000, replace=False).tolist())
    忠, 狭 = [], []
    for nn, Y in sorted(Y群.items()):
        忠.append({"近傍": nn, **忠実さ(G, Y, 見, f"AIが見せた{len(見):,}曲")})
        忠.append({"近傍": nn, **忠実さ(G, Y, 標本, "全曲から無作為に2,000曲")})
        S, 動 = 狭まりと移動(D, 番号, G, Y)
        狭.append({"近傍": nn,
                   "狭まりの相関": round(float(pearsonr(S.広がり_ジャッカード, S.広がり_図の上)[0]), 4),
                   "組": len(S),
                   "移動の相関": round(float(pearsonr(動.移動_ジャンルの空間, 動.移動_図の上)[0]), 4),
                   "人": len(動)})
        if nn == sorted(Y群)[0]:
            S.to_csv(出し先 / "狭まり_組ごと.csv", index=False, encoding="utf-8-sig")
            動.to_csv(出し先 / "移動_人ごと.csv", index=False, encoding="utf-8-sig")
            図4(S, 動, 出し先 / "図4_図から距離が読めるか.png", nn)
    孤立 = pd.DataFrame([{"近傍": nn, "座標の付かない曲": int((~np.isfinite(Y).all(1)).sum()),
                          "その割合": round(float((~np.isfinite(Y).all(1)).mean()), 5),
                          "見せた1,433曲のうち": int(sum(1 for i in 見 if not np.isfinite(Y[i]).all()))}
                         for nn, Y in sorted(Y群.items())])
    孤立.to_csv(出し先 / "座標の付かない曲.csv", index=False, encoding="utf-8-sig")
    print(孤立.to_string(index=False))
    pd.DataFrame(忠).to_csv(出し先 / "忠実さ.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(狭).to_csv(出し先 / "狭まりと移動.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(忠).to_string(index=False))
    print(pd.DataFrame(狭).to_string(index=False))

    図1(Y群, 見, 出し先 / "図1_近傍の比べ.png")
    主 = sorted(Y群)[0]
    図2(D, 番号, Y群[主], 出し先 / "図2_層ごと.png", 主)
    図3(D, 番号, Y群[主], 出し先 / "図3_ターンの道すじ.png", 主)
    print(f"→ {出し先}")


if __name__ == "__main__":
    main()
