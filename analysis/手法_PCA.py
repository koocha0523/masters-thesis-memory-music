"""手法1：4つの数値（tempo・valence・energy・danceability）の主成分分析（PCA）。

決定。
  軸を決める材料  全109,269曲 × 4つの数値（標準化）
  距離            ユークリッド
  条件            最初から色分け
  層              4層すべて
  練習            外す
  種              42

出すもの（結果/手法_PCA/ の下）:
  図1_全曲の地図と見せた曲.png        hexbin の背景＋見せた1,433曲
  図2_層ごと.png                      4層 × 条件
  図3_ターンの道すじ.png              回ごとの5曲の重心を矢印でつないだ図
  図4_図から距離が読めるか.png        4次元で測った値 vs 2次元で測った値
  軸の重み.csv / 寄与率.csv / 忠実さ.csv / 狭まりと移動.csv
  地図_4数値PCA.npz                   対話を見る道具に差し込む地図（ids・Z・平均・標準偏差・軸）

使い方:
    uv run python 手法_PCA.py
"""

from __future__ import annotations

import argparse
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
出し先 = k.HERE / "結果/手法_PCA"
層の順 = ["見せた曲", "試聴", "選ぶ操作", "最後の8曲"]


def 軸を決める(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """共分散行列の固有値分解で2軸を決める。返り値は (軸 4×2, 固有値の並び, 寄与率)。

    向きは「第1軸のプラスが valence のプラス、第2軸のプラスが tempo のプラス」にそろえる
    （符号は数学的には任意なので、読みやすい向きに固定する）。
    """
    C = np.cov(Z, rowvar=False)
    値, ベクトル = np.linalg.eigh(C)
    順 = np.argsort(値)[::-1]
    値, ベクトル = 値[順], ベクトル[:, 順]
    寄与率 = 値 / 値.sum()
    軸 = ベクトル[:, :2].copy()
    if 軸[k.数値の列.index("valence"), 0] < 0:
        軸[:, 0] *= -1
    if 軸[k.数値の列.index("tempo"), 1] < 0:
        軸[:, 1] *= -1
    return 軸, 値, 寄与率


def 忠実さ(Z4: np.ndarray, Y2: np.ndarray, 名: str) -> dict:
    """4次元での曲どうしの距離と、2次元での距離がどれだけ一致するか。"""
    d4 = pdist(Z4, metric="euclidean")
    d2 = pdist(Y2, metric="euclidean")
    stress = float(np.sqrt(((d4 - d2) ** 2).sum() / (d4**2).sum()))
    return {"材料": 名, "曲数": len(Z4), "曲の組": len(d4),
            "距離の相関（Pearson）": round(float(pearsonr(d4, d2)[0]), 4),
            "距離の相関（Spearman）": round(float(spearmanr(d4, d2)[0]), 4),
            "Stress-1": round(stress, 4)}


def 狭まりと移動(D: k.記録, 番号: dict[str, int], Z: np.ndarray, Y: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """最後の8曲の広がり（狭まり）と、課題1→課題2の重心の移動を、4次元と2次元で測る。"""
    組 = D.組("最後の8曲")
    行 = []
    for r in 組.itertuples():
        i = [番号[s] for s in r.songs if s in 番号]
        if len(i) < 2:
            continue
        行.append({"participant_id": r.participant_id, "task": r.task, "condition": r.condition,
                   "memory_id": r.memory_id, "曲数": len(i),
                   "広がり_4次元": k.広がり_ユークリッド(Z[i]), "広がり_2次元": k.広がり_ユークリッド(Y[i])})
    S = pd.DataFrame(行)
    手 = {(r.participant_id, r.task): [番号[s] for s in r.songs if s in 番号] for r in 組.itertuples()}
    動 = []
    for p in D.参加者.itertuples():
        a, b = 手.get((p.participant_id, "task1")), 手.get((p.participant_id, "task2"))
        if not a or not b:
            continue
        動.append({"participant_id": p.participant_id, "condition": p.condition, "memory_id": p.memory_id,
                   "移動_4次元": k.移動(Z[a], Z[b]), "移動_2次元": k.移動(Y[a], Y[b])})
    return S, pd.DataFrame(動)


def 図1(Y全: np.ndarray, Y見: np.ndarray, 寄与率, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    hb = ax.hexbin(Y全[:, 0], Y全[:, 1], gridsize=90, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    fig.colorbar(hb, ax=ax, label="その六角形に入る曲数（対数）")
    ax.scatter(Y見[:, 0], Y見[:, 1], s=5, c="#c0392b", alpha=0.55, linewidths=0, label=f"AIが見せた曲（{len(Y見):,}曲）")
    ax.set_xlabel(f"第1軸：暗い・落ち着く ← → 明るい・踊れる（{寄与率[0]*100:.1f}%）")
    ax.set_ylabel(f"第2軸：遅い・穏やか ← → 速い・勢いがある（{寄与率[1]*100:.1f}%）")
    ax.set_title(f"図1　全109,269曲の地図と、AIが見せた曲（2軸あわせて {寄与率[:2].sum()*100:.1f}%）")
    ax.legend(loc="upper left", fontsize=9)
    ax.axhline(0, c="#999", lw=0.5)
    ax.axvline(0, c="#999", lw=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def 図2(D: k.記録, 番号, Y, Y全, 寄与率, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.6), sharex=True, sharey=True)
    for j, 層 in enumerate(層の順):
        組 = D.組(層)
        for i, 条件 in enumerate(["none", "other"]):
            ax = axes[i, j]
            ax.hexbin(Y全[:, 0], Y全[:, 1], gridsize=70, bins="log", cmap="Greys", mincnt=1,
                      linewidths=0, alpha=0.35)
            ids = [s for r in 組[組.condition == 条件].itertuples() for s in r.songs]
            idx = [番号[s] for s in ids if s in 番号]
            ax.scatter(Y[idx, 0], Y[idx, 1], s=7, c=k.条件の色[条件], alpha=0.5, linewidths=0)
            n人 = (D.参加者.condition == 条件).sum()
            ax.set_title(f"{層}／{k.条件の名[条件]}（{n人}人・延べ {len(idx):,}曲・ちがう曲 {len(set(idx)):,}）", fontsize=10)
            if i == 1:
                ax.set_xlabel(f"第1軸 明るい・踊れる →（{寄与率[0]*100:.1f}%）", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"第2軸 速い・勢い →（{寄与率[1]*100:.1f}%）", fontsize=9)
    fig.suptitle("図2　4つの層 × 2つの条件（背景は全109,269曲）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def 図3(D: k.記録, 番号, Y, Y全, 寄与率, path: Path) -> None:
    """回ごとの5曲の重心を矢印でつなぐ（ の「ターンごとの変化を追う」）。"""
    ターン = D.ターン()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 12.4), sharex=True, sharey=True)
    for i, 条件 in enumerate(["none", "other"]):
        for j, 課題 in enumerate(["task1", "task2"]):
            ax = axes[i, j]
            ax.hexbin(Y全[:, 0], Y全[:, 1], gridsize=70, bins="log", cmap="Greys", mincnt=1,
                      linewidths=0, alpha=0.30)
            t = ターン[(ターン.condition == 条件) & (ターン.task == 課題)]
            n = 0
            for pid, g in t.groupby("participant_id"):
                g = g.sort_values("turn")
                中 = []
                for r in g.itertuples():
                    idx = [番号[s] for s in r.songs if s in 番号]
                    if idx:
                        中.append(Y[idx].mean(axis=0))
                if len(中) < 2:
                    continue
                中 = np.asarray(中)
                ax.plot(中[:, 0], 中[:, 1], "-", c=k.条件の色[条件], lw=0.9, alpha=0.5)
                ax.scatter(中[0, 0], 中[0, 1], s=22, facecolors="none", edgecolors=k.条件の色[条件], lw=1.0)
                ax.annotate("", xy=中[-1], xytext=中[-2],
                            arrowprops=dict(arrowstyle="-|>", color=k.条件の色[条件], lw=1.0, alpha=0.8))
                n += 1
            ax.set_title(f"{k.条件の名[条件]}／{'課題1' if 課題=='task1' else '課題2'}"
                         f"（{n}人の道すじ。○＝1回目、矢印＝最後の回）", fontsize=11)
            if i == 1:
                ax.set_xlabel(f"第1軸 明るい・踊れる →（{寄与率[0]*100:.1f}%）", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"第2軸 速い・勢い →（{寄与率[1]*100:.1f}%）", fontsize=9)
    fig.suptitle("図3　回ごとの5曲の重心の道すじ（1本＝1人1課題）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def 図4(S: pd.DataFrame, 動: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, df, x, y, 題, n in [
        (axes[0], S, "広がり_4次元", "広がり_2次元", "狭まり（最後の8曲の広がり）", f"{len(S)}組"),
        (axes[1], 動, "移動_4次元", "移動_2次元", "移動（課題1→課題2の重心）", f"{len(動)}人"),
    ]:
        for 条件 in ["none", "other"]:
            d = df[df.condition == 条件]
            ax.scatter(d[x], d[y], s=26, c=k.条件の色[条件], alpha=0.75, linewidths=0,
                       label=k.条件の名[条件])
        r = pearsonr(df[x], df[y])[0]
        lo = min(df[x].min(), df[y].min())
        hi = max(df[x].max(), df[y].max())
        ax.plot([lo, hi], [lo, hi], "--", c="#888", lw=0.8)
        ax.set_xlabel("4つの数値（4次元）で測った値")
        ax.set_ylabel("2軸の図（2次元）で測った値")
        ax.set_title(f"{題}　r = {r:.3f}（{n}）")
        ax.legend(fontsize=9)
    fig.suptitle("図4　2軸の図から狭まりと移動が読めるか", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def ターンごとの数(D: k.記録, 番号, Z: np.ndarray, Y: np.ndarray) -> pd.DataFrame:
    """回ごとに、5曲の広がり（狭まり）・前の回からの動き・それまでに見た範囲を、4次元と2次元で測る。"""
    行 = []
    for (pid, 課題), g in D.ターン().groupby(["participant_id", "task"], sort=False):
        g = g.sort_values("turn")
        条件 = g.condition.iloc[0]
        メモリ = g.memory_id.iloc[0]
        前 = None
        これまで: list[int] = []
        for r in g.itertuples():
            idx = [番号[s] for s in r.songs if s in 番号]
            if not idx:
                continue
            これまで = list(dict.fromkeys(これまで + idx))
            行.append({"participant_id": pid, "task": 課題, "turn": int(r.turn),
                       "condition": 条件, "memory_id": メモリ, "曲数": len(idx),
                       "5曲の広がり_4次元": k.広がり_ユークリッド(Z[idx]),
                       "5曲の広がり_2次元": k.広がり_ユークリッド(Y[idx]),
                       "前の回からの動き_4次元": k.移動(Z[前], Z[idx]) if 前 else np.nan,
                       "前の回からの動き_2次元": k.移動(Y[前], Y[idx]) if 前 else np.nan,
                       "それまでに見た範囲_4次元": k.広がり_ユークリッド(Z[これまで]),
                       "それまでに見た範囲_2次元": k.広がり_ユークリッド(Y[これまで])})
            前 = idx
    return pd.DataFrame(行)


def 図5(ターン表: pd.DataFrame, D: k.記録, 番号, Y, Y全, 寄与率, path: Path) -> None:
    """ターンごとの平均（道すじが重なって読めないので、条件ごとに1本にまとめた図）。"""
    平均の道 = {}
    for (条件, 課題), g in D.ターン().groupby(["condition", "task"], sort=False):
        d = {}
        for r in g.itertuples():
            idx = [番号[s] for s in r.songs if s in 番号]
            if idx:
                d.setdefault(int(r.turn), []).append(Y[idx].mean(axis=0))
        平均の道[(条件, 課題)] = {t: (np.mean(v, axis=0), len(v)) for t, v in sorted(d.items())}

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    ax = axes[0]
    ax.hexbin(Y全[:, 0], Y全[:, 1], gridsize=70, bins="log", cmap="Greys", mincnt=1, linewidths=0, alpha=0.3)
    for (条件, 課題), d in 平均の道.items():
        使う = [(t, v) for t, (v, n) in d.items() if n >= 5]
        if len(使う) < 2:
            continue
        P = np.asarray([v for _, v in 使う])
        線 = "-" if 課題 == "task1" else "--"
        ax.plot(P[:, 0], P[:, 1], 線, c=k.条件の色[条件], lw=2.0,
                label=f"{k.条件の名[条件]}／{'課題1' if 課題=='task1' else '課題2'}")
        ax.scatter(P[0, 0], P[0, 1], s=70, facecolors="white", edgecolors=k.条件の色[条件], lw=2, zorder=5)
        for i, (t, _) in enumerate(使う):
            ax.annotate(str(t), P[i], fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel(f"第1軸 明るい・踊れる →（{寄与率[0]*100:.1f}%）")
    ax.set_ylabel(f"第2軸 速い・勢い →（{寄与率[1]*100:.1f}%）")
    ax.set_title("回ごとの5曲の重心の平均（数字＝何回目。5人以上いる回まで）", fontsize=11)
    ax.legend(fontsize=8)
    すべて = np.concatenate([np.asarray([v for _, (v, n) in sorted(d.items()) if n >= 5])
                          for d in 平均の道.values() if any(n >= 5 for _, n in d.values())])
    余白 = max(float(np.ptp(すべて, axis=0).max()) * 0.35, 0.12)
    ax.set_xlim(すべて[:, 0].min() - 余白, すべて[:, 0].max() + 余白)
    ax.set_ylim(すべて[:, 1].min() - 余白, すべて[:, 1].max() + 余白)

    for ax, 列, 題 in [(axes[1], "5曲の広がり_4次元", "その回の5曲の広がり（狭まり）"),
                      (axes[2], "それまでに見た範囲_4次元", "それまでに見た曲ぜんぶの広がり")]:
        for 条件 in ["none", "other"]:
            t = ターン表[ターン表.condition == 条件]
            g = t.groupby("turn")[列].agg(["mean", "sem", "count"])
            g = g[g["count"] >= 5]
            ax.errorbar(g.index, g["mean"], yerr=g["sem"], marker="o", ms=4, capsize=3,
                        c=k.条件の色[条件], label=f"{k.条件の名[条件]}")
        ax.set_xlabel("何回目のやりとりか")
        ax.set_ylabel("4つの数値の空間で測った広がり")
        ax.set_title(f"{題}（5人以上いる回まで。ひげは標準誤差）", fontsize=11)
        ax.legend(fontsize=9)
    fig.suptitle("図5　ターンを追った変化（課題1と課題2をまとめた回ごとの平均）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--表", type=Path, default=k.表の場所)
    a = ap.parse_args()
    出し先.mkdir(parents=True, exist_ok=True)
    材料 = k.材料を作る()
    Z, ids = 材料["Z"], 材料["ids"]
    番号 = {s: i for i, s in enumerate(ids)}
    D = k.参加者の記録(a.表)

    軸, 固有値, 寄与率 = 軸を決める(Z)
    Y = Z @ 軸
    print(f"曲 {len(ids):,}／2軸あわせて {寄与率[:2].sum()*100:.1f}%"
          f"（第1軸 {寄与率[0]*100:.1f}%・第2軸 {寄与率[1]*100:.1f}%）")

    重み = pd.DataFrame({"数値": k.数値の列, "第1軸": 軸[:, 0].round(4), "第2軸": 軸[:, 1].round(4)})
    重み.to_csv(出し先 / "軸の重み.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"軸": [f"第{i+1}軸" for i in range(4)], "固有値": 固有値.round(4),
                  "寄与率": (寄与率 * 100).round(2),
                  "累積寄与率": (np.cumsum(寄与率) * 100).round(2)}).to_csv(
        出し先 / "寄与率.csv", index=False, encoding="utf-8-sig")
    print(重み.to_string(index=False))

    見せた = sorted({s for s in D.層["見せた曲"].song_id if s in 番号})
    見 = [番号[s] for s in 見せた]
    rng = np.random.default_rng(k.種)
    標本 = rng.choice(len(ids), size=3000, replace=False)
    忠 = pd.DataFrame([忠実さ(Z[見], Y[見], f"AIが見せた{len(見):,}曲（全部の組）"),
                       忠実さ(Z[標本], Y[標本], "全曲から無作為に3,000曲")])
    忠.to_csv(出し先 / "忠実さ.csv", index=False, encoding="utf-8-sig")
    print(忠.to_string(index=False))

    S, 動 = 狭まりと移動(D, 番号, Z, Y)
    S.to_csv(出し先 / "狭まり_組ごと.csv", index=False, encoding="utf-8-sig")
    動.to_csv(出し先 / "移動_人ごと.csv", index=False, encoding="utf-8-sig")
    r狭 = pearsonr(S.広がり_4次元, S.広がり_2次元)
    r動 = pearsonr(動.移動_4次元, 動.移動_2次元)
    まとめ = pd.DataFrame([
        {"測るもの": "狭まり（最後の8曲の広がり）", "数": f"{len(S)}組",
         "相関（Pearson）": round(float(r狭[0]), 4), "p": f"{r狭[1]:.2e}",
         "順位相関": round(float(spearmanr(S.広がり_4次元, S.広がり_2次元)[0]), 4)},
        {"測るもの": "移動（課題1→課題2の重心）", "数": f"{len(動)}人",
         "相関（Pearson）": round(float(r動[0]), 4), "p": f"{r動[1]:.2e}",
         "順位相関": round(float(spearmanr(動.移動_4次元, 動.移動_2次元)[0]), 4)}])
    まとめ.to_csv(出し先 / "狭まりと移動.csv", index=False, encoding="utf-8-sig")
    print(まとめ.to_string(index=False))

    # 層ごとの数
    行 = []
    for 層 in 層の順:
        組 = D.組(層)
        for 条件 in ["none", "other"]:
            g = 組[組.condition == 条件]
            ids2 = {s for r in g.itertuples() for s in r.songs}
            行.append({"層": 層, "条件": k.条件の名[条件], "人数": g.participant_id.nunique(),
                       "組": len(g), "延べ曲": int(g.songs.str.len().sum()), "ちがう曲": len(ids2),
                       "1組あたりの曲数（中央）": float(np.median(g.songs.str.len()))})
    層表 = pd.DataFrame(行)
    層表.to_csv(出し先 / "層ごとの数.csv", index=False, encoding="utf-8-sig")
    print(層表.to_string(index=False))

    図1(Y, Y[見], 寄与率, 出し先 / "図1_全曲の地図と見せた曲.png")
    図2(D, 番号, Y, Y, 寄与率, 出し先 / "図2_層ごと.png")
    図3(D, 番号, Y, Y, 寄与率, 出し先 / "図3_ターンの道すじ.png")
    図4(S, 動, 出し先 / "図4_図から距離が読めるか.png")

    ターン表 = ターンごとの数(D, 番号, Z, Y)
    ターン表.to_csv(出し先 / "ターンごとの数.csv", index=False, encoding="utf-8-sig")
    図5(ターン表, D, 番号, Y, Y, 寄与率, 出し先 / "図5_ターンごとの平均.png")
    回 = (ターン表.groupby(["condition", "turn"])
          .agg(人数=("participant_id", "nunique"), 組=("turn", "size"),
               広がり=("5曲の広がり_4次元", "mean"), 見た範囲=("それまでに見た範囲_4次元", "mean"),
               動き=("前の回からの動き_4次元", "mean")).round(4).reset_index())
    回.to_csv(出し先 / "回ごとのまとめ.csv", index=False, encoding="utf-8-sig")
    for 列 in ["5曲の広がり", "前の回からの動き", "それまでに見た範囲"]:
        d = ターン表[[f"{列}_4次元", f"{列}_2次元"]].dropna()
        print(f"回ごとの{列}：4次元と2次元の相関 r = {pearsonr(d.iloc[:,0], d.iloc[:,1])[0]:.4f}（{len(d)}回）")
    print(回[回.turn <= 6].to_string(index=False))

    # 地図のファイル。`対話を見る道具を作る.py`（過程_共通.load）がそのまま読めるように
    # キーを ids / vectors にする。vectors は標準化した4つの数値（決定）
    for 先 in [出し先 / "地図_4数値PCA.npz", k.HERE / "データ/地図_4数値PCA.npz"]:
        np.savez_compressed(先, ids=np.array(ids, dtype=object), vectors=Z.astype(np.float32),
                            軸=軸, 平均=材料["平均"], 標準偏差=材料["標準偏差"], 寄与率=寄与率)
    print(f"→ {出し先}")


if __name__ == "__main__":
    main()
