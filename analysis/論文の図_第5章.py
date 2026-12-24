"""第5章（実験の方法）の論文の図のうち、結果の地図の画像を書き出す。2026-12-17 作成。

筆者の方針（`論文の図_第6章.py` と同じ）
  - 結果の地図は、実験1の図の道具の形のまま（色・描き方を変えない）。
    変えるのは、図の題を外すこと、書体を Noto Sans JP にそろえること、実験の曲の点を描かないことだけ。
  - PCA と U-Matrix の地図は、必ず全体の地図を描く（拡大しない）。
  - 第5章は「地図の作り方」の章なので、地図には全曲だけを描く（実験の結果は第6章に置く）。

**既存の道具は1行も変えない。** 既存の道具を読み込み、その関数と描き方の値（六角形の数・色・濃さ）をそのまま使う。

書き出す図（300 dpi、`06_原稿/図表/第4章/作り方/<キー>_元.png`。Figma の図の枠に置く元の画像）
  4つの地図          PCA・UMAP・コレスポンデンス分析・SOM（U-Matrix）の全曲の地図を 2×2 に
                     （もと：手法_PCA.図1、手法_UMAP.図1、手法_コレスポンデンス分析 の図1、手法_SOM_ESOM.U図）
  PCAの忠実さ        曲どうしの距離／最後の8曲の散らばり／最後の8曲の重心の移動 の3枚（もと：手法_PCA.図4）
  U-Matrixの区画     ESOM 50×82 の U-Matrix（尾根を濃く）、区画の境、ます目18個以上の区画の名前（34個まで）
                     （もと：対話を見る道具を作る.umatrix_layer と同じ描き方。matplotlib 版は 実験2_UMATに全曲を置く.地図）
  地図の読み方_PCA   PCA の全曲の雲だけ（もと：実験1_一人ずつPCAに描く.下じき。ジャンルの目印は描かない）
  地図の読み方_UMAT  U-Matrixの区画と同じ地図に、大きい区画8つの名前だけ

使い方（分析の道具のフォルダで）
  uv run python 論文の図_第5章.py

読むもの
  `データ/`（全曲の数値・PCA の軸・コレスポンデンス分析の座標）と `結果/`（UMAP の座標・ESOM・区画・
  PCA の狭まりと移動の表）。PCAの忠実さの1枚目（AIが見せた1,433曲の曲どうしの距離）だけは、
  どの曲を見せたかが `結果/` に残っていないため、`書き出し/本実験/` の数だけの表
  （参加者.csv の除外の列と、見せた曲.csv の曲ID の列）を読む（`手法_PCA.py` と同じ絞り方）。
  生データ・発言・AIの文・メモリの文章・検索の言葉は読まない。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import 手法_共通 as k  # noqa: E402
import 手法_SOM_ESOM as ESOM  # noqa: E402
import Uマトリクス_下じき as UM  # noqa: E402
import 実験1_一人ずつPCAに描く as P1  # noqa: E402
import 実験2_UMATに全曲を置く as UA  # noqa: E402

logger = logging.getLogger(__name__)

出し先 = (HERE / "../../../06_原稿/図表/第4章/作り方").resolve()
書体 = ["Noto Sans JP", "Hiragino Sans", "sans-serif"]
UMAPの近傍 = 15                    # 手法_UMAP の3つの設定（15・50・200）のうち、UMAP の既定の値
名前の最小ます = 18                # 対話を見る道具の U-Matrix と同じ
名前の最大数 = 34
読み方の名前の数 = 8
本文の相関 = {"曲どうしの距離": 0.913, "最後の8曲の散らばり": 0.912, "最後の8曲の重心の移動": 0.931}


def 書体をそろえる() -> None:
    """読み込んだ道具が書体を Hiragino に戻すので、読み込みのあとで Noto Sans JP にする。"""
    plt.rcParams["font.family"] = 書体
    plt.rcParams["axes.unicode_minus"] = False


def 保存(fig: Figure, キー: str) -> Path:
    出し先.mkdir(parents=True, exist_ok=True)
    先 = 出し先 / f"{キー}_元.png"
    fig.savefig(先, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    logger.info("図 → %s", 先.name)
    return 先


# ───────────────────────── 地図の材料（保存済みのものだけ） ─────────────────────────

def PCAの材料() -> dict:
    """`手法_PCA.py` が保存した地図（標準化した4つの数値と2つの軸）。Y = Z @ 軸 は 手法_PCA と同じ。"""
    d = np.load(k.HERE / "データ/地図_4数値PCA.npz", allow_pickle=True)
    Z = np.asarray(d["vectors"], float)
    return {"ids": list(d["ids"]), "Z": Z, "Y": Z @ d["軸"], "寄与率": d["寄与率"]}


def ESOMの材料() -> dict:
    """`手法_SOM_ESOM.py` が保存した 50×82 の ESOM（ジャッカード 50-50）。"""
    d = np.load(k.HERE / "結果/手法_SOM_ESOM/ESOM_ジャッカード 50-50.npz")
    return {"g": SimpleNamespace(位置=d["位置"], 列数=ESOM.本番の列),
            "組": d["組"], "壁": d["壁"], "U": d["U"]}


# ───────────────────────── 1. 4つの地図 ─────────────────────────

def PCAの面(fig: Figure, ax, A: dict) -> None:
    """手法_PCA.図1 から、AIが見せた曲の点と凡例と題を外したもの。"""
    Y, 寄与率 = A["Y"], A["寄与率"]
    hb = ax.hexbin(Y[:, 0], Y[:, 1], gridsize=90, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    fig.colorbar(hb, ax=ax, label="その六角形に入る曲数（対数）")
    ax.set_xlabel(f"第1軸：暗い・落ち着く ← → 明るい・踊れる（{寄与率[0]*100:.1f}%）")
    ax.set_ylabel(f"第2軸：遅い・穏やか ← → 速い・勢いがある（{寄与率[1]*100:.1f}%）")
    ax.axhline(0, c="#999", lw=0.5)
    ax.axvline(0, c="#999", lw=0.5)


def UMAPの面(ax) -> None:
    """手法_UMAP.図1 の1枚（近傍15）から、AIが見せた曲の点と凡例を外したもの。座標は保存済みのものを使う。"""
    Y = np.load(k.HERE / f"結果/手法_UMAP/配置_近傍{UMAPの近傍}.npy")
    良 = np.isfinite(Y).all(1)
    ax.hexbin(Y[良, 0], Y[良, 1], gridsize=110, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    ax.set_xticks([])
    ax.set_yticks([])


def CAの面(ax) -> None:
    """手法_コレスポンデンス分析 の図1（全体の地図、拡大しない形）から、点と凡例と題を外したもの。"""
    Y = np.asarray(np.load(k.HERE / "データ/地図4つ/コレスポンデンス分析.npz", allow_pickle=True)["Y"], float)
    慣 = pd.read_csv(k.HERE / "結果/手法_コレスポンデンス分析/慣性.csv", encoding="utf-8-sig")
    割1, 割2 = 慣["割合(%)"].iloc[0], 慣["割合(%)"].iloc[1]
    ax.hexbin(Y[:, 0], Y[:, 1], gridsize=90, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    ax.set_xlabel(f"第1軸（{割1:.2f}%）")
    ax.set_ylabel(f"第2軸（{割2:.2f}%）")


def 四つの地図(A: dict, S: dict) -> Path:
    fig, axs = plt.subplots(2, 2, figsize=(18, 11.5))
    PCAの面(fig, axs[0, 0], A)
    UMAPの面(axs[0, 1])
    CAの面(axs[1, 0])
    ESOM.U図(axs[1, 1], S["g"], S["組"], S["壁"], S["U"], None, "")   # 赤い点（AIの曲）は渡さない
    for ax, 題 in zip(axs.ravel(), ["PCA", f"UMAP（近傍 {UMAPの近傍}）", "コレスポンデンス分析",
                                   "SOM（ESOM 50×82 の U-Matrix）"]):
        ax.set_title(題, fontsize=13)
    fig.tight_layout()
    return 保存(fig, "4つの地図")


# ───────────────────────── 2. PCAの忠実さ ─────────────────────────

def 見せた曲の番号(番号: dict[str, int]) -> list[int]:
    """AIが見せた曲（54人・課題1と2）の、全曲の中の番号。`手法_共通.参加者の記録` と同じ絞り方で、
    要る列だけを読む（曲ID と、除外・聞いていたかの列）。"""
    表 = Path(k.表の場所)
    P = pd.read_csv(表 / "参加者.csv", encoding="utf-8-sig",
                    usecols=["participant_id", "excluded", "heard_before"])
    P = P[P.excluded == 0]
    P = P[P.heard_before.fillna("") != k.くわしく聞いていた]
    t = pd.read_csv(表 / "見せた曲.csv", encoding="utf-8-sig", usecols=["participant_id", "task", "song_id"])
    t = t[t.participant_id.isin(set(P.participant_id)) & t.task.isin(["task1", "task2"])]
    return [番号[s] for s in sorted({s for s in t.song_id if s in 番号})]


def 忠実さ(A: dict) -> tuple[Path, dict]:
    """手法_PCA.図4 の2枚（狭まり・移動）の前に、曲どうしの距離の1枚を足して3枚にする。

    2枚目と3枚目は 手法_PCA.図4 の描き方そのまま（表は 手法_PCA が保存した 結果/手法_PCA/ の表）。
    1枚目は 1,026,028組あるので点では描けない。全曲の地図と同じ灰色の六角形（対数）で濃さを描く。
    """
    番号 = {s: i for i, s in enumerate(A["ids"])}
    見 = 見せた曲の番号(番号)
    d4 = pdist(A["Z"][見], metric="euclidean")
    d2 = pdist(A["Y"][見], metric="euclidean")
    S = pd.read_csv(k.HERE / "結果/手法_PCA/狭まり_組ごと.csv", encoding="utf-8-sig")
    動 = pd.read_csv(k.HERE / "結果/手法_PCA/移動_人ごと.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    ax = axes[0]
    r0 = pearsonr(d4, d2)[0]
    ax.hexbin(d4, d2, gridsize=90, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    hi = max(d4.max(), d2.max())
    ax.plot([0, hi], [0, hi], "--", c="#888", lw=0.8)
    ax.set_xlabel("4つの数値（4次元）で測った値")
    ax.set_ylabel("2軸の図（2次元）で測った値")
    ax.set_title(f"曲どうしの距離　r = {r0:.3f}（{len(見):,}曲の{len(d4):,}組）")
    数 = {"曲どうしの距離": round(float(r0), 3)}
    # ↓ 手法_PCA.図4 の描き方そのまま（題の言葉だけ本文に合わせた）
    for ax, df, x, y, 題, n in [
        (axes[1], S, "広がり_4次元", "広がり_2次元", "最後の8曲の散らばり", f"{len(S)}組"),
        (axes[2], 動, "移動_4次元", "移動_2次元", "最後の8曲の重心の移動", f"{len(動)}人"),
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
        数[題] = round(float(r), 3)
    fig.tight_layout()
    return 保存(fig, "PCAの忠実さ"), 数


# ───────────────────────── 3・4. U-Matrix ─────────────────────────

def 区画の名前を置く(ax, M: dict, 区画たち: list[int], 字: float) -> None:
    """区画の真ん中に名前。白い下じきで尾根の上でも読めるように（実験3_UMATに曲を置く.名前を置く と同じ見た目）。
    前の名前と重なるときは上下に少しずらす（名前は落とさない）。"""
    P, 札 = M["位置"], M["札"]
    x0, x1 = P[:, 0].min(), P[:, 0].max()
    幅x, 幅y = 字 * 1.25, 字 * 0.36          # 名前1つが占めるおおよその広さ（地図の目盛り）
    置いた: list[np.ndarray] = []
    for b in 区画たち:
        c = P[札 == b].mean(axis=0)
        c[0] = min(max(c[0], x0 + 5.0), x1 - 5.0)
        for i in range(10):
            if not any(abs(c[0] - q[0]) < 幅x and abs(c[1] - q[1]) < 幅y for q in 置いた):
                break
            c[1] += 幅y * 0.55 * (i + 1) * (1 if i % 2 == 0 else -1)
        置いた.append(c.copy())
        ax.text(c[0], c[1], M["名前"].get(b, f"区画{b}").replace("／", "\n"), ha="center", va="center",
                fontsize=字, color="#222", linespacing=0.92, zorder=9,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.72))


def 大きい区画(M: dict, 最小: int, 最大数: int) -> list[int]:
    """対話を見る道具を作る.umatrix_layer と同じ決め方：曲数の多い区画から順に、ます目が 最小 個以上の区画を 最大数 まで。"""
    ます = pd.Series(M["札"]).value_counts()
    出: list[int] = []
    for b in M["表"].sort_values("曲数", ascending=False)["盆地"]:
        if ます.get(int(b), 0) >= 最小 and len(出) < 最大数:
            出.append(int(b))
    return 出


def U地図(M: dict, 区画たち: list[int], 字: float, キー: str, 大きさ=(16, 9)) -> Path:
    """対話を見る道具の U-Matrix と同じ描き方：区画のうすい色＋尾根（U の高さ、真ん中〜上位3%）を濃い灰で重ねる＋区画の境に白い線。"""
    fig, ax = plt.subplots(figsize=大きさ)
    UA.地図(ax, M, UA.区画の地の色(M))          # 強さ 0.78 ＝ 対話を見る道具と同じ
    区画の名前を置く(ax, M, 区画たち, 字)
    return 保存(fig, キー)


def PCAの読み方(B: dict) -> Path:
    """実験1_一人ずつPCAに描く.下じき から、ジャンルの目印と目盛りの数字を外したもの。"""
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    H, xe, ye = B["H"], B["xe"], B["ye"]
    ax.pcolormesh(xe, ye, H.T, cmap="Greys", norm=LogNorm(vmin=1, vmax=H.max()),
                  alpha=0.55, shading="auto", rasterized=True)
    ax.set_xlabel("第1軸　暗い・落ち着く ← → 明るい・踊れる", fontsize=11)
    ax.set_ylabel("第2軸　遅い・穏やか ← → 速い・激しい（勢いがある）", fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[0], ye[-1])
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    return 保存(fig, "地図の読み方_PCA")


# ───────────────────────── main ─────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    書体をそろえる()
    A = PCAの材料()
    S = ESOMの材料()
    M = UM.地図を読む()

    書いた = [四つの地図(A, S)]
    先, 数 = 忠実さ(A)
    書いた.append(先)
    for 名, v in 数.items():
        logger.info("  %s：図 %.3f／本文 %.3f → %s", 名, v, 本文の相関[名], "合う" if v == 本文の相関[名] else "ちがう")

    名前 = 大きい区画(M, 名前の最小ます, 名前の最大数)
    logger.info("区画 %d、ます目%d個以上 %d、名前を書く %d", int(M["札"].max()) + 1, 名前の最小ます,
                int((pd.Series(M["札"]).value_counts() >= 名前の最小ます).sum()), len(名前))
    書いた.append(U地図(M, 名前, 6.4, "U-Matrixの区画"))
    書いた.append(PCAの読み方(P1.下じきを作る()))
    書いた.append(U地図(M, 名前[:読み方の名前の数], 10.5, "地図の読み方_UMAT"))

    from PIL import Image
    for p in 書いた:
        with Image.open(p) as im:
            logger.info("  %s　%d×%d px", p.name, *im.size)


if __name__ == "__main__":
    main()
