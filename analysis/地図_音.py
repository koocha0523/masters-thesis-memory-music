"""音の地図を作る（曲を、30秒の音から作った数の並びにする）。本実験の主な分析に使う地図。

材料は 地図_音/音の埋め込みを作る.py が作った Discogs-EffNet の埋め込み（1曲 1280個の数）。
文字（曲名・タグ・ジャンル）は一切使わない。

作り方（結果を見る前に決めた手順。2026-11-15 決定、2026-11-16 作成）:
  1. 部品（データ/音_部品/部品_*.npz）をつなぎ、曲の順を 全曲の一覧.csv にそろえる
  2. 全曲の平均を引く（どの曲にも共通する成分を除き、曲どうしの違いを見やすくする）
  3. 各曲の並びを長さ1にそろえる（近さを向きの近さ＝コサイン類似度で測るため）
  次元は減らさない（1280のまま）。減らすと「どこまで減らすか」という恣意的な決めごとが増えるため。
  図に描くための2次元だけ、主成分分析（ばらつきの大きい向きを順に取り出す方法）の最初の2軸で作る。

確かめ（結果/地図_音の説明.md に書く）:
  - 同じ歌手の曲が、いちばん近い曲になる割合（偶然の割合と比べる）
  - 同じジャンルの曲が、近い10曲に入る割合（偶然と比べる）
  - タグの地図との一致（ランダムな曲の組で、2つの地図の近さの順位相関）
  - 軸ごとに、Discogs のスタイル（模型が出す400の音楽の型）と強く結びつくもの

使い方:
    uv run python 地図_音.py
    追試（2026-11-24）：uv run python 地図_音.py --部品 データ/音_部品_追試 --出力 データ/地図_音_追試.npz --説明 結果/地図_音_追試の説明.md
出力:
    データ/地図_音.npz        （ids, vectors[float32, 1280次元], axes2d）
    結果/地図_音の説明.md
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
PARTS = HERE / "データ" / "音_部品"
SONGS = HERE / "データ" / "全曲の一覧.csv"
TAGMAP = HERE / "データ" / "地図_タグ全曲.npz"
LABELS = HERE / "地図_音" / "モデル" / "discogs-effnet-bs64-1.json"
OUT = HERE / "データ" / "地図_音.npz"
EXPLAIN = HERE / "結果" / "地図_音の説明.md"
SEED = 20261116
N_CHECK = 3000      # 近さを確かめる曲の数
N_PAIRS = 50000     # タグの地図と比べる曲の組の数


def load_parts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids, emb, sty = [], [], []
    for p in sorted(PARTS.glob("部品_*.npz")):
        z = np.load(p)
        ids.append(z["ids"].astype(str)); emb.append(z["emb"]); sty.append(z["styles"])
    return np.concatenate(ids), np.concatenate(emb), np.concatenate(sty)


def nearest(V: np.ndarray, rows: np.ndarray, k: int) -> np.ndarray:
    """rows の曲それぞれについて、自分を除く近い k 曲の番号（コサイン類似度）。"""
    out = []
    for a in range(0, len(rows), 500):
        r = rows[a:a + 500]
        sim = V[r] @ V.T
        sim[np.arange(len(r)), r] = -np.inf
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sim, top, axis=1), axis=1)
        out.append(np.take_along_axis(top, order, axis=1))
    return np.concatenate(out)


def checks(V: np.ndarray, songs: pd.DataFrame, rng: np.random.Generator) -> list[str]:
    rows = rng.choice(len(V), N_CHECK, replace=False)
    artist = songs["artist"].str.lower().to_numpy()
    genre1 = songs["genres"].str.split("|").str[0].fillna("").to_numpy()
    nn = nearest(V, rows, 10)
    same_art = np.mean(artist[nn[:, 0]] == artist[rows])
    # 偶然：ランダムな曲が同じ歌手である割合
    rnd = rng.integers(0, len(V), N_CHECK)
    base_art = np.mean(artist[rnd] == artist[rows])
    has_g = genre1[rows] != ""
    same_g = np.mean([(genre1[nn[i]] == genre1[r]).mean() for i, r in enumerate(rows) if has_g[i]])
    base_g = np.mean(genre1[rnd][has_g] == genre1[rows][has_g])
    lines = [
        f"- 同じ歌手の曲が、いちばん近い曲になる割合：**{same_art:.3f}**（偶然なら {base_art:.4f}。{N_CHECK}曲で）",
        f"- 最初のジャンルが同じ曲が、近い10曲に入る割合：**{same_g:.3f}**（偶然なら {base_g:.3f}。ジャンルのある曲で）",
    ]
    t = np.load(TAGMAP, allow_pickle=True)
    tidx = {s: i for i, s in enumerate(t["ids"].astype(str))}
    T = t["vectors"]
    a, b = rng.integers(0, len(V), N_PAIRS), rng.integers(0, len(V), N_PAIRS)
    ia = np.array([tidx[s] for s in songs["id"].to_numpy()[a]])
    ib = np.array([tidx[s] for s in songs["id"].to_numpy()[b]])
    s_audio = np.einsum("ij,ij->i", V[a], V[b])
    s_tag = np.einsum("ij,ij->i", T[ia], T[ib])
    rho = spearmanr(s_audio, s_tag).statistic
    lines.append(f"- タグの地図との一致（ランダムな曲の組 {N_PAIRS}組、近さの順位相関）：**{rho:.2f}**"
                 "（1なら同じ、0なら無関係。音とタグは別の情報なので、ほどほどの値が見込まれる）")
    row_of = {sid: i for i, sid in enumerate(songs["id"].to_numpy())}
    tag_ids = t["ids"].astype(str)
    tag_nn = nearest(T.astype(np.float32), np.array([tidx[s] for s in songs["id"].to_numpy()[rows]]), 1)
    tag_art = np.mean(artist[[row_of.get(tag_ids[j], 0) for j in tag_nn[:, 0]]] == artist[rows])
    lines.append(f"- 参考：タグの地図で、同じ歌手の曲がいちばん近くなる割合 {tag_art:.3f}")
    return lines


def build(parts: Path = PARTS, out: Path = OUT, explain: Path = EXPLAIN) -> None:
    global PARTS, OUT, EXPLAIN
    PARTS, OUT, EXPLAIN = parts, out, explain
    songs = pd.read_csv(SONGS, dtype=str).fillna("")
    ids, emb, sty = load_parts()
    if len(set(ids)) != len(ids):
        raise ValueError("部品の中に同じ曲が2回あります")
    missing = set(songs["id"]) - set(ids)
    logger.info("部品の曲 %d、一覧の曲 %d、部品にない曲 %d", len(ids), len(songs), len(missing))
    if missing:
        songs = songs[~songs["id"].isin(missing)].reset_index(drop=True)
    order = pd.Series(np.arange(len(ids)), index=ids)[songs["id"]].to_numpy()
    emb, sty = emb[order], sty[order]
    mean = emb.mean(axis=0, dtype=np.float64)
    V = (emb - mean).astype(np.float32)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    # 図のための2次元（主成分分析の最初の2軸）。全曲のばらつきから求める
    cov = np.cov(V[::5].T.astype(np.float64))
    w, vec = np.linalg.eigh(cov)
    comp = vec[:, ::-1][:, :8].T
    ratio = w[::-1][:8] / w.sum()
    P = V @ comp.T.astype(np.float32)
    axes2d = P[:, :2].copy()
    np.savez_compressed(OUT, ids=songs["id"].to_numpy(), vectors=V, axes2d=axes2d.astype(np.float32))
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()

    rng = np.random.default_rng(SEED)
    labels = np.array(json.loads(LABELS.read_text())["classes"])
    lines = ["# 音の地図の説明（自動で作った）", "",
             f"- 曲：{len(songs)}曲（部品にない曲 {len(missing)}）。材料：Discogs-EffNet の埋め込み（1280次元、区切りの平均）",
             "- 作り方：全曲の平均を引き、長さ1にそろえる。次元は減らさない",
             f"- ファイル：`データ/地図_音.npz`（sha256 {sha[:16]}…）",
             f"- 図の2軸：主成分分析の第1・第2軸（ばらつきの {ratio[0]:.3f}、{ratio[1]:.3f}）",
             "", "## 地図が音楽の違いをとらえているかの確かめ", ""]
    lines += checks(V, songs, rng)
    lines += ["", "## 軸ごとに結びつくスタイル（主成分の第1〜8軸）", "",
              "各軸の値と、模型が出す400のスタイルの当てはまり具合との相関。プラスとマイナスの向きで強い上位5つ。", "",
              "| 軸 | ばらつきの割合 | プラスの向き | マイナスの向き |", "|---|---|---|---|"]
    sub = rng.choice(len(V), 20000, replace=False)
    S = sty[sub] - sty[sub].mean(axis=0)
    S /= np.maximum(S.std(axis=0), 1e-12)
    for k in range(8):
        x = (P[sub, k] - P[sub, k].mean()) / P[sub, k].std()
        r = (S * x[:, None]).mean(axis=0)
        top = ", ".join(labels[np.argsort(-r)[:5]])
        bot = ", ".join(labels[np.argsort(r)[:5]])
        lines.append(f"| {k + 1} | {ratio[k]:.3f} | {top} | {bot} |")
    EXPLAIN.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("音の地図を作りました: %s（%d曲 × %d次元）sha256 %s", OUT, len(V), V.shape[1], sha)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--部品", type=Path, default=PARTS, help="音の埋め込みの部品のフォルダ")
    ap.add_argument("--出力", type=Path, default=OUT, help="地図のファイル（追試では元と別の名前にする）")
    ap.add_argument("--説明", type=Path, default=EXPLAIN, help="説明のファイル")
    a = ap.parse_args()
    if a.出力.resolve() == OUT.resolve() and a.部品.resolve() != PARTS.resolve():
        raise SystemExit("追試の部品から作るときは、--出力 を元の地図と別の名前にしてください")
    build(a.部品, a.出力, a.説明)
