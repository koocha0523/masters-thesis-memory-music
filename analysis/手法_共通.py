"""4つの手法（PCA・UMAP・コレスポンデンス分析・supersom）が共通で使う下ごしらえ。

ここで決めていること（の決定 と）:
  材料1　4つの数値  tempo・valence・energy・danceability。
                    **全109,269曲の平均と標準偏差で標準化する。**
                    標準化しないと曲どうしの離れ具合の99.9%が tempo で決まる
  材料2　853ジャンル  genres の0/1（1曲が持つジャンルに1）。tags は使わない。
                      **1曲の中の重複は取り除く**（109,269曲のうち11,982曲が同じジャンルを2回書いている）
  距離　　4つの数値 → ユークリッド、ジャンル → ジャッカード
  種　　　42
  使う人　excluded が 0 で、heard_before が「くわしく聞いていた」でない人（= 54人）
  課題　　task1・task2 だけ。**practice（練習）は外す**（全員に同じ5曲を見せる固定の課題）
  層　　　4層すべて：見せた曲 / 試聴（play）/ 選ぶ操作（add）/ 最後の8曲

読むのは `書き出す.py` が作った表と `データ/全曲の数値と分類.csv` だけ。
生データ（`04_実験/*/05_生データ/`）は読まない。参加者の発言・AIの文・メモリの文章も読まない。

使い方（ほかのプログラムから）:
    import 手法_共通 as k
    曲 = k.全曲()                    # 109,269曲の表
    Z, 平均, 標準偏差 = k.標準化(曲)   # 109269×4
    G, ジャンル名 = k.ジャンル行列(曲)  # 109269×853 の疎行列
    D = k.参加者の記録()              # 層ごとの曲の並び
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
曲の表 = HERE / "データ/全曲の数値と分類.csv"
表の場所 = HERE / "../書き出し/本実験"
置き場 = HERE / "データ/手法共通"
種 = 42
数値の列 = ["tempo", "valence", "energy", "danceability"]
くわしく聞いていた = "くわしく聞いていた"
条件の名 = {"none": "メモリなし", "other": "他人のメモリ"}
条件の色 = {"none": "#3b6fb6", "other": "#d9762b"}


def 全曲(path: Path | None = None) -> pd.DataFrame:
    """全109,269曲の id・4つの数値・genres を読む。"""
    df = pd.read_csv(path or 曲の表, usecols=["id", *数値の列, "genres"])
    df = df.drop_duplicates("id").reset_index(drop=True)
    if df[数値の列].isna().any().any():
        raise ValueError("4つの数値に空があります")
    return df


def 標準化(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4つの数値を、全曲の平均と標準偏差でそろえる。返り値は (Z, 平均, 標準偏差)。"""
    X = df[数値の列].to_numpy(dtype=float)
    平均 = X.mean(axis=0)
    標準偏差 = X.std(axis=0, ddof=0)
    return (X - 平均) / 標準偏差, 平均, 標準偏差


def ジャンルの並び(genres: pd.Series) -> list[list[str]]:
    """曲ごとのジャンルの並び（曲の中の重複を取り除き、書かれた順を保つ）。"""
    out = []
    for s in genres.fillna("").to_numpy():
        seen: dict[str, None] = {}
        for g in str(s).split("|"):
            g = g.strip()
            if g:
                seen[g] = None
        out.append(list(seen))
    return out


def ジャンル行列(df: pd.DataFrame):
    """853ジャンルの0/1の疎行列（曲数×ジャンル数）と、ジャンル名の並びを返す。"""
    from scipy import sparse

    並び = ジャンルの並び(df.genres)
    名 = sorted({g for gs in 並び for g in gs})
    番号 = {g: i for i, g in enumerate(名)}
    行, 列 = [], []
    for i, gs in enumerate(並び):
        for g in gs:
            行.append(i)
            列.append(番号[g])
    G = sparse.csr_matrix((np.ones(len(行), dtype=np.int8), (行, 列)), shape=(len(df), len(名)))
    return G, 名


# ───────────────────────── 参加者の記録 ─────────────────────────


@dataclass
class 記録:
    参加者: pd.DataFrame          # 54人。participant_id, condition, memory_id, cafe_order, cafe1, cafe2
    層: dict[str, pd.DataFrame]   # 層の名 → participant_id, task, turn(あれば), song_id
    除いた人数: int
    聞いていた人数: int

    def 組(self, 層の名: str) -> pd.DataFrame:
        """参加者×課題ごとに、その層の曲IDの並び（重複を取り除く）。"""
        t = self.層[層の名]
        g = (t.groupby(["participant_id", "task"], sort=False).song_id
             .apply(lambda s: list(dict.fromkeys(s))).rename("songs").reset_index())
        return g.merge(self.参加者, on="participant_id")

    def ターン(self) -> pd.DataFrame:
        """参加者×課題×回ごとに、見せた5曲の並び。"""
        t = self.層["見せた曲"]
        g = (t.groupby(["participant_id", "task", "turn"], sort=False).song_id
             .apply(list).rename("songs").reset_index())
        return g.sort_values(["participant_id", "task", "turn"]).merge(self.参加者, on="participant_id")


def _読む(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig", dtype={"memory_id": str})


def 参加者の記録(表: Path | None = None) -> 記録:
    """表を読み、54人・課題1と2だけに絞り、4層を取り出す。"""
    表 = Path(表 or 表の場所)
    P0 = _読む(表 / "参加者.csv")
    除いた = int((P0.excluded == 1).sum())
    P0 = P0[P0.excluded == 0]
    聞いていた = P0.heard_before.fillna("") == くわしく聞いていた
    P = P0[~聞いていた].copy()
    P["memory_id"] = P.memory_id.fillna("")
    順 = P.cafe_order.str.split(">")
    P["cafe1"], P["cafe2"] = 順.str[0], 順.str[-1]
    P = P[["participant_id", "condition", "memory_id", "cafe_order", "cafe1", "cafe2"]].reset_index(drop=True)
    使う人 = set(P.participant_id)

    def 絞る(t: pd.DataFrame) -> pd.DataFrame:
        return t[t.participant_id.isin(使う人) & t.task.isin(["task1", "task2"])].reset_index(drop=True)

    見せた = 絞る(_読む(表 / "見せた曲.csv"))[["participant_id", "task", "turn", "song_id"]]
    試聴 = 絞る(_読む(表 / "試聴.csv"))
    試聴 = 試聴[試聴.action == "play"][["participant_id", "task", "song_id"]].reset_index(drop=True)
    操作 = 絞る(_読む(表 / "選ぶ操作.csv"))
    操作 = 操作[操作.action == "add"][["participant_id", "task", "song_id"]].reset_index(drop=True)
    最後 = 絞る(_読む(表 / "最後の曲.csv"))[["participant_id", "task", "song_id"]]
    層 = {"見せた曲": 見せた, "試聴": 試聴, "選ぶ操作": 操作, "最後の8曲": 最後}
    return 記録(参加者=P, 層=層, 除いた人数=除いた, 聞いていた人数=int(聞いていた.sum()))


# ───────────────────────── 離れ具合（ の距離） ─────────────────────────


def 広がり_ユークリッド(X: np.ndarray) -> float:
    """広がり：すべての2曲の組のユークリッド距離の平均。2曲未満なら nan。"""
    X = np.asarray(X, dtype=float)
    if len(X) < 2:
        return float("nan")
    from scipy.spatial.distance import pdist

    return float(pdist(X, metric="euclidean").mean())


def 広がり_ジャッカード(B: np.ndarray) -> float:
    """広がり：すべての2曲の組のジャッカード距離の平均（0/1の並び）。2曲未満なら nan。"""
    B = np.asarray(B, dtype=bool)
    if len(B) < 2:
        return float("nan")
    from scipy.spatial.distance import pdist

    d = pdist(B, metric="jaccard")
    return float(np.nanmean(d))


def 移動(X1: np.ndarray, X2: np.ndarray) -> float:
    """移動：2つの集まりの重心どうしのユークリッド距離。"""
    X1, X2 = np.asarray(X1, dtype=float), np.asarray(X2, dtype=float)
    if len(X1) == 0 or len(X2) == 0:
        return float("nan")
    return float(np.linalg.norm(X2.mean(axis=0) - X1.mean(axis=0)))


def 曲を引く(ids, 番号: dict[str, int], M) -> np.ndarray:
    """曲IDの並びを行の並びにする。表にない曲は飛ばす。"""
    行 = [番号[s] for s in ids if s in 番号]
    if not 行:
        return np.zeros((0, M.shape[1]))
    out = M[行]
    return np.asarray(out.todense()) if hasattr(out, "todense") else np.asarray(out)


# ───────────────────────── 保存 ─────────────────────────


def 材料を作る(表: Path | None = None, 作り直す: bool = False) -> dict:
    """4つの数値（標準化）と853ジャンルの0/1を作り、置き場に保存して返す。"""
    from scipy import sparse

    置き場.mkdir(parents=True, exist_ok=True)
    数値の箱 = 置き場 / "数値_標準化.npz"
    ジャンルの箱 = 置き場 / "ジャンル_0と1.npz"
    曲 = 全曲()
    if not 作り直す and 数値の箱.exists() and ジャンルの箱.exists():
        d = np.load(数値の箱, allow_pickle=True)
        G = sparse.load_npz(ジャンルの箱)
        名 = list(np.load(置き場 / "ジャンル名.npy", allow_pickle=True))
        return {"ids": list(d["ids"]), "Z": d["Z"], "平均": d["平均"], "標準偏差": d["標準偏差"],
                "G": G, "ジャンル名": 名, "曲": 曲}
    Z, 平均, 標準偏差 = 標準化(曲)
    G, 名 = ジャンル行列(曲)
    np.savez_compressed(数値の箱, ids=np.array(曲.id.to_numpy(), dtype=object), Z=Z,
                        平均=平均, 標準偏差=標準偏差)
    sparse.save_npz(ジャンルの箱, G)
    np.save(置き場 / "ジャンル名.npy", np.array(名, dtype=object))
    return {"ids": list(曲.id), "Z": Z, "平均": 平均, "標準偏差": 標準偏差, "G": G, "ジャンル名": 名, "曲": 曲}


if __name__ == "__main__":
    材料 = 材料を作る(作り直す=True)
    D = 参加者の記録()
    print(f"曲 {len(材料['ids']):,}曲、ジャンル {len(材料['ジャンル名']):,}種")
    print("4つの数値の平均:", dict(zip(数値の列, 材料["平均"].round(3))))
    print("4つの数値の標準偏差:", dict(zip(数値の列, 材料["標準偏差"].round(3))))
    print(f"参加者 {len(D.参加者)}人（除いた {D.除いた人数}人、くわしく聞いていた {D.聞いていた人数}人）")
    print(D.参加者.condition.value_counts().to_dict())
    for 名, t in D.層.items():
        print(f"  {名}: 行 {len(t):,}、ちがう曲 {t.song_id.nunique():,}、組 {t.groupby(['participant_id','task']).ngroups}")
    ターン = D.ターン()
    print(f"ターン {len(ターン)}回、1回の曲数 {sorted(set(ターン.songs.str.len()))}")
