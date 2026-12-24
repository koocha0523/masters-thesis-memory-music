"""過程と方向の分析（2026-11-25 の分析案、アーリー版 2026-11-26）で共通に使う部品。

読むのは、書き出す.py が作った数の表（参加者・見せた曲・選ぶ操作・発言・AIの答え・最後の曲）と、音の地図と、曲の一覧のジャンルだけ。
発言やAIの文（`文あり/`）は、このファイルでは読まない。

ここで決めていること：
  使う人      ：本番の分析.py と同じ（課題2を終えた人。「くわしく聞いていた」人を除く）
  ジャズ      ：全曲の一覧の genres の最初の語に jazz か lounge を含む曲（11/24 の調べと同じ粗い分け方）
  何番目      ：課題1のカフェ＝1番目、課題2のカフェ＝2番目
  ターン k の頼みの時点で選んでいた曲：選ぶ操作（add・remove）を、その回の発言の時刻より前の分だけ順にたどった集まり
  条件の比べ  ：本番の分析.py と同じ（他人のメモリの人をメモリごとの平均にまとめて Welch。参考に1人ずつの Welch）
  メモリの伏せた番号：M1〜M8。番号と memory_id の対応は `01_刺激/メモリ_加工済み/` に置く
"""

from __future__ import annotations

import csv
import secrets
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import 指標 as m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BLIND_FILE = ROOT / "04_実験/実験1_記憶の入れ替え/01_刺激/メモリ_加工済み/伏せた番号_アーリー版.csv"
HEARD_DETAIL = "くわしく聞いていた"
LABEL = {"none": "メモリなし", "other": "他人のメモリ"}
COLOR = {"none": "#3b6fb6", "other": "#d9762b"}


@dataclass
class Data:
    P: pd.DataFrame                 # 参加者（使う人だけ）
    S: pd.DataFrame                 # 見せた曲（課題1・2）。cafe・pos・jazz・condition つき
    T: pd.DataFrame                 # ターン（参加者・課題・回ごとに1行）：頼みの時刻、見せた5曲
    OPS: pd.DataFrame               # 選ぶ操作（課題1・2、時刻の順）
    F: pd.DataFrame                 # 最後の曲
    idx: dict[str, int]
    V: np.ndarray
    n_excluded: int = 0
    n_heard: int = 0
    _vc: dict[str, np.ndarray] = field(default_factory=dict)

    def vec(self, ids) -> np.ndarray:
        """曲IDの並びを、地図の数の並び（曲数×1280）にする。地図にない曲は飛ばす。"""
        out = []
        for s in ids:
            if s not in self._vc:
                if s not in self.idx:
                    continue
                self._vc[s] = np.asarray(self.V[self.idx[s]], dtype=float)
            out.append(self._vc[s])
        return np.asarray(out).reshape(len(out), self.V.shape[1])

    def cent(self, ids) -> np.ndarray | None:
        X = self.vec(ids)
        return m.centroid(X) if len(X) else None

    def picked_at(self, pid: str, task: str, ts: pd.Timestamp) -> list[str]:
        """その時刻より前の選ぶ操作をたどって、そのとき選んでいた曲を返す。"""
        ops = self.OPS[(self.OPS.participant_id == pid) & (self.OPS.task == task) & (self.OPS.ts < ts)]
        cur: dict[str, None] = {}
        for r in ops.itertuples():
            if r.action == "add":
                cur[r.song_id] = None
            elif r.action == "remove":
                cur.pop(r.song_id, None)
        return list(cur)


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"memory_id": str})


def load(tables: Path, map_path: Path) -> Data:
    """表と地図を読み、使う人だけに絞る。"""
    d = np.load(map_path, allow_pickle=True)
    idx = {s: i for i, s in enumerate(d["ids"])}
    P0 = read(tables / "参加者.csv")
    n_ex = int((P0.excluded == 1).sum())
    P0 = P0[P0.excluded == 0]
    heard = P0.heard_before.fillna("") == HEARD_DETAIL
    P = P0[~heard].copy()
    P["memory_id"] = P.memory_id.fillna("")
    order = P.cafe_order.str.split(">")
    P["cafe1"], P["cafe2"] = order.str[0], order.str[-1]
    keep = ["participant_id", "condition", "memory_id", "cafe_order", "cafe1", "cafe2"]
    genres = read(HERE / "データ/全曲の一覧.csv")[["id", "genres"]].drop_duplicates("id").set_index("id")

    def tag(t: pd.DataFrame) -> pd.DataFrame:
        t = t[t.task.isin(["task1", "task2"])].merge(P[keep], on="participant_id")
        t["cafe"] = np.where(t.task == "task1", t.cafe1, t.cafe2)
        t["pos"] = np.where(t.task == "task1", "1番目", "2番目")
        return t

    S = tag(read(tables / "見せた曲.csv"))
    S = S.join(genres, on="song_id")
    S["jazz"] = S.genres.fillna("").str.split("|").str[0].str.contains("jazz|lounge")
    U = tag(read(tables / "発言.csv"))
    U["ts"] = pd.to_datetime(U.ts, utc=True)
    T = (S.groupby(["participant_id", "task", "turn"]).song_id.apply(list).rename("shown").reset_index()
         .merge(U[["participant_id", "task", "turn", "ts"]], on=["participant_id", "task", "turn"], how="left")
         .merge(P[keep], on="participant_id"))
    T["cafe"] = np.where(T.task == "task1", T.cafe1, T.cafe2)
    T["pos"] = np.where(T.task == "task1", "1番目", "2番目")
    T = T.sort_values(["participant_id", "task", "turn"]).reset_index(drop=True)
    OPS = tag(read(tables / "選ぶ操作.csv"))
    OPS["ts"] = pd.to_datetime(OPS.ts, utc=True)
    OPS = OPS.sort_values("ts")
    F = tag(read(tables / "最後の曲.csv"))
    return Data(P=P.reset_index(drop=True), S=S, T=T, OPS=OPS, F=F, idx=idx, V=d["vectors"],
                n_excluded=n_ex, n_heard=int(heard.sum()))


def only_after(D: Data, after: str | None) -> Data:
    """課題1の最初の発言が、この時刻（日本時間。例 2026-11-24T12:07）より後の人だけに絞る（新しく入った人だけの参考の結果。分析案 6''）。"""
    if not after:
        return D
    t0 = pd.Timestamp(after, tz="Asia/Tokyo").tz_convert("UTC")
    first = D.T[D.T.task == "task1"].groupby("participant_id").ts.min()
    keep = set(first[first > t0].index)
    sel = lambda t: t[t.participant_id.isin(keep)].reset_index(drop=True)  # noqa: E731
    return Data(P=sel(D.P), S=sel(D.S), T=sel(D.T), OPS=sel(D.OPS), F=sel(D.F), idx=D.idx, V=D.V,
                n_excluded=D.n_excluded, n_heard=D.n_heard, _vc=D._vc)


LANDMARKS = ["jazz", "bossa nova", "folk", "rock", "singer-songwriter", "soul", "pop", "hip hop",
             "electronic", "ambient", "lo-fi", "dream pop", "country"]


def plane(D: Data):
    """紙に描くための2軸。
    カフェの曲の一覧で主成分分析をし、フォークを左・ジャズを上に向ける。計算には使わない。
    返り値：(曲IDの並び → 2次元の点 の関数, 背景の点, 目印の表)"""
    from sklearn.decomposition import PCA
    base = pd.read_csv(HERE / "データ/カフェの曲の一覧.csv", usecols=["id", "genres"])
    base = base[base.id.isin(D.idx)].reset_index(drop=True)
    B = np.asarray(D.V[[D.idx[s] for s in base.id]], dtype=np.float32)
    pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(B)
    Y = pca.transform(B)
    first = base.genres.fillna("").str.split("|").str[0].to_numpy()
    flip = np.array([np.sign(np.median(Y[first == "folk", 0])) * -1 or 1, np.sign(np.median(Y[first == "jazz", 1])) or 1])
    Y = Y * flip
    marks = []
    for name in LANDMARKS:
        if (first == name).sum() >= 20:
            x, y = np.median(Y[first == name], axis=0)
            near = [k for k, mk in enumerate(marks) if np.hypot(mk[1] - x, mk[2] - y) < 0.10]
            if near:
                marks[near[0]] = (marks[near[0]][0] + "・" + name, marks[near[0]][1], marks[near[0]][2])
            else:
                marks.append((name, x, y))

    def to2(ids) -> np.ndarray:
        X = D.vec(ids)
        return pca.transform(X.astype(np.float32)) * flip if len(X) else np.zeros((0, 2))
    return to2, Y, pd.DataFrame(marks, columns=["name", "x", "y"])


PCA地図 = HERE / "データ/地図_4数値PCA.npz"


def plane_4数値(D: Data, 地図: Path = PCA地図):
    """紙に描くための2軸（決定。2026-12-10）。

    **全109,269曲の4つの数値（標準化）で決めた PCA の2軸を、そのまま使う。**
    前の `plane()` は 1280次元の音の地図を、カフェの曲の一覧で主成分分析していた
    （全体の地図の正確さ 0.559）。4つの数値なら 0.912 なので、全員共通の地図1枚で足りる。
    軸は `手法_PCA.py` が作った `データ/地図_4数値PCA.npz` から読む（毎回同じ）。

    返り値：(曲IDの並び → 2次元の点 の関数, 背景の点, 目印の表)
    """
    d = np.load(地図, allow_pickle=True)
    軸 = d["軸"]
    全ID = list(d["ids"])
    Z = d["vectors"]
    位置 = {s: i for i, s in enumerate(全ID)}
    Y全 = Z @ 軸

    def to2(ids) -> np.ndarray:
        X = D.vec(ids)
        return (X @ 軸) if len(X) else np.zeros((0, 2))

    # 背景：全曲から無作為に抜いた点（地図が全曲共通になったので、カフェの一覧ではなく全曲から取る）
    rng = np.random.default_rng(42)
    抜く = rng.choice(len(全ID), min(6000, len(全ID)), replace=False)
    genres = read(HERE / "データ/全曲の数値と分類.csv")[["id", "genres"]].drop_duplicates("id").set_index("id")
    背景 = Y全[抜く]
    最初 = genres.genres.reindex([全ID[i] for i in 抜く]).fillna("").str.split("|").str[0].to_numpy()

    # 目印：曲数の多いジャンルの、全曲での真ん中の位置
    全最初 = genres.genres.reindex(全ID).fillna("").str.split("|").str[0].to_numpy()
    marks = []
    for name in LANDMARKS:
        い = 全最初 == name
        if い.sum() >= 50:
            x, y = np.median(Y全[い], axis=0)
            near = [q for q, mk in enumerate(marks) if np.hypot(mk[1] - x, mk[2] - y) < 0.12]
            if near:
                marks[near[0]] = (marks[near[0]][0] + "・" + name, marks[near[0]][1], marks[near[0]][2])
            else:
                marks.append((name, x, y))
    return to2, 背景, pd.DataFrame(marks, columns=["name", "x", "y"]), 最初


def cos(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return float("nan")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def compare(df: pd.DataFrame, col: str, label: str | None = None) -> dict:
    """条件の比べ（本番の分析.py と同じ形）：他人のメモリ − メモリなし。主はメモリごとにまとめた Welch。"""
    a = df[df.condition == "none"][col].dropna().to_numpy(float)
    o = df[df.condition == "other"].dropna(subset=[col])
    b = o[col].to_numpy(float)
    w = m.welch(a, m.memory_means(b, o.memory_id.to_numpy())) if len(o) else m.welch(a, b[:0])
    return {"指標": label or col, "メモリなし_平均": round(a.mean(), 4) if len(a) else np.nan, "人数_なし": len(a),
            "他人のメモリ_平均": round(b.mean(), 4) if len(b) else np.nan, "人数_あり": len(b),
            "メモリの数": o.memory_id.nunique(),
            "差（あり−なし）": round(b.mean() - a.mean(), 4) if len(a) and len(b) else np.nan,
            "p（主：メモリごとにまとめる）": round(w["p"], 4),
            "95%信頼区間（主）": f"{w['下限']:.4f}〜{w['上限']:.4f}" if not np.isnan(w["下限"]) else "",
            "p（参考：1人ずつ）": round(m.welch(a, b)["p"], 4)}


def compare_two(a: np.ndarray, b: np.ndarray, label: str, la: str, lb: str) -> dict:
    """独立な2群の Welch（メモリのまとまりがない比べ。例：メモリなしの人の1番目と2番目）。差は b − a。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    w = m.welch(a, b)
    return {"指標": label, f"{la}_平均": round(a.mean(), 4) if len(a) else np.nan, f"人数_{la}": len(a),
            f"{lb}_平均": round(b.mean(), 4) if len(b) else np.nan, f"人数_{lb}": len(b),
            "差": round(w["差"], 4), "p（Welch）": round(w["p"], 4),
            "95%信頼区間": f"{w['下限']:.4f}〜{w['上限']:.4f}" if not np.isnan(w["下限"]) else ""}


def blind_names(memory_ids: list[str], blind_file: Path = BLIND_FILE) -> dict[str, str]:
    """memory_id → 伏せた番号（M1〜）。対応表がなければ、でたらめな順で作って置く。
    対応表の中身は画面に出さない。新しいメモリが増えたら、続きの番号を足す。"""
    mp: dict[str, str] = {}
    if blind_file.exists():
        with blind_file.open(encoding="utf-8") as f:
            mp = {r["memory_id"]: r["伏せた番号"] for r in csv.DictReader(f)}
    new = [x for x in sorted(set(memory_ids)) if x and x not in mp]
    if new:
        rng = np.random.default_rng(secrets.randbits(64))
        start = len(mp)
        for k, x in enumerate(rng.permutation(new)):
            mp[str(x)] = f"M{start + k + 1}"
        blind_file.parent.mkdir(parents=True, exist_ok=True)
        with blind_file.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["memory_id", "伏せた番号"])
            w.writerows(sorted(mp.items(), key=lambda kv: int(kv[1][1:])))
    return mp


def md(df: pd.DataFrame, digits: int = 4) -> str:
    return df.round(digits).to_markdown(index=False) if len(df) else "（数がない）"


def safe_errors(fn):
    """道具が止まったとき、エラーの種類と行の番号だけを出す（文が画面に混ざらないように）。"""
    import functools
    import sys
    import traceback

    @functools.wraps(fn)
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except SystemExit:
            raise
        except BaseException as e:  # noqa: BLE001
            tb = traceback.extract_tb(e.__traceback__)
            where = " ← ".join(f"{Path(t.filename).name}:{t.lineno}" for t in reversed(tb[-4:]))
            print(f"止まりました：{type(e).__name__}（場所：{where}）", file=sys.stderr)
            raise SystemExit(1) from None
    return run
