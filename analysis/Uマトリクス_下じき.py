"""U-Matrix で「はじめの2回」と「おわりの2回」を比べるための、共通の部品。

→ 案は `05_分析と結果/検討中/手法ごとのレポート/26_Uマトリクスで前半と後半を比べる_案.md`。

**ベクトルと重心をいっさい使わない。** U-Matrix のます目の上の位置は座標ではない。
壁の低いところを3ます動いても中身は変わらず、壁の高いところを1ます動くとジャンルが変わる。
2点の真ん中を取ると、壁の向こうの、どちらとも似ていないますに落ちる。
**だから、使うのは「どのますに入ったか」「どの区画（盆地）に入ったか」という数え上げだけ。**

地図　ESOM 50×82＝4,100ます（ジャッカード 50-50）、壁 12,037組、区画 63。

読むのは `データ/全曲の数値と分類.csv` と `書き出し/本実験/` の表だけ。
生データ・参加者の発言・AIの文・メモリの文章は読まない。
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import 手法_共通 as k

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

地図もと = k.HERE / "結果/手法_SOM_ESOM/ESOM_ジャッカード 50-50.npz"
盆地もと = k.HERE / "結果/手法_SOM_クラスター"
出し先 = k.HERE / "結果/Uマトリクス_前半と後半"

話した回数の下限 = 4      # はじめの2回とおわりの2回が重ならないため
名前をかく = 14           # 地図に名前を書く区画の数（曲数の多い順）
ますの大きさ = 11


def 短い名(行: pd.Series) -> str:
    """区画の名前を、いちばん効いているジャンル2つに縮める。"""
    s = str(行["特徴的なジャンル"])
    if s.startswith("（"):
        return "（特徴なし）"
    return "／".join(g.split(" ×")[0] for g in s.split("／")[:2])


def 小さい区画の名前(札: np.ndarray, 割当: np.ndarray, m: dict,
             すでに: dict[int, str]) -> dict[int, str]:
    """**名前のない区画（小さい区画）に、中身から名前を付ける。**

    `盆地ごとの中身_*.csv` は 200曲未満の盆地を行に出さない
    （`手法_SOM_クラスターにラベル.py` の `小さい盆地 = 200`）。
    そのため73区画のうち10区画に名前がなく、地図に「区画42」と出ていた。
    ここで、表と同じやり方（全体より何倍多いジャンルか）で名前を作る。
    曲数が少ないぶん、ジャンルの下限だけ 20曲 → 10曲 にゆるめてある。
    特徴的なジャンルが1つも出ない区画は、いちばん曲数の多いジャンルで呼ぶ。
    """
    G, 名 = m["G"], np.asarray(m["ジャンル名"])
    盆地 = 札[割当]
    全 = np.asarray(G.sum(axis=0)).ravel()
    全体 = 全 / G.shape[0]
    使われている = set(すでに.values())
    出 = {}
    for t in sorted(set(int(x) for x in np.unique(札)) - set(すでに)):
        い = 盆地 == t
        n = int(い.sum())
        if n == 0:
            出[t] = f"区画{t}（曲なし）"
            continue
        g = np.asarray(G[い].sum(axis=0)).ravel()
        倍 = np.where((全 >= 300) & (g >= 10), (g / n) / np.maximum(全体, 1e-12), 0.0)
        候補 = [名[j] for j in np.argsort(-倍) if 倍[j] > 1.3]
        if not 候補:                      # 全体で300曲に満たないジャンルばかりの区画
            候補 = [名[j] for j in np.argsort(-g)[:3] if g[j] > 0]
        な = "／".join(候補[:2])
        if な in 使われている and len(候補) >= 3:   # 他の区画と同じ名前になるのを避ける
            な = "／".join([候補[0], 候補[2]])
        出[t] = な
        使われている.add(な)
    return 出


def 地図を読む() -> dict:
    """ESOM の地図、区画の札、区画の名前、曲 → ます の対応をまとめて返す。"""
    d = np.load(地図もと)
    札 = np.load(盆地もと / "盆地の札_ジャッカード 50-50.npy")
    t = pd.read_csv(盆地もと / "盆地ごとの中身_ジャッカード 50-50.csv")
    t["名前"] = t.apply(短い名, axis=1)
    m = k.材料を作る()
    return {"位置": d["位置"], "数": d["数"], "札": 札, "表": t,
            "U": d["U"],          # ます目ごとの「まわりとの壁の高さ」＝U-Matrix そのもの
            "割当": d["割当"], "組": d["組"], "壁": d["壁"],
            "番号": {s: i for i, s in enumerate(m["ids"])},
            "名前": {**dict(zip(t["盆地"], t["名前"])),
                    **小さい区画の名前(札, d["割当"], m,
                                dict(zip(t["盆地"], t["名前"])))}}


def 隣の表(M: dict) -> list[np.ndarray]:
    """ます i の隣のますの番号の一覧。ならすときに使う。"""
    隣: list[list[int]] = [[] for _ in range(len(M["位置"]))]
    for i, j in M["組"]:
        隣[i].append(j)
        隣[j].append(i)
    return [np.array(x, dtype=int) for x in 隣]


def ならす(値: np.ndarray, 隣: list[np.ndarray], 回: int = 2,
          重み: float = 0.5) -> np.ndarray:
    """**隣りあうますの中だけで**ならす。

    SOM は近います目どうしの関係は正しいので、これは距離の嘘にならない。
    遠います目どうしは決して混ぜない。
    """
    v = 値.astype(float).copy()
    for _ in range(回):
        つぎ = v.copy()
        for i, とな in enumerate(隣):
            if len(とな):
                つぎ[i] = v[i] + 重み * v[とな].mean()
        v = つぎ / (1.0 + 重み)
    return v


def 区画のうすい色(M: dict) -> np.ndarray:
    """区画ごとに、うすい色で塗り分ける。地図のどこを見ているか分かるように。"""
    c = np.full((len(M["位置"]), 4), 1.0)
    rng = np.random.default_rng(k.種)
    順 = rng.permutation(int(M["札"].max()) + 1)
    い = plt.get_cmap("tab20")(順[M["札"]] % 20)
    い[:, 3] = 0.26
    c[M["数"] > 0] = い[M["数"] > 0]
    return c


def 下じき(ax, M: dict, 色: np.ndarray | None = None,
         名前つき: bool = True, 大きさ: float | None = None) -> None:
    """地図のます目を描く。色を渡さなければ、うすい灰色の地形だけ。"""
    P = M["位置"]
    if 色 is None:
        色 = 区画のうすい色(M)
    ax.scatter(P[:, 0], P[:, 1], s=大きさ or ますの大きさ, marker="h",
               c=色, linewidths=0)
    if 名前つき:
        for _, r in M["表"].nlargest(名前をかく, "曲数").iterrows():
            い = M["札"] == r["盆地"]
            if not い.any():
                continue
            c = P[い].mean(axis=0)
            ax.text(c[0], c[1], r["名前"].replace("／", "\n"),
                    ha="center", va="center", fontsize=5.8, color="#222",
                    linespacing=0.95, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white",
                              ec="none", alpha=0.62))
    ax.set_xlim(P[:, 0].min() - 1, P[:, 0].max() + 1)
    ax.set_ylim(P[:, 1].min() - 1, P[:, 1].max() + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def 前と後(M: dict) -> pd.DataFrame:
    """一人・一課題につき1行。はじめの2回とおわりの2回の、曲が入ったますの一覧。

    `話した回数の下限` 回以上話した人だけ。はじめとおわりが重ならないようにするため。
    """
    D = k.参加者の記録()
    T = D.ターン()
    番号, 割当 = M["番号"], M["割当"]
    行 = []
    for (人, 課題), t in T.groupby(["participant_id", "task"]):
        t = t.sort_values("turn")
        if len(t) < 話した回数の下限:
            continue

        def ます(回たち) -> np.ndarray:
            j = [番号[s] for r in 回たち.itertuples() for s in r.songs if s in 番号]
            return 割当[np.array(j, dtype=int)] if j else np.array([], dtype=int)

        前, 後 = ます(t.iloc[:2]), ます(t.iloc[-2:])
        if len(前) == 0 or len(後) == 0:
            continue
        メモリ = t.memory_id.iloc[0] or ""
        行.append({
            "participant_id": 人,
            "課題": "課題1" if 課題 == "task1" else "課題2",
            "メモリ": メモリ,
            "群": "メモリなし" if メモリ == "" else "メモリあり（他人のメモリ）",
            "カフェ": t.cafe1.iloc[0] if 課題 == "task1" else t.cafe2.iloc[0],
            "回数": len(t),
            "前のます": 前, "後のます": 後,
            "前の区画": M["札"][前], "後の区画": M["札"][後],
        })
    return pd.DataFrame(行)


def 主な区画(区画たち: np.ndarray) -> tuple[int, int, bool, pd.Series]:
    """いちばん多く曲が入った区画、その曲数、同点が他にもあるか、内訳。

    同じ数で並んだときは、区画の番号が小さいほうを選ぶ（毎回おなじ答えになるように）。
    **どの図でもこの関数だけを使う。** 選び方が図ごとに違うと、数字が食い違うため。
    """
    v = pd.Series(区画たち).value_counts()
    いち = int(v.max())
    並 = sorted(int(b) for b, n in v.items() if n == いち)
    return 並[0], いち, len(並) > 1, v


def 組み分け(t: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """図と検定で使う組み分け。("主" または "参考", 名前, 表) を返す。

    2026-12-13 作り直し。
    「『メモリあり』を括っても意味がありません。
    　各メモリの、各被験者の動きを追える地図にしてほしいです」。
    **メモリをまとめるのをやめ、メモリごとに分ける。**
    ただし1〜3人しかいないので、メモリごとの検定はできない（`26_` に書く）。
    """
    一 = t[t.課題 == "課題1"]
    二 = t[t.課題 == "課題2"]
    組 = [("主", "課題1　全員", 一)]
    for m in メモリの並び(二):
        組.append(("主", f"課題2　{'メモリなし' if m == '' else m}",
                  二[二.メモリ == m]))
    組.append(("参考", "課題2　メモリをまとめた場合", 二[二.メモリ != ""]))
    for カ in ("A", "B"):
        組.append(("参考", f"課題1　カフェ{カ}", 一[一.カフェ == カ]))
    return 組


def メモリの並び(二: pd.DataFrame) -> list[str]:
    """メモリなしを先頭に、あとは M01、M03、… の順。"""
    あ = sorted(x for x in 二.メモリ.unique() if x)
    return [""] + あ


def 人の色(人たち: list[str]) -> dict[str, tuple]:
    """被験者ごとの色。同じ人は、どの図でも同じ色になる。"""
    c = plt.get_cmap("tab10")
    return {人: c(i % 10) for i, 人 in enumerate(sorted(人たち))}


def ホルム(p: np.ndarray) -> np.ndarray:
    """ホルムの補正。小さい順に n、n-1、… を掛け、単調になるようにそろえる。"""
    p = np.asarray(p, dtype=float)
    n = len(p)
    順 = np.argsort(p)
    出 = np.empty(n)
    これまで = 0.0
    for i, j in enumerate(順):
        これまで = max(これまで, min(1.0, p[j] * (n - i)))
        出[j] = これまで
    return 出
