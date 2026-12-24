"""U-Matrix を**地形として**描くための部品。地形＋ヒートマップ＋区画の境。

「せっかくUMATで地図を作ったのに、その良さを活かしきれていません。
　UMATとヒートマップを組み合わせるのはどうでしょうか？」。

**これまで、U-Matrix のいちばん大事な中身を描いていませんでした。**
U-Matrix の `U` は、ます目ごとの「まわりとの壁の高さ」です（4,100の値、0.016〜1.80）。
高いところは尾根＝ジャンルの境目、低いところは盆地＝似た曲の集まり。
**この地形こそが U-Matrix であって、区画（盆地）はそれを線で区切っただけのもの**でした。
いままでの図は区画しか使っておらず、地形を灰色一色でつぶしていました。

ここで重ねるのは3つ。

  1 **地形**　　ます目を、壁の高さで灰色に塗る。濃い＝尾根（境目）、うすい＝盆地
  2 **ヒートマップ**　その曲たちがどこに落ちたかを、暖色の濃さで重ねる
  3 **区画の境**　隣りあうますの区画がちがうところに、細い線を引く（2,089か所）

**ヒートマップはならしてある。** 10曲を4,100ますに置くと点が散るだけなので、
`Uマトリクス_下じき.ならす()` で**隣りあうますの中だけ**平均する。
SOM は近います目どうしの関係は正しいので、これは距離の嘘にならない。
遠います目どうしは決して混ぜない。

**それでも距離は測らない。** 地形は「どこに壁があるか」を見せるためのもので、
ヒートマップの山と山の間を測ったり、重心を取ったりはしない。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

import Uマトリクス_下じき as U

地形の色 = plt.get_cmap("Greys")
熱の色 = plt.get_cmap("YlOrRd")
差の色 = plt.get_cmap("RdBu_r")
境の色 = "#5a5a5a"


def ますの大きさ(幅: float) -> float:
    """枚の横はば（インチ）から、六角のます目の大きさを決める。地図は横83ます分。"""
    return (幅 * 72 / 83) ** 2 * 1.15


def 地形(ax, M: dict, 大きさ: float, 濃さ: float = 0.62) -> None:
    """**U-Matrix そのもの。** ます目を、まわりとの壁の高さで灰色に塗る。

    濃い＝尾根（ジャンルの境目）、白い＝盆地（似た曲の集まり）。
    壁の低いところを白く抜いて、**尾根だけが網の目のように見える**ようにしてある。
    こうしないと地形が重たくなり、上に重ねる熱が負ける。
    """
    P, u = M["位置"], M["U"]
    下, 上 = np.percentile(u, [2, 98])
    n = np.clip((u - 下) / max(上 - 下, 1e-9), 0, 1)
    c = 地形の色(0.10 + 濃さ * n)
    c[:, 3] = n ** 1.5 * 0.88
    ax.scatter(P[:, 0], P[:, 1], s=大きさ, marker="h", c=c, linewidths=0,
               zorder=1)
    ax.set_xlim(P[:, 0].min() - 1, P[:, 0].max() + 1)
    ax.set_ylim(P[:, 1].min() - 1, P[:, 1].max() + 1)
    ax.set_aspect("equal")
    ax.axis("off")


def 区画の境(ax, M: dict, 太さ: float = 0.45, 濃さ: float = 0.55) -> None:
    """隣りあうますの区画がちがうところに、細い線を引く（2,089か所）。

    地形のどこが「名前の付いた区画」の切れ目になっているかが見える。
    """
    P, 札, 組 = M["位置"], M["札"], M["組"]
    い = 札[組[:, 0]] != 札[組[:, 1]]
    a, b = P[組[い, 0]], P[組[い, 1]]
    中 = (a + b) / 2
    d = b - a
    な = np.linalg.norm(d, axis=1, keepdims=True)
    垂 = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(な, 1e-9) / np.sqrt(3)
    線 = np.stack([中 - 垂 / 2, 中 + 垂 / 2], axis=1)
    ax.add_collection(LineCollection(線, colors=境の色, linewidths=太さ,
                                     alpha=濃さ, zorder=3))


def 区画をふちどる(ax, M: dict, b: int, 色: str = "#111",
            太さ: float = 2.2) -> None:
    """ひとつの区画だけを、太い線で囲む。地図のどこを見ればいいかを示すため。"""
    P, 札, 組 = M["位置"], M["札"], M["組"]
    い = (札[組[:, 0]] == b) ^ (札[組[:, 1]] == b)
    if not い.any():
        return
    a, c = P[組[い, 0]], P[組[い, 1]]
    中 = (a + c) / 2
    d = c - a
    な = np.linalg.norm(d, axis=1, keepdims=True)
    垂 = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(な, 1e-9) / np.sqrt(3)
    線 = np.stack([中 - 垂 / 2, 中 + 垂 / 2], axis=1)
    ax.add_collection(LineCollection(線, colors=色, linewidths=太さ,
                                     zorder=8, capstyle="round"))


def 曲をならす(ます: np.ndarray, M: dict, 隣: list[np.ndarray],
            回: int = 3) -> np.ndarray:
    """曲が落ちたます目を数え、隣りあうますの中だけでならす。"""
    v = np.zeros(len(M["位置"]))
    if len(ます):
        い, n = np.unique(ます, return_counts=True)
        v[い] = n
    return U.ならす(v, 隣, 回=回)


def 熱(ax, M: dict, 値: np.ndarray, 上限: float, 大きさ: float,
      色 = None, 下限の割合: float = 0.02) -> None:
    """曲の密度を、暖色のヒートマップで地形の上に重ねる。

    うすいところは透かして、下の地形が見えるようにする。
    """
    P = M["位置"]
    n = np.clip(値 / max(上限, 1e-12), 0, 1)
    c = (色 or 熱の色)(0.15 + 0.85 * n)
    c[:, 3] = np.where(n < 下限の割合, 0.0, np.clip(n ** 0.42, 0, 1) * 0.98)
    ax.scatter(P[:, 0], P[:, 1], s=大きさ, marker="h", c=c, linewidths=0,
               zorder=2)


def 差の熱(ax, M: dict, 値: np.ndarray, はば: float, 大きさ: float) -> None:
    """「おわり − はじめ」を、赤青で地形の上に重ねる。0のところは透かす。"""
    P = M["位置"]
    n = np.clip(値 / max(はば, 1e-12), -1, 1)
    c = 差の色(0.5 + 0.5 * n)
    c[:, 3] = np.clip(np.abs(n) ** 0.42, 0, 1) * 0.98
    ax.scatter(P[:, 0], P[:, 1], s=大きさ, marker="h", c=c, linewidths=0,
               zorder=2)


def 区画ごとの曲数(区画たち: np.ndarray, M: dict,
              人数: int = 1) -> dict[int, float]:
    """区画ごとの、一人あたりの曲数。"""
    if not len(区画たち):
        return {}
    b, n = np.unique(区画たち, return_counts=True)
    return {int(x): float(c) / max(人数, 1) for x, c in zip(b, n)}


def 区画のぬり(曲数: dict[int, float], M: dict, 上限: float,
          下限の割合: float = 0.0) -> np.ndarray:
    """区画を、曲数の濃さで塗る色。曲のない区画は透かして、地形を見せる。

    **小さい地図では、ます目ごとのヒートマップは点になって読めない**
    （10曲を4,100ますに置くため）。だから小さい地図は区画の単位で塗る。
    大きい地図は `熱()` でます目ごとに描く。
    """
    色 = np.zeros((len(M["位置"]), 4))
    for b, n in 曲数.items():
        if n < 上限 * 下限の割合:   # 人数の多い組だと地図ぜんぶが薄く染まるので、下を切る
            continue
        い = M["札"] == b
        v = min(float(n), 上限) / max(上限, 1e-9)
        色[い] = 熱の色(0.18 + 0.80 * v)
        色[い, 3] = 0.52 + 0.35 * v
    return 色


def 区画の差ぬり(前: dict[int, float], 後: dict[int, float], M: dict,
            はば: float, 下限の割合: float = 0.0) -> np.ndarray:
    """区画ごとの「おわり − はじめ」を、赤（増えた）と青（減った）で塗る。"""
    色 = np.zeros((len(M["位置"]), 4))
    区 = set(前) | set(後)
    for b in 区:
        d = 後.get(b, 0.0) - 前.get(b, 0.0)
        if abs(d) <= はば * 下限の割合:
            continue
        v = max(-1.0, min(1.0, d / max(はば, 1e-9)))
        い = M["札"] == b
        色[い] = 差の色(0.5 + 0.5 * v)
        色[い, 3] = 0.42 + 0.50 * abs(v)
    return 色


def 差の説明(fig, x: float, y: float, はば: float, 高さ: float, 幅値: float,
          題: str = "おわり − はじめ") -> None:
    """増減の色が何を表すかの、小さな帯。"""
    ax = fig.add_axes([x, y, はば, 高さ])
    g = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(差の色(g), aspect="auto")
    ax.set_xticks([0, 128, 255])
    ax.set_xticklabels([f"減った（−{幅値:.1f}）", "0", f"増えた（+{幅値:.1f}）"],
                       fontsize=7.6)
    ax.set_yticks([])
    ax.set_title(題, fontsize=8.0, pad=3)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def 名前をかく(ax, M: dict, 何個: int = 12, 大きさ: float = 5.8) -> None:
    """曲数の多い区画に名前を書く。白い下じきを敷いて、地形の上でも読めるように。"""
    for _, r in M["表"].nlargest(何個, "曲数").iterrows():
        い = M["札"] == r["盆地"]
        if not い.any():
            continue
        c = M["位置"][い].mean(axis=0)
        ax.text(c[0], c[1], r["名前"].replace("／", "\n"), ha="center",
                va="center", fontsize=大きさ, color="#111", linespacing=0.95,
                zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                          alpha=0.70))


def 短い名(名前: str) -> str:
    """区画の名前を短くする（「folk／indie folk」→「folk」）。札だけの区画はそのまま。"""
    return 名前.split("／")[0] if "／" in 名前 else 名前


def 区画の中心(M: dict, b: int) -> np.ndarray | None:
    """その区画のます目の、まんなかの位置。"""
    い = M["札"] == b
    return M["位置"][い].mean(axis=0) if い.any() else None


def 名と数をかく(ax, M: dict, 値: dict[int, float], 何個: int = 3,
          大きさ: float = 6.3, 書き方: str = "％",
          色: str = "#111", 近さ: float = 11.0) -> None:
    """**曲の多い区画に「ジャンル名と数」を直接書く。**

    地図の濃さだけでは「どの区画が何のジャンルで、どれくらいか」が読めない。
    ラベルを図の中に置けば、凡例や読み方の地図を往復せずに済む。

    値    区画の番号 → 一人あたりの曲数（はじめ／おわり）、または その差
    書き方 "％"＝10曲のうち何％か（一人あたりの曲数×10）、"差"＝増減を±つきで
    近さ  これより近いラベルは重なるので書かない（地図の座標で）
    """
    並 = sorted(値.items(), key=lambda x: -abs(x[1]))
    置いた: list[np.ndarray] = []
    書いた = 0
    for b, v in 並:
        if 書いた >= 何個 or v == 0:
            break
        c = 区画の中心(M, int(b))
        if c is None:
            continue
        if any(float(np.hypot(*(c - q))) < 近さ for q in 置いた):
            continue
        # はしの区画だと、ラベルが地図からはみ出して隣の枚に重なる。中へ寄せる。
        x0, y0 = M["位置"].min(axis=0)
        x1, y1 = M["位置"].max(axis=0)
        c = c.copy()
        c[0] = min(max(c[0], x0 + (x1 - x0) * 0.105), x1 - (x1 - x0) * 0.105)
        c[1] = min(max(c[1], y0 + (y1 - y0) * 0.115), y1 - (y1 - y0) * 0.115)
        な = 短い名(M["名前"].get(int(b), f"区画{int(b)}"))
        if 書き方 == "差":
            文 = f"{な}\n{v * 10:+.0f}％"
            いろ = "#8b1a1a" if v > 0 else "#14457a"
        else:
            文 = f"{な}\n{v * 10:.0f}％"
            いろ = 色
        ax.text(c[0], c[1], 文, ha="center", va="center", fontsize=大きさ,
                color=いろ, linespacing=0.92, zorder=11, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none",
                          alpha=0.78))
        置いた.append(c)
        書いた += 1


def 区画の差(前: dict[int, float], 後: dict[int, float]) -> dict[int, float]:
    """区画ごとの「おわり − はじめ」。"""
    return {b: 後.get(b, 0.0) - 前.get(b, 0.0)
            for b in set(前) | set(後)
            if 後.get(b, 0.0) != 前.get(b, 0.0)}


def 覆った区画(ま: np.ndarray) -> set[int]:
    """その曲たちが入った区画の集まり。"""
    return {int(b) for b in ま}


def 覆った広さ(ま: np.ndarray, M: dict) -> float:
    """**覆った区画ぜんぶの広さを足すと、地図の何％か。**

    「いくつの区画に散ったか」だけだと、小さな区画も大きな区画も1と数えてしまう。
    広さで測れば、**どれくらいのジャンルの幅をカバーしたか**が出る。
    """
    大 = pd.Series(M["札"]).value_counts()
    return sum(int(大.get(b, 0)) for b in 覆った区画(ま)) / len(M["札"]) * 100


def 地形の説明(fig, x: float, y: float, はば: float, 高さ: float) -> None:
    """地形の灰色が何を表すかの、小さな帯。"""
    ax = fig.add_axes([x, y, はば, 高さ])
    g = np.linspace(0, 1, 256).reshape(1, -1)
    c = 地形の色(0.10 + 0.62 * g)
    c[..., 3] = g ** 1.5 * 0.88
    ax.imshow(c, aspect="auto")
    ax.set_xticks([0, 255])
    ax.set_xticklabels(["盆地（白く抜けている）", "尾根（ジャンルの境目）"],
                       fontsize=7.6)
    ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def 熱の説明(fig, x: float, y: float, はば: float, 高さ: float, 上限: float,
          題: str = "曲の多さ（ならしたあと）") -> None:
    """ヒートマップの色が何を表すかの、小さな帯。"""
    ax = fig.add_axes([x, y, はば, 高さ])
    g = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(熱の色(0.15 + 0.85 * g), aspect="auto")
    ax.set_xticks([0, 255])
    ax.set_xticklabels(["少ない", f"多い（{上限:.1f}）"], fontsize=7.6)
    ax.set_yticks([])
    ax.set_title(題, fontsize=8.0, pad=3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
