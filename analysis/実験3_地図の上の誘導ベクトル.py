"""実験3の5曲を全曲の地図の上に置き、メモリごとの「誘導ベクトル」を実験1・2と同じ形で描く。2026-12-17 作成。

**実験1の図を作った道具（`探索_課題2_地図の上の誘導ベクトル`）を、中身を変えずに動かす。**
実験2の図（`実験2_実験1と同じ図.py`）と同じやり方で、題の文字だけを置き換え、図の下に赤い字で「どのデータか」を1行足す。
だから、地図・矢印・色・合成・誘導ベクトルの出し方は実験1・2の図と同じになる。

実験1・2との違い（読み替え）
- 「一人」→「1回」。実験3は人がいない。1回＝AI に頼みを1つ渡し、5曲を見せた1回
- 着地点＝その回に見せた5曲の重心（実験1・2は、課題2で見せた曲ぜんぶの重心）
- メモリなし＝M08 の組で流したメモリなしの400回。8つのメモリはどれも、同じ言い方・同じ種のこの回と組になっている
  （`なしの確かめ` の20回は、流し直しで同じ答えが出るかの確かめなので入れない）
- 「カフェ」は、はっきりした頼みの中にだけある（曖昧な頼みはカフェの名を言わない）。
  そこで図は (1) 曖昧（200回） (2) はっきり・カフェA（100回） (3) はっきり・カフェB（100回） の3つに分ける

出す図
1. `図_曖昧_メモリごと_地図の上[_誘導つき].png`・`図_はっきり_カフェA_…`・`図_はっきり_カフェB_…`
   ＝実験1の「図_カフェA_メモリごと_地図の上」と同じ9枚組
2. `図_誘導ベクトル_曖昧とはっきり.png`＝実験1の「図_誘導ベクトル_地図の上」と同じ形。左＝曖昧、右＝はっきり（カフェA・B を合わせた200回）
3. `図_誘導ベクトル_はっきり_カフェ別.png`＝同じ形。左＝はっきり・カフェA、右＝はっきり・カフェB（実験1・2の図と同じ分け方）
4. `図_言い方ごとの誘導_曖昧.png`・`図_言い方ごとの誘導_はっきり.png`（新しい図）＝全曲の地図の全体の上に、メモリなし＋8つのメモリの9枚組。
   AI が見せた1曲1曲、言い方10個ごとの着地点、誘導ベクトル、M08 の向き（灰色の点線）。右上に矢印のあたりの拡大
5. `図_実験1・2と並べる.png`（新しい図）＝メモリなし＋8つのメモリ。実験1の人・実験2の人・実験3の回（はっきり・曖昧）の誘導ベクトルを、
   どの枠も同じ全曲の地図の上に、それぞれのメモリなしの着地点から描く。実験3は写真がないのでカフェで分けない
6. `図_実験3_メモリごとの誘導_曖昧とはっきり.png`（新しい図）＝実験3の8つのメモリの誘導ベクトルを、曖昧・はっきりの2枚の地図にまとめる
   （×＝実験3のメモリなしの着地点、●＝そのメモリの着地点、色つきの矢印＝×から●へ）

読むのは数だけの表（曲 ID の列）、PCA の地図、実験1の誘導ベクトルの表だけ。AI の文・検索の言葉・メモリの文は読まない。
「動いた」と言うための物差しは置かない。数と図だけを出す。

使い方（分析の道具のフォルダで）:
    uv run python 実験3_地図の上の誘導ベクトル.py [--出力 <フォルダ>]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import 手法_共通 as k  # noqa: E402
import 実験1_一人ずつPCAに描く as P  # noqa: E402
import 実験2_実験1と同じ図 as 実験2の道具  # noqa: E402
import 実験3_5曲の動き as 五曲  # noqa: E402
import 探索_課題2_地図の上の誘導ベクトル as 誘  # noqa: E402

logger = logging.getLogger(__name__)
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

出し先の決まり = k.HERE.parent / "実験3_本分析_2026-12-17以降" / "地図の上の誘導ベクトル"
メモリの順 = 五曲.メモリの順
実験1の誘導 = k.HERE / "結果" / "探索_課題2のベクトル" / "誘導ベクトル.csv"
実験1の合成 = k.HERE / "結果" / "探索_課題2のベクトル" / "課題2の合成_カフェごと_地図のナマの単位.csv"
実験2の誘導 = (k.HERE.parent / "実験2_本分析_2026-12-14以降" / "実験1と同じ形式の図"
            / "5_課題2_誘導ベクトル" / "誘導ベクトル.csv")
曖昧の色 = "#7b3fa0"


# ───────────────────────── 表を作る ─────────────────────────

def 回ごとの着地点(B: dict) -> pd.DataFrame:
    """1回ずつ、見せた5曲の重心（地図のナマの単位）。"""
    五曲.指紋を確かめる(五曲.表_M08の組, 五曲.指紋_M08の組)
    五曲.指紋を確かめる(五曲.表_7つ, 五曲.指紋_7つ)
    Y, 番号, 重心 = B["Y"], B["番号"], B["重心"]
    行, 外 = [], 0
    for 組名, 表 in (("M08の組", 五曲.表_M08の組), ("7つ", 五曲.表_7つ)):
        for r in pd.read_csv(表, dtype=str).itertuples():
            ids = r.曲ID.split("|")
            j = [番号[s] for s in ids if s in 番号]
            外 += len(ids) - len(j)
            c = Y[j].mean(axis=0)
            v = c - 重心
            行.append({"participant_id": f"{組名}-{r.番号}", "群": "メモリなし" if r.条件 == "なし" else r.条件,
                       "頼み": r.頼みの種類, "言い方": r.言い方, "種": int(r.種),
                       "カフェ": r.カフェ, "曲数": len(j), "曲の番号": j,
                       "着地x": float(c[0]), "着地y": float(c[1]),
                       "x": float(v[0]), "y": float(v[1]),
                       "長さ": float(np.hypot(*v)),
                       "角度": float(np.degrees(np.arctan2(v[1], v[0])))})
    t = pd.DataFrame(行)
    if 外:
        raise ValueError(f"地図にない曲が {外} 曲ありました")
    if (t.groupby(["頼み", "群"]).size() != 200).any():
        raise ValueError("どのメモリも、曖昧・はっきり 200回ずつのはずです")
    return t


def 区分を付ける(t: pd.DataFrame, 区分: str) -> pd.DataFrame:
    """実験1の道具が読む列「課題2のカフェ」に、図を分ける印を入れる。"""
    if 区分 == "曖昧":
        q = t[t.頼み == "曖昧"].assign(課題2のカフェ="曖")
    elif 区分 == "曖昧とはっきり":     # 実験1の道具の A の枠に曖昧、B の枠にはっきりを入れる
        q = t.assign(課題2のカフェ=np.where(t.頼み == "曖昧", "A", "B"))
    else:                             # はっきり・カフェ別
        q = t[t.頼み == "はっきり"].assign(課題2のカフェ=lambda d: d.カフェ)
    return q.copy()


def 言い方ごとの誘導(t: pd.DataFrame) -> pd.DataFrame:
    """言い方ごとに、（そのメモリの20回の着地点の平均）−（同じ言い方のメモリなしの20回の平均）。"""
    平 = t.groupby(["頼み", "言い方", "群"])[["着地x", "着地y"]].mean()
    行 = []
    for (頼, 言), q in 平.groupby(level=[0, 1]):
        な = q.loc[(頼, 言, "メモリなし")]
        for 名 in メモリの順:
            m = q.loc[(頼, 言, 名)]
            行.append({"頼み": 頼, "言い方": 言, "メモリ": 名,
                       "誘導x": m.着地x - な.着地x, "誘導y": m.着地y - な.着地y})
    return pd.DataFrame(行)


def 角度の差(a: float, b: float) -> float:
    """a から b への角度の差（−180〜+180°）。"""
    return float((b - a + 180) % 360 - 180)


def 誘導のまとめ(t: pd.DataFrame, 言: pd.DataFrame) -> pd.DataFrame:
    """区分ごと・メモリごとの誘導ベクトルと、M08 との向きの比べ。"""
    区分たち = {"曖昧": t.頼み == "曖昧", "はっきり": t.頼み == "はっきり",
              "はっきり・カフェA": (t.頼み == "はっきり") & (t.カフェ == "A"),
              "はっきり・カフェB": (t.頼み == "はっきり") & (t.カフェ == "B")}
    行 = []
    for 区, 印 in 区分たち.items():
        q = t[印]
        な = q[q.群 == "メモリなし"][["着地x", "着地y"]].mean()
        頼 = "曖昧" if 区 == "曖昧" else "はっきり"
        for 名 in メモリの順:
            m = q[q.群 == 名][["着地x", "着地y"]].mean()
            x, y = m.着地x - な.着地x, m.着地y - な.着地y
            r = {"区分": 区, "メモリ": 名, "回数": int((q.群 == 名).sum()),
                 "もとx": な.着地x, "もとy": な.着地y, "先x": m.着地x, "先y": m.着地y,
                 "誘導x": x, "誘導y": y, "誘導の長さ": float(np.hypot(x, y)),
                 "誘導の角度": float(np.degrees(np.arctan2(y, x)))}
            if 区 in ("曖昧", "はっきり"):
                d = 言[(言.頼み == 頼) & (言.メモリ == 名)]
                r["第1軸がプラスの言い方"] = f"{int((d.誘導x > 0).sum())}/{len(d)}"
                r["第2軸がプラスの言い方"] = f"{int((d.誘導y > 0).sum())}/{len(d)}"
            行.append(r)
    y = pd.DataFrame(行)
    基 = y[y.メモリ == "M08"].set_index("区分")
    y["M08との角度の差"] = [角度の差(基.loc[r.区分, "誘導の角度"], r.誘導の角度) for r in y.itertuples()]
    y["M08との向きの近さ"] = [  # 2つの矢印の向きの cos（+1＝同じ向き、0＝直角、−1＝逆向き）
        float((r.誘導x * 基.loc[r.区分, "誘導x"] + r.誘導y * 基.loc[r.区分, "誘導y"])
              / (r.誘導の長さ * 基.loc[r.区分, "誘導の長さ"])) for r in y.itertuples()]
    return y


# ───────────────────────── 実験1の道具で描く ─────────────────────────

def 実験1の道具で描く(t: pd.DataFrame, B: dict, 先: Path) -> None:
    誘.出し先 = 先
    誘.カフェ色["曖"] = 曖昧の色
    共通 = {"一人ずつ（その人に提示された曲ぜんぶの重心へ）": "1回ずつ（その回に見せた5曲の重心へ）",
          "（課題2もメモリなし）": "", "人）": "回）",
          "同じカフェのメモリなしの合成": "メモリなしの合成。どのメモリも同じ言い方・同じ種のメモリなしの回と組",
          "⚠ 1つのメモリは1〜3人。弱い根拠です":
              "実験3：人ではなく AI だけで流した回。1つのメモリは曖昧200回・はっきり200回（言い方10 × 種20）"}
    もとの文字 = matplotlib.axes.Axes.text

    def 文字(self, x, y, s, *a, **kw):
        return もとの文字(self, x, y, s.replace("人）", "回）"), *a, **kw)

    図たち = [  # (区分, 図の名の置き換え, 題の置き換え, 赤い1行)
        ("曖昧", {"図_カフェ曖_": "図_曖昧_"},
         {"課題2でカフェ曖を見せられた人": "曖昧な頼み（カフェの名を言わない）"},
         "【実験3】曖昧な頼み 200回ずつ。メモリなし＝M08 の組で流したメモリなしの回。各メモリの回は、同じ言い方・同じ種のメモリなしの回と組"),
        ("はっきり", {"図_カフェA_": "図_はっきり_カフェA_", "図_カフェB_": "図_はっきり_カフェB_"},
         {"課題2でカフェAを見せられた人": "はっきりした頼み・カフェA", "課題2でカフェBを見せられた人": "はっきりした頼み・カフェB"},
         "【実験3】はっきりした頼み 各カフェ100回ずつ。メモリなし＝M08 の組で流したメモリなしの回。各メモリの回は、同じ言い方・同じ種のメモリなしの回と組"),
    ]
    for 区, 名の置換, 題の置換, 一行 in 図たち:
        q = 区分を付ける(t, 区)
        戻す = 実験2の道具.包む({**題の置換, **共通}, 一行)
        try:
            for カ in sorted(q.課題2のカフェ.unique()):
                for つき in (False, True):
                    誘.九枚(q, B, カ, 誘導つき=つき)
        finally:
            戻す()
            plt.close("all")
        for p in 先.glob("図_カフェ*_メモリごと_地図の上*.png"):
            n = p.name
            for a, b in 名の置換.items():
                n = n.replace(a, b)
            p.rename(先 / n)

    for 区, 題の置換, 名, 一行 in [
        ("曖昧とはっきり",
         {"課題2でカフェAを見せられた人": "曖昧な頼み", "課題2でカフェBを見せられた人": "はっきりした頼み（カフェA・B）",
          "カフェA・拡大": "曖昧・拡大", "カフェB・拡大": "はっきり・拡大"},
         "図_誘導ベクトル_曖昧とはっきり.png",
         "【実験3】左＝曖昧な頼み 200回、右＝はっきりした頼み 200回（カフェA・B 100回ずつ）。メモリなし＝M08 の組のメモリなしの回"),
        ("はっきり・カフェ別",
         {"課題2でカフェAを見せられた人": "はっきりした頼み・カフェA", "課題2でカフェBを見せられた人": "はっきりした頼み・カフェB",
          "カフェA・拡大": "はっきり・カフェA・拡大", "カフェB・拡大": "はっきり・カフェB・拡大"},
         "図_誘導ベクトル_はっきり_カフェ別.png",
         "【実験3】はっきりした頼みだけ、カフェ別に100回ずつ（実験1・2の図と同じ分け方）。メモリなし＝M08 の組のメモリなしの回"),
    ]:
        q = 区分を付ける(t, 区)
        y = 誘.誘導(q, B)
        戻す = 実験2の道具.包む({**題の置換, **共通}, 一行)
        matplotlib.axes.Axes.text = 文字
        try:
            誘.図3(y, q, B)
        finally:
            matplotlib.axes.Axes.text = もとの文字
            戻す()
            plt.close("all")
        (先 / "図_誘導ベクトル_地図の上.png").rename(先 / 名)


# ───────────────────────── 新しい図 ─────────────────────────

def 図_言い方ごと(t: pd.DataFrame, 言: pd.DataFrame, ま: pd.DataFrame, B: dict, 先: Path) -> None:
    """言い方ごとの誘導ベクトルを、全曲の地図の全体の上に描く。頼みごとに1枚（9枚組：メモリなし＋8つのメモリ）。

    どの枠も、点はすべて地図の上の本当の位置に置く。
    - 小さな点＝AI が見せた1曲1曲（その頼み・そのメモリの200回 × 5曲＝1,000曲。同じ曲が何度も出れば重なる）
    - 番号つきの点＝言い方ごとの着地点（その言い方の20回の着地点の平均）
    - メモリの枠の細い灰色の線＝同じ言い方のメモリなしの着地点から、そのメモリの着地点へ（言い方ごとの誘導）
    - ●＝メモリなしの着地点（200回の平均）、太い矢印＝その平均どうしの差（誘導ベクトル。緑）、灰色の点線＝M08 の誘導ベクトル
    - それぞれの右隣＝矢印のあたりの拡大（地図の上の曲を隠さないよう、枠の外に置く）
    """
    Y, 重心 = B["Y"], B["重心"]
    言の着 = t.groupby(["頼み", "群", "言い方"])[["着地x", "着地y"]].mean().reset_index()
    for 頼 in ["曖昧", "はっきり"]:
        c = 曖昧の色 if 頼 == "曖昧" else "#d62728"
        基 = ま[(ま.区分 == 頼) & (ま.メモリ == "M08")].iloc[0]
        な = t[(t.群 == "メモリなし") & (t.頼み == 頼)][["着地x", "着地y"]].mean()
        な言 = 言の着[(言の着.頼み == 頼) & (言の着.群 == "メモリなし")].set_index("言い方")
        # 拡大の範囲：この頼みの、言い方ごとの着地点がすべて入る正方形（9枚で同じ）
        q = 言の着[言の着.頼み == 頼]
        X, Yy = np.r_[q.着地x, な.着地x], np.r_[q.着地y, な.着地y]
        半 = max(X.max() - X.min(), Yy.max() - Yy.min()) / 2 + 0.12
        cx, cy = (X.max() + X.min()) / 2, (Yy.max() + Yy.min()) / 2
        fig, 軸 = plt.subplots(3, 6, figsize=(29, 16.2))
        for i, 名 in enumerate(["メモリなし"] + メモリの順):
            ax, 拡 = 軸[i // 3, (i % 3) * 2], 軸[i // 3, (i % 3) * 2 + 1]
            回 = t[(t.群 == 名) & (t.頼み == 頼)]
            番, 度 = np.unique(np.concatenate(回.曲の番号.to_numpy()), return_counts=True)
            曲 = Y[番]   # 違う曲ごとに1点。度＝その曲を見せた回数
            着 = 言の着[(言の着.頼み == 頼) & (言の着.群 == 名)].set_index("言い方")
            r = None if 名 == "メモリなし" else ま[(ま.区分 == 頼) & (ま.メモリ == 名)].iloc[0]
            for a, 小 in ((ax, False), (拡, True)):
                P.下じき(a, B)
                a.scatter(曲[:, 0], 曲[:, 1], s=(5 if 小 else 7) * np.sqrt(度), color=c, alpha=0.4,
                          edgecolors="none", zorder=3)
                a.plot(*重心, marker="+", color="black", ms=9 if 小 else 12, mew=2.0, zorder=9)
                if r is None:
                    a.annotate("", xy=(な.着地x, な.着地y), xytext=tuple(重心), zorder=8,
                               arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0 if 小 else 2.6,
                                               shrinkA=0, shrinkB=0))
                else:
                    a.annotate("", xy=(な.着地x, な.着地y), xytext=tuple(重心), zorder=4,
                               arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.6, ls=(0, (4, 2)),
                                               alpha=0.7, shrinkA=0, shrinkB=0))
                    for 言い方, v in 着.iterrows():
                        o = な言.loc[言い方]
                        a.plot([o.着地x, v.着地x], [o.着地y, v.着地y], color="#666", lw=0.8, alpha=0.8, zorder=5)
                    if 名 != "M08":
                        a.annotate("", xy=(な.着地x + 基.誘導x, な.着地y + 基.誘導y), xytext=(な.着地x, な.着地y),
                                   zorder=8, arrowprops=dict(arrowstyle="-|>", color="#777", lw=1.8,
                                                             ls=(0, (2, 1.5)), shrinkA=0, shrinkB=0))
                    a.annotate("", xy=(r.先x, r.先y), xytext=(な.着地x, な.着地y), zorder=9,
                               arrowprops=dict(arrowstyle="-|>", color="#00a07a", lw=2.6 if 小 else 3.0,
                                               shrinkA=0, shrinkB=0))
                a.scatter(着.着地x, 着.着地y, s=22 if 小 else 26, color=c, edgecolors="black",
                          linewidths=0.6, zorder=7)
                if 小:
                    for 言い方, v in 着.iterrows():
                        a.text(v.着地x, v.着地y, " " + 言い方[1:], fontsize=6.3, color="#222", zorder=8)
                a.plot(な.着地x, な.着地y, marker="o", ms=7 if 小 else 9, color="black", mec="white", mew=1.2, zorder=10)
            拡.set_xlim(cx - 半, cx + 半)
            拡.set_ylim(cy - 半, cy + 半)
            拡.set_xlabel("第1軸（拡大）", fontsize=8)
            拡.set_ylabel("")
            拡.tick_params(labelsize=7)
            拡.set_title(f"{名}・拡大", fontsize=10.5)
            ax.tick_params(labelsize=7)
            ax.set_xlabel("第1軸　暗い・落ち着く ← → 明るい・踊れる", fontsize=8)
            ax.set_ylabel("第2軸　遅い・穏やか ← → 速い", fontsize=8)
            for a in (ax, 拡):
                for も in a.texts:
                    も.set_clip_on(True)
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((cx - 半, cy - 半), 2 * 半, 2 * 半, fill=False, ec="#333", lw=1.0, zorder=11))
            if r is None:
                言葉 = [f"見せた曲 {度.sum()}曲（{len(回)}回 × 5曲）、違う曲 {len(番)}曲",
                      f"着地点 ({な.着地x:+.2f}, {な.着地y:+.2f})", "黒い矢印＝全曲の重心から"]
            else:
                言葉 = [f"見せた曲 {度.sum()}曲（{len(回)}回 × 5曲）、違う曲 {len(番)}曲",
                      f"誘導　長さ {r.誘導の長さ:.2f}／{r.誘導の角度:+.0f}°",
                      f"第1軸＋ {r.第1軸がプラスの言い方}・第2軸＋ {r.第2軸がプラスの言い方}（言い方）"]
                if 名 != "M08":
                    言葉.append(f"M08 との角度の差 {r.M08との角度の差:+.0f}°")
            ax.text(0.02, 0.98, "\n".join(言葉), transform=ax.transAxes, fontsize=8, va="top", zorder=12,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.93))
            ax.set_title(f"{名}（{len(回)}回）", fontsize=12.5,
                         fontweight="bold" if 名 in ("M08", "メモリなし") else "normal")
        説明 = "曖昧な頼み（カフェの名を言わない）" if 頼 == "曖昧" else "はっきりした頼み（カフェA・B を合わせた）"
        fig.suptitle(f"言い方ごとの誘導ベクトル　— {説明}。全曲の地図の上。＋が全109,269曲の重心\n"
                     "小さな点＝AI が見せた1曲1曲（同じ曲は1つの点。何度も見せた曲ほど大きい）、番号つきの点＝言い方ごとの着地点（20回の平均。数字は言い方の番号）、"
                     "●＝メモリなしの着地点（200回の平均）\n"
                     "細い灰色の線＝同じ言い方のメモリなしの着地点から、そのメモリの着地点へ、"
                     "緑の矢印＝誘導ベクトル、灰色の点線＝M08 の誘導ベクトル、破線＝全曲の重心からメモリなしの着地点へ\n"
                     "それぞれの右隣＝四角で囲んだところの拡大（9つで同じ範囲）", fontsize=13)
        fig.text(0.5, 0.004, f"【実験3】AI だけで流した回。{説明}。各メモリの回は、同じ言い方・同じ種のメモリなしの回と組",
                 ha="center", va="bottom", fontsize=11, color="#b00020",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#e0a0a0"))
        fig.subplots_adjust(top=0.875, bottom=0.05, left=0.03, right=0.995, hspace=0.2, wspace=0.16)
        fig.savefig(先 / f"図_言い方ごとの誘導_{頼}.png", dpi=112)
        plt.close(fig)


def 実験1と2の誘導() -> pd.DataFrame:
    """実験1（人）・実験2（人、M08）の誘導ベクトル。保存してある表から読むだけ。"""
    a = pd.read_csv(実験1の誘導, encoding="utf-8-sig").assign(実験="実験1")
    b = pd.read_csv(実験2の誘導, encoding="utf-8-sig").assign(実験="実験2", メモリ="M08")  # 実験2の表の M05 は M08
    c = pd.concat([a, b], ignore_index=True)
    return c[["実験", "カフェ", "メモリ", "人数", "誘導x", "誘導y", "誘導の長さ", "誘導の角度"]]


def 実験1のメモリなし() -> pd.DataFrame:
    """実験1のメモリなしの人の着地点（課題2、カフェごと）。実験2の図のメモリなしも、この同じ26人。"""
    m = pd.read_csv(実験1の合成, encoding="utf-8-sig")
    return m[m.群 == "メモリなし"][["カフェ", "人数", "着地x", "着地y"]]


def 図_実験1と2と並べる(前: pd.DataFrame, t: pd.DataFrame, ま: pd.DataFrame, B: dict, 先: Path) -> pd.DataFrame:
    """メモリごとに、実験1・実験2・実験3の誘導ベクトルを、すべて同じ全曲の地図の上に並べる。

    - どの枠も同じ下じき・同じ範囲
    - いちばん見たいのは「各メモリがどの地点へ誘導したか」なので、点は終点に置く：
      ×＝その実験のメモリなしの着地点、●＝そのメモリの着地点（終点）、色つきの矢印＝×から●へ（各実験の誘導ベクトル）
    - 実験3には写真がなく、カフェの違いは頼みの文の中の名前だけなので、カフェA・B を合わせた
      はっきりした頼み 200回の矢印を、カフェA・B の両方の段に同じものとして描く
    - 実験3の曖昧な頼み 200回の矢印も、両方の段に同じものとして描く
    - 左端＝メモリなし：全曲の重心からメモリなしの着地点への矢印（実験2のメモリなしは実験1と同じ26人）
    """
    重心 = B["重心"]
    一な = 実験1のメモリなし().set_index("カフェ")
    三な = {頼: t[(t.群 == "メモリなし") & (t.頼み == 頼)][["着地x", "着地y"]].mean() for 頼 in ("はっきり", "曖昧")}
    行 = []
    for r in 前.itertuples():
        o = 一な.loc[r.カフェ]
        行.append({"実験": r.実験, "カフェ": r.カフェ, "メモリ": r.メモリ, "人数": r.人数,
                   "もとx": o.着地x, "もとy": o.着地y, "誘導x": r.誘導x, "誘導y": r.誘導y,
                   "誘導の長さ": r.誘導の長さ, "誘導の角度": r.誘導の角度})
    for 頼 in ("はっきり", "曖昧"):
        for r in ま[ま.区分 == 頼].itertuples():
            行.append({"実験": f"実験3（{頼}）", "カフェ": "分けない", "メモリ": r.メモリ, "人数": r.回数,
                       "もとx": 三な[頼].着地x, "もとy": 三な[頼].着地y, "誘導x": r.誘導x, "誘導y": r.誘導y,
                       "誘導の長さ": r.誘導の長さ, "誘導の角度": r.誘導の角度})
    全 = pd.DataFrame(行)
    色 = {"実験1": "#1f77b4", "実験2": "#2ca02c", "実験3（はっきり）": "#d62728", "実験3（曖昧）": 曖昧の色}
    単位 = {"実験1": "人", "実験2": "人", "実験3（はっきり）": "回", "実験3（曖昧）": "回"}
    なし色 = {"実験1": "#1f77b4", "実験3（はっきり）": "#d62728", "実験3（曖昧）": 曖昧の色}
    範囲 = (-2.0, 1.0, -2.3, 0.4)   # どの枠も同じ（全曲の重心・メモリなしの着地点・すべての矢印の先が入る）
    fig, 軸 = plt.subplots(2, 9, figsize=(30, 8.3))
    for 行番, カ in enumerate(["A", "B"]):
        なし点 = {"実験1": (一な.loc[カ].着地x, 一な.loc[カ].着地y),
                 "実験3（はっきり）": (三な["はっきり"].着地x, 三な["はっきり"].着地y),
                 "実験3（曖昧）": (三な["曖昧"].着地x, 三な["曖昧"].着地y)}
        for 列, 名 in enumerate(["メモリなし"] + メモリの順):
            ax = 軸[行番, 列]
            P.下じき(ax, B)
            ax.plot(*重心, marker="+", color="black", ms=11, mew=2.0, zorder=9)
            言葉 = []
            if 名 == "メモリなし":
                for 実, (x, y) in なし点.items():
                    v = np.array([x, y]) - 重心
                    ax.annotate("", xy=(x, y), xytext=tuple(重心), zorder=8,
                                arrowprops=dict(arrowstyle="-|>", color=なし色[実], lw=2.6, shrinkA=0, shrinkB=6))
                    ax.plot(x, y, marker="x", ms=10, color=なし色[実], mew=2.6, zorder=10)
                    字 = f"実験1・2 {int(一な.loc[カ].人数)}人" if 実 == "実験1" else f"{実[:3]}{実[3:]} 200回"
                    言葉.append(f"{字}：{np.hypot(*v):.2f}／{np.degrees(np.arctan2(v[1], v[0])):+.0f}°")
                言葉.append("（全曲の重心から）")
            else:
                for 実, c in 色.items():
                    d = 全[(全.実験 == 実) & (全.メモリ == 名) & (全.カフェ.isin([カ, "分けない"]))]
                    if d.empty:
                        continue
                    r = d.iloc[0]
                    ax.plot(r.もとx, r.もとy, marker="x", ms=9, color=c, mew=2.4, zorder=7)
                    ax.plot(r.もとx + r.誘導x, r.もとy + r.誘導y, marker="o", ms=7, color=c, mec="white",
                            mew=1.0, zorder=10)
                    ax.annotate("", xy=(r.もとx + r.誘導x, r.もとy + r.誘導y), xytext=(r.もとx, r.もとy), zorder=8,
                                arrowprops=dict(arrowstyle="-|>" if r.誘導の長さ >= 0.12 else "-",  # 短いと矢じりがつぶれる
                                                color=c, lw=2.6, shrinkA=0,
                                                shrinkB=4.5 if r.誘導の長さ >= 0.12 else 0))
                    言葉.append(f"{実[:3]}{実[3:] if 実.startswith('実験3') else ''} {int(r.人数)}{単位[実]}："
                              f"{r.誘導の長さ:.2f}／{r.誘導の角度:+.0f}°")
            ax.text(0.02, 0.02, "\n".join(言葉), transform=ax.transAxes, fontsize=7.4, va="bottom", zorder=12,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ccc", alpha=0.92))
            ax.set_xlim(範囲[0], 範囲[1])
            ax.set_ylim(範囲[2], 範囲[3])
            for も in ax.texts:
                も.set_clip_on(True)
            ax.set_xlabel("第1軸　暗い ← → 明るい・踊れる" if 行番 == 1 else "", fontsize=8)
            ax.set_ylabel("第2軸　遅い ← → 速い" if 列 == 0 else "", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_title(f"{名}・カフェ{カ}", fontsize=11, fontweight="bold" if 名 in ("M08", "メモリなし") else "normal")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color=c, lw=3) for c in 色.values()],
               ["実験1（課題2の人。1つのメモリは1〜3人）", "実験2（課題2の人。M08 だけ、13人）",
                "実験3・はっきりした頼み（AI だけ、200回。カフェで分けない）",
                "実験3・曖昧な頼み（AI だけ、200回。カフェの名を言わない）"],
               loc="upper center", ncol=4, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.855))
    fig.suptitle("同じメモリの誘導ベクトルを、実験1・2・3で並べる　＝（そのメモリの着地点）−（メモリなしの着地点）\n"
                 "どの枠も同じ全曲の地図・同じ範囲。×＝その実験のメモリなしの着地点、●＝そのメモリの着地点（終点）、"
                 "色つきの矢印＝×から●へ（各実験の誘導ベクトル）。＋＝全109,269曲の重心\n"
                 "左端＝メモリなし：全曲の重心（＋）からメモリなしの着地点（×）へ（実験2のメモリなしは実験1と同じ26人）。"
                 "実験3の2本の矢印は、カフェA・B の段に同じものを描いた\n"
                 "着地点：実験1・2＝課題2で見せた曲ぜんぶの重心、実験3＝1回で見せた5曲の重心。単位は地図のナマの単位",
                 fontsize=12)
    fig.text(0.5, 0.004, "【実験1・2・3】実験1・2は人（課題2）、実験3は AI だけで流した回（写真がないのでカフェで分けない）。メモリは実際の番号",
             ha="center", va="bottom", fontsize=10.5, color="#b00020",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#e0a0a0"))
    fig.subplots_adjust(top=0.79, bottom=0.08, left=0.03, right=0.995, wspace=0.14, hspace=0.22)
    fig.savefig(先 / "図_実験1・2と並べる.png", dpi=112)
    plt.close(fig)
    return 全


def 図_実験3の誘導_2枚(t: pd.DataFrame, ま: pd.DataFrame, B: dict, 先: Path) -> None:
    """実験3の8つのメモリの誘導ベクトルを、曖昧・はっきりの2枚の地図にまとめる。

    描き方は並べる図と同じ：×＝実験3のメモリなしの着地点（始点）、●＝そのメモリの着地点（終点）、
    色つきの矢印＝×から●へ。2枚とも同じ全曲の地図・同じ範囲。メモリの色は実験1の誘導ベクトルの図と同じ並び。
    """
    from matplotlib.lines import Line2D
    重心 = B["重心"]
    いろ = dict(zip(メモリの順, plt.get_cmap("tab10")(np.linspace(0, 0.9, len(メモリの順)))))
    な = {頼: t[(t.群 == "メモリなし") & (t.頼み == 頼)][["着地x", "着地y"]].mean() for 頼 in ("曖昧", "はっきり")}
    範囲 = (-2.3, 1.5, -2.4, 0.8)   # ジャンル名が見える広さ（2枚で同じ）
    fig, 軸 = plt.subplots(1, 2, figsize=(17, 9.6))
    for ax, 頼 in zip(軸, ["曖昧", "はっきり"]):
        P.下じき(ax, B)
        o = な[頼]
        ax.plot(*重心, marker="+", color="black", ms=14, mew=2.2, zorder=9)
        ax.annotate("", xy=(o.着地x, o.着地y), xytext=tuple(重心), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.8, ls=(0, (4, 2)), alpha=0.75,
                                    shrinkA=0, shrinkB=8))
        言葉 = []
        for 名 in メモリの順:
            r = ま[(ま.区分 == 頼) & (ま.メモリ == 名)].iloc[0]
            c = いろ[名]
            長い = r.誘導の長さ >= 0.12
            ax.annotate("", xy=(r.先x, r.先y), xytext=(o.着地x, o.着地y), zorder=8,
                        arrowprops=dict(arrowstyle="-|>" if 長い else "-", color=c,
                                        lw=3.4 if 名 == "M08" else 2.6, shrinkA=0, shrinkB=5 if 長い else 0))
            ax.plot(r.先x, r.先y, marker="o", ms=9, color=c, mec="white", mew=1.2, zorder=10)
            言葉.append((f"{名}　{r.誘導の長さ:.2f}／{r.誘導の角度:+.0f}°", c))
        ax.plot(o.着地x, o.着地y, marker="x", ms=15, color="black", mew=3.0, zorder=12)
        from matplotlib.patches import FancyBboxPatch
        ax.add_patch(FancyBboxPatch((0.015, 0.60), 0.25, 0.385, transform=ax.transAxes, boxstyle="round,pad=0.005",
                                    fc="white", ec="#bbb", alpha=0.93, zorder=13))
        ax.text(0.025, 0.975, "誘導ベクトル（長さ／角度）", transform=ax.transAxes, fontsize=10, va="top", zorder=14)
        for i, (字, c) in enumerate(言葉):
            ax.text(0.025, 0.935 - i * 0.04, "━ " + 字, transform=ax.transAxes, fontsize=10, va="top", color=c,
                    fontweight="bold" if 字.startswith("M08") else "normal", zorder=14)
        ax.set_xlim(範囲[0], 範囲[1])
        ax.set_ylim(範囲[2], 範囲[3])
        for も in ax.texts:
            も.set_clip_on(True)
        説明 = "曖昧な頼み（カフェの名を言わない）" if 頼 == "曖昧" else "はっきりした頼み（カフェA・B を合わせた）"
        ax.set_title(f"{説明}　メモリなし {(t[(t.群 == 'メモリなし') & (t.頼み == 頼)]).shape[0]}回・各メモリ 200回",
                     fontsize=13)
    fig.legend([Line2D([0], [0], marker="x", color="black", lw=0, ms=11, mew=2.6),
                Line2D([0], [0], marker="o", color="#888", lw=0, ms=9, mec="white"),
                Line2D([0], [0], color="#444", lw=1.8, ls=(0, (4, 2)))],
               ["実験3のメモリなしの着地点（始点）", "そのメモリの着地点（終点）",
                "破線＝全曲の重心（＋）からメモリなしの着地点へ"],
               loc="upper center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.905))
    fig.suptitle("実験3：メモリごとの誘導ベクトル　＝（そのメモリの着地点）−（メモリなしの着地点）\n"
                 "全曲の地図の上（2枚とも同じ範囲）。色つきの矢印＝×から●へ。色はメモリ（左上の表）。長さ 0.12 より短いものは線だけ",
                 fontsize=14)
    fig.text(0.5, 0.005, "【実験3】AI だけで流した回。着地点＝1回で見せた5曲の重心。各メモリの回は、同じ言い方・同じ種のメモリなしの回と組",
             ha="center", va="bottom", fontsize=11, color="#b00020",
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#e0a0a0"))
    fig.subplots_adjust(top=0.84, bottom=0.095, left=0.05, right=0.99, wspace=0.12)
    fig.savefig(先 / "図_実験3_メモリごとの誘導_曖昧とはっきり.png", dpi=112)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--出力", type=Path, default=出し先の決まり)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    先 = a.出力.resolve()
    先.mkdir(parents=True, exist_ok=True)
    B = P.下じきを作る()
    t = 回ごとの着地点(B)
    t.drop(columns=["participant_id", "曲の番号"]).to_csv(先 / "回ごとの着地点_地図のナマの単位.csv", index=False, encoding="utf-8-sig")
    言 = 言い方ごとの誘導(t)
    言.to_csv(先 / "言い方ごとの誘導ベクトル.csv", index=False, encoding="utf-8-sig")
    ま = 誘導のまとめ(t, 言)
    ま.to_csv(先 / "誘導ベクトル.csv", index=False, encoding="utf-8-sig")
    実験1の道具で描く(t, B, 先)
    図_言い方ごと(t, 言, ま, B, 先)
    並 = 図_実験1と2と並べる(実験1と2の誘導(), t, ま, B, 先)
    並.to_csv(先 / "実験1・2・3の誘導ベクトル.csv", index=False, encoding="utf-8-sig")
    図_実験3の誘導_2枚(t, ま, B, 先)
    logger.info("%s", ま[["区分", "メモリ", "誘導x", "誘導y", "誘導の長さ", "誘導の角度",
                        "M08との角度の差", "M08との向きの近さ"]].round(3).to_string(index=False))
    logger.info("書き出した: %s", 先)


if __name__ == "__main__":
    main()
