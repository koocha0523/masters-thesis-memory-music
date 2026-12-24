"""方法の確かめ（2026-11-26）：カフェの写真と見せ方に欠陥がなかったか、条件の差がカフェの順番（A→B）に偏っていないかを数で見る。

見ること
  1. 主な指標（広がりの変化）と課題2の1回目の5曲を、カフェの順番ごとに分けた条件の差。順番×条件の掛け合わせ
  2. カフェ×何番目の 2×2（メモリなしの人の課題1・2、全員の課題1）。持ち越しが A→B と B→A で同じ大きさか
  3. 最初の発言の言葉（「ジャズ」と書いたか、課題1のAIの言葉の取り込み）を、カフェ×何番目×条件で
  4. 乱数の種を変えた流し直しで、メモリなしの人どうしの「同じ所に集まる」（A5）が残るか
  5. 写真 A・B の明るさと色（決まり：2店の明るさはそろえる）

読むもの：数の表・音の地図・流し直し.csv（曲のIDだけ）・言葉_G3（数だけ）・カフェの絵。発言やAIの文は読まない。

使い方（分析の道具のフォルダで）:
    uv run --with statsmodels python 方法の確かめ.py --表 <書き出し> --地図 データ/地図_音.npz \
        --流し直し <AIの結果_Gitに入れない> --言葉 <言葉_G3_….csv> --絵 <カフェの絵のフォルダ> --名前 <名前> --出力 <フォルダ>
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import 指標 as m
from 過程_共通 import LABEL, compare, compare_two, cos, load, md, safe_errors

ORDERS = ["A>B", "B>A"]


def per_person(D) -> pd.DataFrame:
    """1人ずつ：最後の8曲の広がり（課題1・2）、1回目の5曲の広がりとジャズの割合（課題1・2）。"""
    jazz = D.S.drop_duplicates("song_id").set_index("song_id").jazz.to_dict()
    picks = D.F.groupby(["participant_id", "task"]).song_id.apply(list)
    first = D.T[D.T.turn == D.T.groupby(["participant_id", "task"]).turn.transform("min")]
    first = first.set_index(["participant_id", "task"]).shown
    rows = []
    for r in D.P.itertuples():
        row = {"participant_id": r.participant_id, "condition": r.condition, "memory_id": r.memory_id,
               "cafe_order": r.cafe_order, "cafe1": r.cafe1, "cafe2": r.cafe2}
        for t in ("task1", "task2"):
            p = picks.get((r.participant_id, t), [])
            s = first.get((r.participant_id, t), [])
            row[f"最後の広がり_{t}"] = m.spread(D.vec(p))
            row[f"最後のジャズ_{t}"] = np.mean([jazz.get(x, False) for x in p]) if len(p) else np.nan
            row[f"1回目の広がり_{t}"] = m.spread(D.vec(s))
            row[f"1回目のジャズ_{t}"] = np.mean([jazz.get(x, False) for x in s]) if len(s) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    df["広がりの変化"] = df["最後の広がり_task2"] - df["最後の広がり_task1"]
    return df


def interaction(df: pd.DataFrame, col: str) -> dict:
    """y ~ 条件 × 順番。標準誤差はメモリごとのまとまりを考える（メモリなしの人は1人ずつ）。"""
    import statsmodels.formula.api as smf
    d = df.dropna(subset=[col]).copy()
    d["y"] = d[col]
    d["other"] = (d.condition == "other").astype(int)
    d["ba"] = (d.cafe_order == "B>A").astype(int)
    d["cl"] = np.where(d.other == 1, "M" + d.memory_id.astype(str), d.participant_id)
    fit = smf.ols("y ~ other * ba", data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.cl)[0]})
    k = "other:ba"
    lo, hi = fit.conf_int().loc[k]
    return {"指標": col, "A→Bでの条件の差": round(fit.params["other"], 4),
            "B→Aでの条件の差": round(fit.params["other"] + fit.params[k], 4),
            "掛け合わせ（B→A − A→B）": round(fit.params[k], 4), "p（掛け合わせ）": round(fit.pvalues[k], 4),
            "95%信頼区間": f"{lo:.4f}〜{hi:.4f}", "人数": len(d)}


def long_form(df: pd.DataFrame) -> pd.DataFrame:
    """1人2行（課題1・2）にする。cafe・pos つき。"""
    out = []
    for t, pos, cafe in (("task1", "1番目", "cafe1"), ("task2", "2番目", "cafe2")):
        x = df[["participant_id", "condition", "memory_id", "cafe_order", cafe]].rename(columns={cafe: "cafe"}).copy()
        x["task"], x["pos"] = t, pos
        for k in ("最後の広がり", "最後のジャズ", "1回目の広がり", "1回目のジャズ"):
            x[k] = df[f"{k}_{t}"]
        out.append(x)
    return pd.concat(out, ignore_index=True)


def cell_table(L: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    L = L.assign(条件=L.condition.map(LABEL))
    # 課題1はどちらの条件もメモリなし。表では「課題1（全員）」としてまとめた行も出す
    t1 = L[L.task == "task1"].assign(条件="（課題1は全員メモリなし）")
    both = pd.concat([L, t1])
    g = both.groupby(["cafe", "pos", "条件"])
    tab = g[cols].mean().round(3)
    tab.insert(0, "人数", g.size())
    return tab.reset_index()


def carryover(df: pd.DataFrame, col: str, cond: str) -> list[dict]:
    """同じ人の中で、カフェB − カフェA を順番ごとに。差が順番で違えば、持ち越しが A→B と B→A で違う。"""
    d = df[df.condition == cond].copy()
    b = np.where(d.cafe1 == "B", d[f"{col}_task1"], d[f"{col}_task2"])
    a = np.where(d.cafe1 == "A", d[f"{col}_task1"], d[f"{col}_task2"])
    d["BminusA"] = b - a
    ab, ba = d[d.cafe_order == "A>B"].BminusA, d[d.cafe_order == "B>A"].BminusA
    r = compare_two(ba.to_numpy(), ab.to_numpy(), f"{col}：B − A（{LABEL[cond]}）", "B→Aの人（Bが1番目）", "A→Bの人（Bが2番目）")
    # 読み方：カフェの違いだけなら、どちらの順番でも B − A は同じ。順番の効き（2番目で変わる分）が A・B で同じなら、
    # 差（A→B − B→A）＝ 2 ×「2番目で変わる分」。B でだけ大きく変わるなら、差はそれより大きくなる。
    r["カフェの違い（2つの順番の平均）"] = round((ab.mean() + ba.mean()) / 2, 4)
    return [r]


def words_table(words: Path, P: pd.DataFrame) -> pd.DataFrame:
    W = pd.read_csv(words, encoding="utf-8-sig", dtype={"memory_id": str})
    W = W.merge(P[["participant_id", "cafe1", "cafe2"]], on="participant_id")
    W["cafe"] = np.where(W.task == "task1", W.cafe1, W.cafe2)
    W["pos"] = np.where(W.task == "task1", "1番目", "2番目")
    W["条件"] = np.where(W.task == "task1", "（課題1は全員メモリなし）", W.condition.map(LABEL))
    W["ジャズと書いた"] = (W["ジャズ"] > 0).astype(float)
    g = W.groupby(["cafe", "pos", "条件"])
    tab = g[["ジャズと書いた", "取り込み", "文字数"]].mean().round(3)
    tab.insert(0, "人数", g.size())
    return tab.reset_index()


def replay_homogenization(D, replay: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """流し直し（メモリなしの人の最初の発言だけを、種を変えてAIに流した結果）で、同じ所に集まるかを見る。"""
    R = pd.read_csv(replay / "流し直し.csv", dtype=str)
    R = R[R.error.fillna("") == ""]
    R["seed"] = R.seed.astype(int)
    jazz = D.S.drop_duplicates("song_id").set_index("song_id").jazz.to_dict()
    rows, jrows = [], []
    for (cafe, pos, seed), g in R.groupby(["cafe", "pos", "seed"]):
        cents = [D.cent(c.split("|")) for c in g.cards if isinstance(c, str) and c]
        cents = [c for c in cents if c is not None]
        sims = [cos(a, b) for a, b in combinations(cents, 2)]
        rows.append({"cafe": cafe, "pos": pos, "seed": seed, "人数": len(cents), "2人ずつの近さ": np.mean(sims)})
        j = [np.mean([jazz.get(x, False) for x in c.split("|")]) for c in g.cards if isinstance(c, str) and c]
        sp = [m.spread(D.vec(c.split("|"))) for c in g.cards if isinstance(c, str) and c]
        jrows.append({"cafe": cafe, "pos": pos, "seed": seed, "ジャズ": np.mean(j), "広がり": np.nanmean(sp)})
    H = pd.DataFrame(rows)
    J = pd.DataFrame(jrows)
    out = []
    for (cafe, pos), g in H.groupby(["cafe", "pos"]):
        g42, go = g[g.seed == 42], g[g.seed != 42]
        jj = J[(J.cafe == cafe) & (J.pos == pos)]
        out.append({"cafe": cafe, "pos": pos, "人数": int(g42.人数.iloc[0]) if len(g42) else 0,
                    "近さ（種42＝実験と同じ）": round(g42["2人ずつの近さ"].mean(), 3),
                    "近さ（ほかの種の平均）": round(go["2人ずつの近さ"].mean(), 3),
                    "近さ（ほかの種の最小〜最大）": f"{go['2人ずつの近さ'].min():.3f}〜{go['2人ずつの近さ'].max():.3f}",
                    "ジャズ（種42）": round(jj[jj.seed == 42].ジャズ.mean(), 3),
                    "ジャズ（ほかの種の平均）": round(jj[jj.seed != 42].ジャズ.mean(), 3),
                    "広がり（種42）": round(jj[jj.seed == 42].広がり.mean(), 3),
                    "広がり（ほかの種の平均）": round(jj[jj.seed != 42].広がり.mean(), 3)})
    return pd.DataFrame(out), H


def photo_stats(folder: Path) -> pd.DataFrame:
    from PIL import Image
    rows = []
    for name in ("A.webp", "B.webp", "C.jpg"):
        p = folder / name
        if not p.exists():
            continue
        im = np.asarray(Image.open(p).convert("RGB"), dtype=float) / 255.0
        lab = np.asarray(Image.open(p).convert("RGB").convert("LAB"), dtype=float)
        R, G, B = im[..., 0], im[..., 1], im[..., 2]
        lum = 0.2126 * R + 0.7152 * G + 0.0722 * B
        mx, mn = im.max(axis=2), im.min(axis=2)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
        rows.append({"絵": name, "大きさ": f"{im.shape[1]}×{im.shape[0]}",
                     "明るさの平均（0〜1）": round(lum.mean(), 3), "明るさの中央": round(float(np.median(lum)), 3),
                     "暗い所の割合（明るさ<0.25）": round(float((lum < 0.25).mean()), 3),
                     "暖かさ（赤−青の平均）": round(float((R - B).mean()), 3),
                     "黄み（Lab の b の平均。128が中立）": round(float(lab[..., 2].mean()), 1),
                     "鮮やかさの平均": round(float(sat.mean()), 3)})
    return pd.DataFrame(rows)


@safe_errors
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--表", type=Path, required=True)
    ap.add_argument("--地図", type=Path, required=True)
    ap.add_argument("--流し直し", type=Path)
    ap.add_argument("--言葉", type=Path)
    ap.add_argument("--絵", type=Path)
    ap.add_argument("--名前", required=True)
    ap.add_argument("--出力", type=Path, required=True)
    a = ap.parse_args()
    D = load(a.表, a.地図)
    df = per_person(D)
    L = long_form(df)
    out = [f"# 方法の確かめ（{a.名前}）\n",
           "**途中の約50人（アーリー版）。募集は続いている。論文の最終の結果ではない。**\n",
           f"- 使った人：{len(df)}人。道具：`分析の道具/方法の確かめ.py`。発言やAIの文は読んでいない。\n"]

    out.append("## 1. 条件の差を、カフェの順番ごとに分ける\n")
    out.append("差＝他人のメモリ − メモリなし。主の p はメモリごとにまとめた Welch（本番の分析と同じ）。順番ごとに分けるので、1つの順番のメモリの数は8より少ないことがある。\n")
    cols = ["広がりの変化", "1回目の広がり_task2", "1回目のジャズ_task2", "最後の広がり_task2", "最後の広がり_task1"]
    rows = []
    for o in ORDERS:
        d = df[df.cafe_order == o]
        for c in cols:
            r = compare(d, c)
            rows.append({"順番": o.replace(">", "→"), **r})
    out.append(md(pd.DataFrame(rows)) + "\n")
    out.append("### 順番 × 条件の掛け合わせ（条件の差が、順番で違うか）\n")
    out.append("最小二乗の当てはめ（y ~ 条件 × 順番）。標準誤差は、同じメモリを受けた人を1つのまとまりとして計算した。\n")
    out.append(md(pd.DataFrame([interaction(df, c) for c in cols])) + "\n")

    out.append("## 2. カフェ × 何番目（持ち越しが A→B と B→A で同じ大きさか）\n")
    out.append("課題1はどちらの条件もメモリなしなので、「課題1は全員メモリなし」の行は両方の条件をまとめた。\n")
    out.append(md(cell_table(L, ["1回目のジャズ", "1回目の広がり", "最後のジャズ", "最後の広がり"]), 3) + "\n")
    out.append("### 同じ人の中で比べる：カフェB − カフェA を、Bが1番目の人と2番目の人で\n")
    out.append("カフェの違いだけなら、どちらの順番でも B − A は同じになる。順番で違えば、2番目のカフェで起きる変化（持ち越し）がある。"
               "A・B で同じ大きさの持ち越しなら打ち消し合うが、同じでなければ打ち消し合わない（台帳 C23）。\n")
    cr = []
    for cond in ("none", "other"):
        for c in ("1回目のジャズ", "1回目の広がり", "最後の広がり"):
            cr += carryover(df, c, cond)
    out.append(md(pd.DataFrame(cr)) + "\n")

    if a.言葉 and a.言葉.exists():
        out.append("## 3. 最初の発言の言葉（カフェ × 何番目 × 条件）\n")
        out.append("「ジャズと書いた」＝最初の発言に「ジャズ」（jazz を含む）があった人の割合。「取り込み」＝前の課題のAIの言葉と重なる割合"
                   "（課題1は練習のAIの言葉と比べる）。課題2の最初の発言は、メモリの入ったAIの答えより前に書かれる。\n")
        out.append(md(words_table(a.言葉, df), 3) + "\n")

    if a.流し直し and (a.流し直し / "流し直し.csv").exists():
        out.append("## 4. 乱数の種を変えると、メモリなしの人は同じ所に集まらなくなるか（流し直し）\n")
        out.append("メモリなしの人の各課題の最初の発言だけを、実験と同じAIに流し直した。種42は実験と同じ。"
                   "「2人ずつの近さ」は、同じカフェ・同じ何番目の人どうしの、1回目の5曲の重心のコサイン類似度の平均（A5 と同じ）。\n")
        tab, _ = replay_homogenization(D, a.流し直し)
        out.append(md(tab, 3) + "\n")

    if a.絵 and a.絵.exists():
        out.append("## 5. カフェの写真の明るさと色\n")
        out.append("決まり（`文面/カフェの絵/カフェの設定とGeminiへの頼み方.md` 3節）：2店の時間帯・明るさはそろえる。"
                   "11/17 の点検で「B は A より全体に暗めで暖かい色」と書いてあった。数で確かめる。\n")
        out.append(md(photo_stats(a.絵), 3) + "\n")

    a.出力.mkdir(parents=True, exist_ok=True)
    path = a.出力 / f"方法の確かめ_{a.名前}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"書きました：{path.name}")


if __name__ == "__main__":
    main()
