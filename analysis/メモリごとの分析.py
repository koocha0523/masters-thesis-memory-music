"""メモリごとの分析。

「他人のメモリ」をまとめて平均すると、8つのメモリが別々の向きへ引いた分が打ち消し合い、「ばらけた」ように見えるかもしれない。
そこで、メモリ1つずつの動きを見る。どのメモリも、受けた人は2〜5人しかいないので、**数は記述（探索）として読む**。

  1. メモリごとの数        ：広がりの変化、課題2の1回目の5曲の広がりとジャズ、最後の8曲のジャズ。
                              「同じ2番目のカフェのメモリなしの人の平均」との差（1人ずつ引いてから、メモリごとに平均）
  2. メモリごとのジャンル  ：課題2で見せた曲（全部の回）と最後の8曲の、ジャンルの組の割合。メモリなしの人（同じカフェ）との差
  3. 同じメモリの人は集まったか：課題2の重心の、2人ずつの近さ。同じ2番目のカフェの組だけで比べる
                              （メモリなしどうし／同じメモリどうし／違うメモリどうし）。メモリの名前を入れ替える並べ替えの検定
  4. 同じメモリの人は、同じジャンルへずれたか：1人ずつの「ジャンルの割合 − メモリなしの平均」の向きの近さ（同じメモリどうし 対 違うメモリどうし）

読むのは数の表・音の地図・曲の一覧のジャンルだけ。メモリは伏せた番号 M1〜M8。
使い方（分析の道具のフォルダで）:
    uv run python メモリごとの分析.py --表 <書き出し> --名前 <名前> --出力 <フォルダ>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import 過程_共通 as c  # noqa: E402
from 方法の確かめ import per_person  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]
plt.rcParams.update({"font.size": 8})
HERE = Path(__file__).resolve().parent
N_PERM = 2000

# ジャンルの組（genres の最初の語に、この順で当てはめる。先に当たったものを使う）
FAMILIES: list[tuple[str, list[str]]] = [
    ("ジャズ・ラウンジ", ["jazz", "lounge"]),
    ("ボサノバ・ラテン", ["bossa", "latin", "samba", "mpb", "brazil"]),
    ("ソウル・R&B・ファンク", ["soul", "r&b", "funk", "motown", "disco", "gospel"]),
    ("ヒップホップ・ビート", ["hip hop", "rap", "beats", "lo-fi", "chillhop", "boom bap"]),
    ("エレクトロニック", ["electronic", "downtempo", "house", "ambient", "trip hop", "chillwave", "techno", "edm", "electro"]),
    ("クラシック・映画音楽", ["classical", "soundtrack", "new age", "orchestra", "baroque", "opera", "piano"]),
    ("ロック", ["rock", "punk", "metal", "grunge", "shoegaze"]),
    ("フォーク・弾き語り", ["singer-songwriter", "folk", "fingerstyle", "acoustic", "country", "americana", "bluegrass"]),
    ("ポップ", ["pop"]),
]
FAM_NAMES = [f for f, _ in FAMILIES] + ["その他"]


def family(first_genre: str) -> str:
    g = str(first_genre or "").lower()
    for name, keys in FAMILIES:
        if any(k in g for k in keys):
            return name
    return "その他"


def fam_share(ids: list[str], fam: dict[str, str]) -> np.ndarray:
    v = np.zeros(len(FAM_NAMES))
    for x in ids:
        v[FAM_NAMES.index(fam.get(x, "その他"))] += 1
    return v / v.sum() if v.sum() else v * np.nan


def cos(a, b) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def pair_perm(items: pd.DataFrame, vec_col: str, rng) -> dict:
    """同じ2番目のカフェの組だけで、2人ずつの近さを「メモリなしどうし／同じメモリどうし／違うメモリどうし」に分けて平均する。
    並べ替え：他人のメモリの人の中で、メモリの名前をカフェごとに入れ替える。"""
    out_nn, blocks = [], []
    for cafe, g in items.groupby("cafe2"):
        V = list(g[vec_col])
        n = len(V)
        S = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(i + 1, n):
                S[i, j] = cos(V[i], V[j])
        cond = g.condition.to_numpy()
        mem = g.memory.to_numpy()
        iu = np.triu_indices(n, 1)
        nn_mask = (cond[iu[0]] == "none") & (cond[iu[1]] == "none")
        oo_mask = (cond[iu[0]] == "other") & (cond[iu[1]] == "other")
        out_nn += list(S[iu][nn_mask])
        blocks.append((S[iu], iu, oo_mask, mem, np.where(cond == "other")[0]))

    def same_diff(mems: list[np.ndarray]) -> tuple[float, float]:
        same, diff = [], []
        for (s, iu, oo, _, _), mem in zip(blocks, mems):
            eq = mem[iu[0]] == mem[iu[1]]
            ok = oo & ~np.isnan(s)
            same += list(s[ok & eq])
            diff += list(s[ok & ~eq])
        return (np.mean(same) if same else np.nan), (np.mean(diff) if diff else np.nan)

    same, diff = same_diff([b[3] for b in blocks])
    obs = same - diff
    null = []
    for _ in range(N_PERM):
        mems = []
        for _, _, _, mem, oth in blocks:
            m2 = mem.copy()
            m2[oth] = rng.permutation(mem[oth])
            mems.append(m2)
        s2, d2 = same_diff(mems)
        null.append(s2 - d2)
    p = (1 + np.sum(np.array(null) >= obs)) / (1 + N_PERM)
    return {"メモリなしどうし": np.nanmean(out_nn), "同じメモリどうし": same, "違うメモリどうし": diff,
            "同じ − 違う": obs, "p（並べ替え・片側）": p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--表", type=Path, required=True)
    ap.add_argument("--地図", type=Path, default=HERE / "データ/地図_音.npz")
    ap.add_argument("--名前", required=True)
    ap.add_argument("--出力", type=Path, required=True)
    a = ap.parse_args()
    D = c.load(a.表, a.地図)
    blind = c.blind_names(sorted(D.P[D.P.condition == "other"].memory_id.unique()))
    genres = pd.read_csv(HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id").set_index("id").genres
    fam = {k: family(str(v).split("|")[0]) for k, v in genres.fillna("").items()}
    rng = np.random.default_rng(20261126)

    df = per_person(D)
    df["memory"] = [blind.get(x, "なし") if cnd == "other" else "なし" for x, cnd in zip(df.memory_id, df.condition)]
    cols = {"広がりの変化": "広がりの変化", "1回目の広がり_task2": "課題2の1回目の広がり",
            "1回目のジャズ_task2": "課題2の1回目のジャズ", "最後のジャズ_task2": "課題2の最後の8曲のジャズ"}
    ref = df[df.condition == "none"].groupby("cafe2")[list(cols)].mean()
    for k in cols:
        df[f"差_{k}"] = df[k] - df.cafe2.map(ref[k])

    # 1人ずつ：課題2の見せた曲（全部の回）・1回目・最後の8曲の、重心とジャンルの割合
    S2 = D.S[D.S.task == "task2"]
    shown_all = S2.groupby("participant_id").song_id.apply(lambda s: list(s.unique()))
    first = S2[S2.turn == S2.groupby("participant_id").turn.transform("min")].groupby("participant_id").song_id.apply(list)
    final = D.F[D.F.task == "task2"].groupby("participant_id").song_id.apply(list)
    items = df[["participant_id", "condition", "memory", "cafe2", "cafe_order"]].copy().reset_index(drop=True)
    for name, src in (("全部", shown_all), ("1回目", first), ("最後", final)):
        items[f"重心_{name}"] = [D.cent(src.get(p, [])) for p in items.participant_id]
        items[f"ジャンル_{name}"] = [fam_share(src.get(p, []), fam) for p in items.participant_id]
    for name in ("全部", "最後"):
        base = items[items.condition == "none"].groupby("cafe2")[f"ジャンル_{name}"].apply(lambda s: np.nanmean(np.vstack(s), axis=0))
        items[f"ジャンルの差_{name}"] = [v - base[cf] for v, cf in zip(items[f"ジャンル_{name}"], items.cafe2)]

    labs = sorted(blind.values(), key=lambda s: int(s[1:]))
    out = [f"# メモリごとの分析（{a.名前}）\n",
           "**途中の約50人（アーリー版）。募集は続いている。論文の最終の結果ではない。** 1つのメモリを受けた人は2〜5人しかいない。数は記述（探索）として読む。\n",
           "- 道具：`分析の道具/メモリごとの分析.py`（指導教員の意見 2026-11-26 を受けて）。メモリは伏せた番号。\n",
           "- 「差」は、1人ずつ「同じ2番目のカフェの、メモリなしの人の平均」を引いてから、メモリごとに平均したもの（カフェの違いを除くため）。\n"]

    # 1. メモリごとの数
    rows = []
    for lab in ["なし"] + labs:
        g = df[df.memory == lab]
        r = {"メモリ": lab, "人数": len(g), "A→B": int((g.cafe_order == "A>B").sum()), "B→A": int((g.cafe_order == "B>A").sum())}
        for k, nm in cols.items():
            r[nm] = g[k].mean()
            if lab != "なし":
                r[f"差：{nm}"] = g[f"差_{k}"].mean()
        rows.append(r)
    T1 = pd.DataFrame(rows)
    out.append("## 1. メモリごとの数\n")
    out.append(c.md(T1[["メモリ", "人数", "A→B", "B→A"] + list(cols.values())], 3) + "\n")
    out.append("同じ2番目のカフェのメモリなしの人との差：\n")
    out.append(c.md(T1[T1.メモリ != "なし"][["メモリ", "人数"] + [f"差：{v}" for v in cols.values()]], 3) + "\n")
    narrow = T1[(T1.メモリ != "なし") & (T1["差：広がりの変化"] < 0)].メモリ.tolist()
    out.append(f"- 広がりの変化が、メモリなしの人より小さい（より狭まった）メモリ：{', '.join(narrow) if narrow else 'なし'}"
               f"（8つのうち {len(narrow)}つ）\n")

    # 2. ジャンル
    out.append("## 2. メモリごとのジャンル（課題2）\n")
    out.append("ジャンルの組は、曲の一覧の genres の最初の語から決めた（道具の FAMILIES）。数は割合（0〜1）。"
               "「差」は同じ2番目のカフェのメモリなしの人の平均との差。人数が2〜5人なので、差 0.1 程度は偶然でも出る。\n")
    heat = {}
    for name, title in (("全部", "見せた曲（課題2の全部の回）"), ("最後", "最後の8曲（課題2）")):
        rows = []
        for lab in labs:
            g = items[items.memory == lab]
            d = np.nanmean(np.vstack(g[f"ジャンルの差_{name}"]), axis=0)
            heat[(name, lab)] = d
            order = np.argsort(-d)
            rows.append({"メモリ": lab, "人数": len(g),
                         "いちばん増えた組": f"{FAM_NAMES[order[0]]} {d[order[0]]:+.2f}",
                         "2番目に増えた組": f"{FAM_NAMES[order[1]]} {d[order[1]]:+.2f}",
                         "いちばん減った組": f"{FAM_NAMES[order[-1]]} {d[order[-1]]:+.2f}"})
        out.append(f"### {title}\n")
        out.append(c.md(pd.DataFrame(rows)) + "\n")
        base = items[items.condition == "none"].groupby("cafe2")[f"ジャンル_{name}"].apply(lambda s: np.nanmean(np.vstack(s), axis=0))
        bt = pd.DataFrame({f"メモリなし・カフェ{cf}": v for cf, v in base.items()}, index=FAM_NAMES).T.reset_index().rename(columns={"index": ""})
        out.append("参考：メモリなしの人の割合\n\n" + c.md(bt, 2) + "\n")

    # 3. 同じメモリの人は集まったか（地図）
    out.append("## 3. 同じメモリの人は、地図の同じ所に集まったか\n")
    out.append("課題2の重心の、2人ずつの近さ（コサイン類似度。1＝同じ所）。同じ2番目のカフェの組だけで計算。"
               f"p は、他人のメモリの人の中でメモリの名前をカフェごとに入れ替える並べ替え（{N_PERM}回、「同じ − 違う」が大きい向きの片側）。\n")
    rows = []
    for name, title in (("1回目", "1回目の5曲"), ("全部", "見せた曲（全部の回）"), ("最後", "最後の8曲")):
        rows.append({"曲": title, **pair_perm(items, f"重心_{name}", rng)})
    T3 = pd.DataFrame(rows)
    out.append(c.md(T3, 3) + "\n")
    out.append("- 読み方：「同じメモリどうし」が「違うメモリどうし」より高ければ、メモリごとに決まった所へ集めた。"
               "「同じメモリどうし」が「メモリなしどうし」と同じくらい高ければ、メモリなしと同じように集まったが、群でまとめると打ち消されて見えなかった、と言える。\n")

    # 4. 同じジャンルへずれたか
    out.append("## 4. 同じメモリの人は、同じジャンルの向きへずれたか\n")
    out.append("1人ずつの「ジャンルの割合 − 同じカフェのメモリなしの平均」（10個の数の並び）の、向きの近さ。\n")
    rows = []
    for name, title in (("全部", "見せた曲（全部の回）"), ("最後", "最後の8曲")):
        sub = items[items.condition == "other"].copy()
        sub["v"] = sub[f"ジャンルの差_{name}"]
        r = pair_perm(pd.concat([sub, items[items.condition == "none"].assign(v=items[f"ジャンルの差_{name}"])]), "v", rng)
        rows.append({"曲": title, "同じメモリどうし": r["同じメモリどうし"], "違うメモリどうし": r["違うメモリどうし"],
                     "同じ − 違う": r["同じ − 違う"], "p（並べ替え・片側）": r["p（並べ替え・片側）"]})
    out.append(c.md(pd.DataFrame(rows), 3) + "\n")

    # 図：メモリ × ジャンルの差
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    cmap = LinearSegmentedColormap.from_list("div", ["#2166ac", "#f2f2f2", "#e08214"])
    for ax, (name, title) in zip(axes, (("全部", "見せた曲（課題2の全部の回）"), ("最後", "最後の8曲（課題2）"))):
        M = np.vstack([heat[(name, lab)] for lab in labs])
        im = ax.imshow(M, cmap=cmap, vmin=-0.4, vmax=0.4, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if abs(M[i, j]) >= 0.1:
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=6, color="#222222")
        ax.set_xticks(range(len(FAM_NAMES)), FAM_NAMES, rotation=55, ha="right")
        n = items[items.condition == "other"].memory.value_counts()
        ax.set_yticks(range(len(labs)), [f"{lab}（{n.get(lab, 0)}人）" for lab in labs])
        ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="メモリなし（同じカフェ）との割合の差")
    fig.suptitle("メモリごとに、どのジャンルが増えたか・減ったか（オレンジ＝増えた、青＝減った）", fontsize=10)
    fig.text(0.01, -0.30, f"途中の{len(df)}人（アーリー版）。1つのメモリは2〜5人。±0.10 以上だけ数を書いた", fontsize=7, color="#777777")
    a.出力.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.出力 / f"図_メモリごとのジャンル_{a.名前}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(f"図：`図_メモリごとのジャンル_{a.名前}.png`\n")
    (a.出力 / f"メモリごとの分析_{a.名前}.md").write_text("\n".join(out), encoding="utf-8")
    print(f"書きました：メモリごとの分析_{a.名前}.md と図")


if __name__ == "__main__":
    main()
