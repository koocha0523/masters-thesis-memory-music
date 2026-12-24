"""実験3：メモリの回の5曲が、メモリなしの回からどれだけ動いたかを数える。2026-12-17。

決まりは、流す前に書いた計画 `04_実験/実験3_曖昧な頼み/00_計画/計画_7つのメモリ.md` の第3節・第4節のとおり。

- 組 ＝ 同じ言い方・同じ種の「メモリの回」と「M08 の組（流したときの名前は「M05 の組」）のメモリなしの回」（なしの回は共通に使う）
- 主1 同じ曲の数：2つの回の5曲で、曲 ID が同じ曲の数（0〜5）。並びは見ない
- 主2 重心の距離：実験1・2と同じ PCA の地図（4つの音の数値を標準化し、2軸に写したもの）の上で、
       2つの回の5曲の重心（平均の点）のあいだのまっすぐな距離
- まとめ：メモリごと・言い方ごとに、20個の種の平均。M08 の組のメモリも同じ決まりで数え、8つを並べる
- メモリは実際の番号で書く。数だけの表の「条件」の列は、確かめの道具がすでに実際の番号に直している
- 物差し（「動いた」と言うための基準）は置かない。数をそのまま出す

読むのは数だけの表（曲 ID の列）と PCA の地図だけ。AI の文・検索の言葉・メモリの文は読まない。
読む前に、数だけの表の指紋（SHA-256）が確かめの報告の指紋と同じかを確かめる。

使い方（`05_分析と結果/検討中/分析の道具` で）：
    uv run python 実験3_5曲の動き.py
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
書き出し = HERE.parent / "実験3_書き出し"
表_M08の組 = 書き出し / "試し_数だけ.csv"
表_7つ = 書き出し / "7つのメモリ" / "試し_数だけ.csv"
指紋_M08の組 = 書き出し / "指紋.txt"
指紋_7つ = 書き出し / "7つのメモリ" / "指紋.txt"
地図 = HERE / "結果" / "手法_PCA" / "地図_4数値PCA.npz"
出し先 = 書き出し / "5曲の動き"

メモリの順 = ["M01", "M03", "M05", "M08", "M11", "M12", "M13", "M14"]   # 実際の番号の順
頼みの順 = ["曖昧", "はっきり"]
参考の列 = ["検索にrap", "hiphop区画の曲数", "ジャンルにrapの曲数",
          "ジャンルにクラシック・ヴァイオリンの曲数", "ジャンルにfolkの曲数"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def 指紋を確かめる(表: Path, 指紋: Path) -> str:
    控え = {}
    for 行 in 指紋.read_text(encoding="utf-8").splitlines():
        if 行.strip():
            h, 名 = 行.split(None, 1)
            控え[名.strip()] = h
    いま = sha256(表)
    if 控え.get(表.name) != いま:
        raise SystemExit(f"❌ {表} の指紋が、確かめの報告のときと違う。数える前に調べる")
    return いま


def 読む(表: Path) -> list[dict]:
    with 表.open(encoding="utf-8") as f:
        行たち = list(csv.DictReader(f))
    for r in 行たち:
        if r["エラー"] or r["やり直し"] not in ("False", ""):
            raise SystemExit(f"❌ {表} の番号 {r['番号']} にエラーかやり直しの印がある")
        r["曲"] = r["曲ID"].split("|")
        if len(r["曲"]) != 5:
            raise SystemExit(f"❌ {表} の番号 {r['番号']} の曲が5曲でない")
    return 行たち


def main() -> None:
    fp_M08 = 指紋を確かめる(表_M08の組, 指紋_M08の組)
    fp_7 = 指紋を確かめる(表_7つ, 指紋_7つ)
    M08の組 = 読む(表_M08の組)
    七つ = 読む(表_7つ)

    # 地図：曲 ID → 2次元の点（標準化した4つの数値 × 2本の軸）
    d = np.load(地図, allow_pickle=True)
    位置 = {s: i for i, s in enumerate(d["ids"])}
    点 = d["vectors"].astype(float) @ d["軸"]
    fp_地図 = sha256(地図)

    # メモリなしの回（言い方・種ごとに1回）
    なし = {}
    for r in M08の組:
        if r["条件"] == "なし":
            key = (r["言い方"], r["種"])
            if key in なし:
                raise SystemExit(f"❌ メモリなしの回が2つある：{key}")
            なし[key] = r
    for r in M08の組:
        r["_組"] = "M08の組"
    for r in 七つ:
        r["_組"] = "7つ"
    メモリの回 = [r for r in M08の組 if r["条件"] != "なし"] + 七つ

    地図にない = set()

    def 重心(曲たち):
        ある = [位置[s] for s in 曲たち if s in 位置]
        地図にない.update(s for s in 曲たち if s not in 位置)
        return 点[ある].mean(axis=0) if ある else None, len(ある)

    組の行 = []
    for r in メモリの回:
        n = なし.get((r["言い方"], r["種"]))
        if n is None:
            raise SystemExit(f"❌ 番号 {r['番号']}（{r['言い方']} 種{r['種']}）に組になるメモリなしの回がない")
        if n["頼みの種類"] != r["頼みの種類"]:
            raise SystemExit(f"❌ 番号 {r['番号']} の頼みの種類がメモリなしの回と違う")
        同じ = len(set(r["曲"]) & set(n["曲"]))
        g_m, k_m = 重心(r["曲"])
        g_n, k_n = 重心(n["曲"])
        距離 = float(np.linalg.norm(g_m - g_n)) if g_m is not None and g_n is not None else float("nan")
        組の行.append({
            "メモリ": r["条件"], "頼みの種類": r["頼みの種類"], "言い方": r["言い方"], "種": r["種"],
            "メモリの回の番号": f"{r['_組']}-{r['番号']}",
            "なしの回の番号": f"M08の組-{n['番号']}",
            "同じ曲の数": 同じ, "重心の距離": round(距離, 4),
            "地図にあった曲（メモリ）": k_m, "地図にあった曲（なし）": k_n,
        })

    # 数の確かめ：8つのメモリ × 400組
    数 = defaultdict(int)
    for g in 組の行:
        数[g["メモリ"]] += 1
    if sorted(数) != sorted(メモリの順) or set(数.values()) != {400}:
        raise SystemExit(f"❌ 組の数が予定と違う：{dict(数)}")

    出し先.mkdir(exist_ok=True)
    列 = list(組の行[0])
    with (出し先 / "組ごと.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=列)
        w.writeheader()
        w.writerows(sorted(組の行, key=lambda g: (メモリの順.index(g["メモリ"]), g["言い方"], int(g["種"]))))

    # メモリ × 言い方（20個の種の平均）
    束 = defaultdict(list)
    for g in 組の行:
        束[(g["メモリ"], g["頼みの種類"], g["言い方"])].append(g)
    言い方 = {t: sorted({k[2] for k in 束 if k[1] == t}) for t in 頼みの順}
    ml = []
    for m in メモリの順:
        for t in 頼みの順:
            for a in 言い方[t]:
                gs = 束[(m, t, a)]
                if len(gs) != 20:
                    raise SystemExit(f"❌ {m} {a} の種が20個でない（{len(gs)}）")
                ml.append({
                    "メモリ": m, "頼みの種類": t, "言い方": a, "種の数": len(gs),
                    "同じ曲の数の平均": round(np.mean([g["同じ曲の数"] for g in gs]), 3),
                    "重心の距離の平均": round(float(np.mean([g["重心の距離"] for g in gs])), 4),
                    "5曲とも同じだった種の数": sum(g["同じ曲の数"] == 5 for g in gs),
                    "1曲も同じでなかった種の数": sum(g["同じ曲の数"] == 0 for g in gs),
                })
    with (出し先 / "メモリ×言い方.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ml[0]))
        w.writeheader()
        w.writerows(ml)

    # ---- 報告 ----
    def 平均(xs):
        return float(np.mean(xs))

    out = []
    out.append("# 実験3　5曲の動き（8つのメモリ × 曖昧／はっきり）\n")
    out.append("この報告は `分析の道具/実験3_5曲の動き.py` が、数だけの表と PCA の地図から自動で作った。"
               "AI の文・検索の言葉・メモリの文は読んでいない。\n")
    out.append("決まりは流す前に書いた `04_実験/実験3_曖昧な頼み/00_計画/計画_7つのメモリ.md` の第3節・第4節のとおり。"
               "「動いた」と言うための物差しは置かない（研究者の決定 (e3-8)）。ここには数だけを書き、解釈は書かない。\n")

    out.append("## 読んだもの\n")
    out.append("| ファイル | 指紋（SHA-256） | 確かめ |\n|---|---|---|")
    out.append(f"| `実験3_書き出し/試し_数だけ.csv`（M08 の組 800回。メモリなし400回と M08 400回） | `{fp_M08[:16]}…` | ✅ 確かめの報告の指紋と同じ |")
    out.append(f"| `実験3_書き出し/7つのメモリ/試し_数だけ.csv`（7つのメモリ 2,800回） | `{fp_7[:16]}…` | ✅ 確かめの報告の指紋と同じ |")
    out.append(f"| `分析の道具/結果/手法_PCA/地図_4数値PCA.npz`（実験1・2と同じ PCA の地図） | `{fp_地図[:16]}…` | — |")
    out.append("")
    out.append(f"- 組の数：8つのメモリ × 400組（言い方20 × 種20）＝ {len(組の行)} 組。どの組も、メモリなしの回がちょうど1つあった")
    out.append(f"- 地図になかった曲：{len(地図にない)} 曲（地図にない曲は重心から外す決まり）")
    out.append("- メモリは実際の番号で書いた（研究者の決定 2026-12-17。対応は `00_研究の地図/伏せた番号と実際の番号.csv`）。"
               "M08 は実験2の課題2で使ったメモリ（流したときの名前は「M05 の組」）。ほかの7つは「7つのメモリ」の組で流した\n")

    out.append("## 数え方\n")
    out.append("- **同じ曲の数**：メモリの回の5曲と、同じ言い方・同じ種のメモリなしの回の5曲で、曲 ID が同じ曲の数（0〜5）。"
               "5なら5曲とも同じ（動いていない）、0なら5曲とも入れ替わった。並びは見ない")
    out.append("- **重心の距離**：PCA の地図（4つの音の数値 tempo・valence・energy・danceability を全109,269曲で標準化し、2本の軸に写したもの）の上で、"
               "メモリの回の5曲の重心と、メモリなしの回の5曲の重心のあいだのまっすぐな距離。0なら同じ場所。"
               "単位は、標準化した数値を軸に写したもの（実験1・2の PCA の図の目盛りと同じ）")
    out.append("- 下の「平均」は、まず言い方ごとに20個の種を平均し、その10個（曖昧10・はっきり10）を平均したもの。"
               "「言い方の幅」は、言い方ごとの平均のいちばん小さいものと大きいもの\n")

    out.append("## 主1・主2：メモリごとのあらまし\n")
    out.append("| メモリ | 頼み | 同じ曲の数の平均（0〜5） | 言い方の幅 | 5曲とも同じだった組 | 1曲も同じでなかった組 | 重心の距離の平均 | 言い方の幅 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for m in メモリの順:
        for t in 頼みの順:
            rows = [x for x in ml if x["メモリ"] == m and x["頼みの種類"] == t]
            s = [x["同じ曲の数の平均"] for x in rows]
            dd = [x["重心の距離の平均"] for x in rows]
            全5 = sum(x["5曲とも同じだった種の数"] for x in rows)
            全0 = sum(x["1曲も同じでなかった種の数"] for x in rows)
            out.append(f"| {m} | {t} | {平均(s):.2f} | {min(s):.2f}〜{max(s):.2f} | {全5}/200 | {全0}/200 | "
                       f"{平均(dd):.3f} | {min(dd):.3f}〜{max(dd):.3f} |")
    out.append("")

    out.append("## 同じ曲の数の分かれ方（組の数。各200組）\n")
    out.append("| メモリ | 頼み | 0 | 1 | 2 | 3 | 4 | 5 |\n|---|---|---|---|---|---|---|---|")
    for m in メモリの順:
        for t in 頼みの順:
            c = [0] * 6
            for g in 組の行:
                if g["メモリ"] == m and g["頼みの種類"] == t:
                    c[g["同じ曲の数"]] += 1
            out.append(f"| {m} | {t} | " + " | ".join(str(x) for x in c) + " |")
    out.append("")

    for 指標, 列名, 書式 in [("同じ曲の数の平均", "同じ曲の数の平均", "{:.2f}"),
                         ("重心の距離の平均", "重心の距離の平均", "{:.3f}")]:
        for t in 頼みの順:
            out.append(f"## 言い方ごと：{指標}（{t}、20個の種の平均）\n")
            out.append("| 言い方 | " + " | ".join(メモリの順) + " |")
            out.append("|---|" + "---|" * len(メモリの順))
            for a in 言い方[t]:
                vals = [next(x[列名] for x in ml if x["メモリ"] == m and x["言い方"] == a) for m in メモリの順]
                out.append(f"| {a} | " + " | ".join(書式.format(v) for v in vals) + " |")
            out.append("")

    # 参考（計画の第4節）：メモリなし・M08・7つを同じ決まりで
    out.append("## 参考：rap／hip hop などの数（計画の第4節。各ます目200回）\n")
    out.append("確かめの報告と同じ決まりで数えた数を、メモリなしも並べて写した。"
               "「検索に rap」は回の割合、ほかは5曲のうちの曲の割合。\n")
    out.append("| 頼み | メモリ | 検索に rap／hip hop | hip hop／rap の区画の曲 | ジャンルに rap | ジャンルにクラシック・ヴァイオリン | ジャンルに folk |")
    out.append("|---|---|---|---|---|---|---|")
    全部 = [r for r in M08の組] + 七つ
    for t in 頼みの順:
        for m in ["なし"] + メモリの順:
            rs = [r for r in 全部 if r["頼みの種類"] == t and r["条件"] == m]
            if len(rs) != 200:
                raise SystemExit(f"❌ {t}×{m} が200回でない（{len(rs)}）")
            v = [平均([int(r["検索にrap"]) for r in rs])] + \
                [sum(int(r[c]) for r in rs) / (5 * len(rs)) for c in 参考の列[1:]]
            out.append(f"| {t} | {m} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    out.append("")

    out.append("## 書き出したファイル\n")
    out.append("- `組ごと.csv`：3,200組（8つ × 400）の1組1行。メモリの回とメモリなしの回の番号、同じ曲の数、重心の距離")
    out.append("- `メモリ×言い方.csv`：メモリ × 言い方（160行）ごとの、20個の種の平均")
    out.append("- 図はまだ作っていない（研究者の Mac で、実験1・2の図と同じ形で作る）\n")

    (出し先 / "5曲の動き.md").write_text("\n".join(out), encoding="utf-8")
    print(f"報告：{出し先 / '5曲の動き.md'}")
    print(f"組：{len(組の行)}、地図になかった曲：{len(地図にない)}")


if __name__ == "__main__":
    main()
