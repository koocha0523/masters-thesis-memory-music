"""本番（と、その練習のダミー）の記録の分析：課題1→課題2で、選んだ曲の広がりと位置がどう変わったかを、条件で比べる。

入力：書き出す.py が作った表のフォルダ（参加者.csv・最後の曲.csv・見せた曲.csv・AIの答え.csv・選ぶ操作.csv・試聴.csv・回答.csv）、曲の地図（データ/地図_*.npz）、
      メモリの向き（事前の試しの分析.py が作る 結果/メモリの向き_<地図>.npz）
このプログラムは、参加者の発言・AIの文・メモリの文章を表示しない（件数と指標だけ）。本実験の生データにもそのまま使える。

参加者ごとに計算するもの（式は 指標.py）:
  広がり1・広がり2   ：課題1・課題2で最後に選んだ曲の広がり
  広がりの変化       ：広がり2 − 広がり1
  見せた曲の広がり   ：その課題でAIが見せた曲すべての広がり（AIの出し方の広がり）
  ずれ2              ：課題2で選んだ曲の重心が、同じカフェの「メモリなし」の参加者の平均からどれだけ離れたか
                       （メモリなしの参加者は、自分を除いたメモリなしの参加者の平均と比べる。自分を含めると小さく出るため）
  メモリの向きへのずれ：上の「ずれ」を、そのカフェでのメモリの向き（事前の試しで測った、AIの選曲の動き）に映した長さ
                       メモリなしの参加者は、すべてのメモリの向きの平均に映す（仮の決め方）
  相談の回数、聴いた秒数、選んだ曲の表示位置（左から1〜5）
選んだ曲が少ない人：広がりは2曲以上、ずれは1曲以上ないと計算できない（その指標だけ空にする）。
  人は除かず、指標ごとの人数を報告の表に出し、少ない人の一覧も報告に出す。
条件の比べ方：差（他人のメモリ − メモリなし）、Hedges の g（差を、ばらつきで割った大きさ）、
  p（主）     ：メモリごとのまとまりを入れた比べ。他人のメモリの人を受けたメモリごとの平均にまとめ、メモリなしの人と
                Welch の t 検定で比べる（部分的な入れ子の設計。2026-11-16 に変更）
  95%信頼区間（主）：上の比べの差（メモリの平均の平均 − メモリなしの平均）の 95% 信頼区間（Welch）
  p（参考）   ：1人ずつ独立とみなした Welch の t 検定。
                まとまりを無視するので差を言い過ぎる
除く人：参加者.csv の excluded＝1 の人（課題2を終えていない人と）、実験の内容を「くわしく聞いていた」人（2026-11-17 の決定。2026-11-24 に道具に入れた）
中身の効果（案(ア)）：
  他人のメモリの人が、課題2で「自分のメモリの向き」へ、「ほかのメモリの向き」より多く動いたか。
  メモリと向きの対応を入れ替える並べ替え検定（同じメモリの人には同じ入れ替え先。式は 指標.own_direction_test）。
  どのメモリでも同じ向きの動き（メモリがあること自体の効果）は差に残らない

使い方:
    uv run python 本番の分析.py --表 書き出し先のフォルダ --地図 データ/地図_タグ.npz [--名前 出力の名前] [--向き メモリの向きのファイル]
    --表：書き出す.py で生データから作った表のフォルダ（2026-11-17 から。生データは直接読まない）
    --向き：事前の試しの分析.py が作るメモリの向き（.npz）。本物のメモリでは試しのフォルダの中にある。なければ 結果/メモリの向き_<地図>.npz
出力（結果/ の下）：本番の分析_<名前>_参加者ごと.csv、本番の分析_<名前>_報告.md、図_本番の分析_<名前>_*.png
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import 指標 as m  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]
HERE = Path(__file__).resolve().parent


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(v: str):
    """表の文字を数にする（数でなければそのまま）。"""
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


HEARD_DETAIL = "くわしく聞いていた"  # この答えの人は分析から除く（2026-11-24 道具に入れた）


def read_tables(folder: Path) -> tuple[list[dict], int, int]:
    """書き出す.py が作った表から、参加者ごとの行を作る（文は読まない）。
    分析で使わない人（参加者.csv の excluded＝1）と、実験の内容を「くわしく聞いていた」人を除く。
    返り値は（行の一覧、課題2を終えていないので除いた人数、くわしく聞いていたので除いた人数）。"""
    people = read_csv(folder / "参加者.csv")
    by: defaultdict[str, defaultdict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))  # 参加者ID → 表の名前 → 行
    for name in ("最後の曲", "見せた曲", "AIの答え", "選ぶ操作", "試聴", "回答"):
        for r in read_csv(folder / f"{name}.csv"):
            by[r["participant_id"]][name].append(r)
    rows, n_excluded, n_heard = [], 0, 0
    for person in people:
        if person["excluded"] == "1":
            n_excluded += 1
            continue
        if person.get("heard_before", "") == HEARD_DETAIL:
            n_heard += 1
            continue
        pid = person["participant_id"]
        t = by[pid]
        order = person["cafe_order"].split(">")
        row: dict[str, Any] = {"participant_id": pid, "condition": person["condition"], "memory_id": person["memory_id"],
               "cafe_order": "".join(order)}
        for i, task in enumerate(("task1", "task2")):
            row[f"{task}_cafe"] = order[i] if i < len(order) else ""
            row[f"{task}_picks"] = [r["song_id"] for r in sorted((r for r in t["最後の曲"] if r["task"] == task), key=lambda r: int(r["slot"]))]
            row[f"{task}_n_picks"] = len(row[f"{task}_picks"])
            row[f"{task}_shown"] = sorted({r["song_id"] for r in t["見せた曲"] if r["task"] == task})
            row[f"{task}_turns"] = sum(1 for r in t["AIの答え"] if r["task"] == task)
            row[f"{task}_listened_s"] = round(sum(float(r["listened_s"] or 0) for r in t["試聴"]
                                                  if r["task"] == task and r["action"] in ("pause", "ended", "stop")), 1)
            row[f"{task}_pick_positions"] = [int(r["display_position"]) for r in t["選ぶ操作"]
                                             if r["task"] == task and r["action"] == "add" and r["display_position"]]
        for r in t["回答"]:
            row[f"ans_{r['question_id']}"] = num(r["answer"])
        rows.append(row)
    return rows, n_excluded, n_heard


def vecs(ids: list[str], idx: dict[str, int], V: np.ndarray) -> np.ndarray:
    return V[[idx[s] for s in ids if s in idx]]


def cent(ids: list[str], idx: dict[str, int], V: np.ndarray) -> np.ndarray | None:
    """選んだ曲の重心。地図にある曲が1曲もなければ None。"""
    X = vecs(ids, idx, V)
    return m.centroid(X) if len(X) else None


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((b.mean() - a.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9))) if sp > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--表", type=Path, required=True, help="書き出す.py の書き出し先のフォルダ")
    ap.add_argument("--地図", type=Path, default=HERE / "データ" / "地図_タグ.npz")
    ap.add_argument("--名前", default="試し")
    ap.add_argument("--向き", type=Path, default=None, help="メモリの向きの .npz（なければ 結果/メモリの向き_<地図>.npz）")
    args = ap.parse_args()
    mapname = args.地図.stem
    d = np.load(args.地図, allow_pickle=True)
    idx, V = {s: i for i, s in enumerate(d["ids"])}, d["vectors"]
    V = V.astype(float) if V.nbytes < 2e8 else V  # 大きい地図（音の地図）は float32 のまま
    dirs_path = args.向き or HERE / "結果" / f"メモリの向き_{mapname}.npz"
    dirs = {}
    if args.向き is not None and not args.向き.exists():
        raise SystemExit(f"メモリの向きのファイルが見つかりません: {args.向き}")
    if dirs_path.exists():
        dd = np.load(dirs_path, allow_pickle=True)
        dirs = dict(zip(dd["keys"], dd["vectors"]))
    rows, n_wd, n_heard = read_tables(args.表)  # n_wd：課題2を終えていない人、n_heard：くわしく聞いていた人
    df = pd.DataFrame(rows)
    n_all = len(df) + n_wd + n_heard
    for t in ("task1", "task2"):
        df[f"広がり_{t}"] = [m.spread(vecs(p, idx, V)) for p in df[f"{t}_picks"]]
        df[f"見せた曲の広がり_{t}"] = [m.spread(vecs(p, idx, V)) for p in df[f"{t}_shown"]]
    df["広がりの変化"] = df["広がり_task2"] - df["広がり_task1"]
    # ずれ2：同じカフェのメモリなしの参加者の、課題2で選んだ曲の重心の平均からのずれ（メモリなしの人は自分を除く）
    none_c = {r.participant_id: (r.task2_cafe, c) for r in df[df.condition == "none"].itertuples()
              if (c := cent(r.task2_picks, idx, V)) is not None}
    proj, dist, diffs = [], [], {}
    for r in df.itertuples():
        c2 = cent(r.task2_picks, idx, V)
        others = [c for pid, (cafe, c) in none_c.items() if cafe == r.task2_cafe and pid != r.participant_id]
        if c2 is None or not others:
            proj.append(np.nan); dist.append(np.nan); continue
        b = np.mean(others, axis=0)
        diff = c2 - b
        diffs[r.participant_id] = diff
        dist.append(float(np.linalg.norm(diff)))
        if r.condition == "other" and f"{r.memory_id}|{r.task2_cafe}" in dirs:
            proj.append(float(diff @ m.unit(dirs[f"{r.memory_id}|{r.task2_cafe}"])))
        else:  # メモリなしの参加者は、そのカフェのすべてのメモリの向きの平均に映す（仮）
            ds = [m.unit(v) for k, v in dirs.items() if k.endswith(f"|{r.task2_cafe}")]
            proj.append(float(np.mean([diff @ u for u in ds])) if ds else np.nan)
    df["ずれ2"], df["メモリの向きへのずれ"] = dist, proj
    df["ずれ1"] = task1_offset(df, idx, V)  # 課題1での同じ数（課題1は両方の条件ともメモリなし。確かめで使う）
    metrics = ["広がり_task1", "広がり_task2", "広がりの変化", "見せた曲の広がり_task2", "ずれ1", "ずれ2", "メモリの向きへのずれ",
               "task2_turns", "task2_listened_s"]
    comp = []
    for col in metrics:
        a = df[df.condition == "none"][col].dropna().to_numpy(float)
        b = df[df.condition == "other"][col].dropna().to_numpy(float)
        o = df[df.condition == "other"].dropna(subset=[col])
        w = m.welch(a, m.memory_means(o[col].to_numpy(float), o["memory_id"].to_numpy())) if len(o) else m.welch(a, b[:0])
        comp.append({"指標": col, "メモリなし_平均": round(a.mean(), 4) if len(a) else np.nan, "人数_なし": len(a),
                     "他人のメモリ_平均": round(b.mean(), 4) if len(b) else np.nan, "人数_あり": len(b),
                     "差（あり−なし）": round(b.mean() - a.mean(), 4) if len(a) and len(b) else np.nan,
                     "Hedges_g": round(hedges_g(a, b), 2),
                     "p（主：メモリごとにまとめる）": round(cluster_p(df, col), 4),
                     "95%信頼区間（主）": f"{w['下限']:.4f}〜{w['上限']:.4f}" if not np.isnan(w["下限"]) else "",
                     "p（参考：1人ずつの Welch）": round(m.welch(a, b)["p"], 4)})
    comp = pd.DataFrame(comp)
    content, per_mem = content_effect(df, diffs, dirs)
    res = HERE / "結果"
    keep = [c for c in df.columns if not c.endswith(("_picks", "_shown", "_positions"))]
    df[keep].to_csv(res / f"本番の分析_{args.名前}_参加者ごと.csv", index=False)
    positions = [p for ps in df["task1_pick_positions"].tolist() + df["task2_pick_positions"].tolist() for p in ps]
    pos_counts = pd.Series(positions).value_counts().reindex(range(1, 6), fill_value=0)
    draw(df, pos_counts, args.名前, res)
    report(df, comp, pos_counts, n_all, n_wd, n_heard, args, mapname, bool(dirs), res, cfg_need(df), content, per_mem)
    logger.info("終わりました：%s", res / f"本番の分析_{args.名前}_報告.md")


def task1_offset(df: pd.DataFrame, idx: dict[str, int], V: np.ndarray) -> list[float]:
    """ずれ1：課題1で選んだ曲の重心が、同じカフェの課題1の「メモリなし」の参加者の平均からどれだけ離れたか（ずれ2 と同じ式）。"""
    none_c = {r.participant_id: (r.task1_cafe, c) for r in df[df.condition == "none"].itertuples()
              if (c := cent(r.task1_picks, idx, V)) is not None}
    out = []
    for r in df.itertuples():
        c1 = cent(r.task1_picks, idx, V)
        others = [c for pid, (cafe, c) in none_c.items() if cafe == r.task1_cafe and pid != r.participant_id]
        out.append(float(np.linalg.norm(c1 - np.mean(others, axis=0))) if c1 is not None and others else np.nan)
    return out


def cluster_p(df: pd.DataFrame, col: str) -> float:
    """主な比べ方：他人のメモリの人をメモリごとの平均にまとめてから、メモリなしの人と比べる（指標.cluster_welch_p）。"""
    a = df[df.condition == "none"][col].dropna()
    o = df[df.condition == "other"].dropna(subset=[col])
    return m.cluster_welch_p(a.to_numpy(float), o[col].to_numpy(float), o["memory_id"].to_numpy())[0]


def content_effect(df: pd.DataFrame, diffs: dict[str, np.ndarray], dirs: dict[str, np.ndarray]) -> tuple[dict, pd.DataFrame]:
    """中身の効果：自分のメモリの向きへの寄り − ほかのメモリの向きへの寄り。

    使うのは、課題2のずれが計算でき、受けたメモリの向きがある他人のメモリの人。比べる相手の「ほかのメモリ」は、
    本実験で使ったメモリのうち、その人の課題2のカフェでの向きがあるもの（ふつうは8つ）。
    """
    o = df[(df.condition == "other") & df.participant_id.isin(list(diffs))]
    mems = sorted(set(o.memory_id))
    mems = [j for j in mems if all(f"{j}|{c}" in dirs for c in set(o.task2_cafe))]
    o = o[o.memory_id.isin(mems)]
    if len(mems) < 2 or len(o) == 0:
        return {"使った人数": len(o), "メモリの数": len(mems)}, pd.DataFrame()
    col = {j: i for i, j in enumerate(mems)}
    P = np.array([[diffs[r.participant_id] @ m.unit(dirs[f"{j}|{r.task2_cafe}"]) for j in mems] for r in o.itertuples()])
    mem = np.array([col[j] for j in o.memory_id])
    own, others, p, n_perm = m.own_direction_test(P, mem)
    res = {"使った人数": len(o), "メモリの数": len(mems), "自分のメモリの向きへの寄り": round(own, 4),
           "ほかのメモリの向きへの寄り": round(others, 4), "差（自分−ほか）": round(own - others, 4),
           "p（並べ替え・両側）": round(p, 4), "入れ替えの数": n_perm}
    rows = []
    for j in mems:
        sel = mem == col[j]
        rows.append({"memory_id": j, "人数": int(sel.sum()), "自分の向きへの寄り": round(float(P[sel, col[j]].mean()), 4),
                     "ほかの向きへの寄り": round(float(np.delete(P[sel], col[j], axis=1).mean()), 4)})
    return res, pd.DataFrame(rows)


def cfg_need(df: pd.DataFrame) -> pd.DataFrame:
    """どちらかの課題で選んだ曲が2曲未満の人（広がりが計算できない人）の一覧。"""
    few = df[(df["task1_n_picks"] < 2) | (df["task2_n_picks"] < 2)]
    return few[["participant_id", "condition", "task1_n_picks", "task2_n_picks"]]


def draw(df: pd.DataFrame, pos: pd.Series, name: str, res: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, title in ((axes[0], "広がりの変化", "広がりの変化（課題2−課題1）"),
                           (axes[1], "メモリの向きへのずれ", "メモリの向きへのずれ（課題2）")):
        for k, cond in enumerate(("none", "other")):
            y = df[df.condition == cond][col].dropna()
            ax.scatter(np.full(len(y), k) + np.random.default_rng(k).uniform(-0.08, 0.08, len(y)), y, alpha=0.7)
            ax.hlines(y.mean(), k - 0.2, k + 0.2, color="black")
        ax.set_xticks([0, 1], ["メモリなし", "他人のメモリ"])
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="gray", lw=0.6)
    axes[2].bar(pos.index, pos.values, color="#2f6f62")
    axes[2].set_title("選んだ曲の表示位置（左から1〜5）", fontsize=10)
    fig.tight_layout()
    fig.savefig(res / f"図_本番の分析_{name}.png", dpi=150)
    plt.close(fig)


def report(df, comp, pos, n_all, n_wd, n_heard, args, mapname, has_dirs, res, few, content, per_mem) -> None:
    lines = [f"# 記録の分析（{args.名前}。地図：{mapname}）", "",
             f"- 表のフォルダ：`{args.表}`（どの生データから作ったかは、そのフォルダの `書き出しの記録.md`）",
             f"- 参加者：表にある {n_all}人のうち、分析で使わない {n_wd}人（課題2を終えていない人と、研究者の判断で除いた人。内訳は書き出しの記録）と、実験の内容を「くわしく聞いていた」{n_heard}人を除き {len(df)}人（取り消し・同意なし・試しの人は、書き出しの段階で除いてある）",
             f"- 条件ごと：{df['condition'].value_counts().to_dict()}、カフェの順番：{df['cafe_order'].value_counts().to_dict()}",
             f"- メモリの向き（事前の試し）：{'あり' if has_dirs else 'なし（メモリの向きへのずれは計算していない）'}", "",
             f"- 選んだ曲が2曲未満の課題がある人：{len(few)}人（その指標だけ空にした。表の「人数」は指標ごとの人数）", "",
             "## 条件の比べ", "", comp.to_markdown(index=False), "",
             "## 中身の効果（自分のメモリの向き − ほかのメモリの向き。他人のメモリの人だけ）", "",
             pd.Series(content).to_frame("値").to_markdown() if content else "（メモリの向きがないので計算していない）", "",
             per_mem.to_markdown(index=False) if len(per_mem) else "", "",
             "## 選んだ曲が少ない人", "", few.to_markdown(index=False) if len(few) else "（なし）", "",
             "## 選んだ曲の表示位置（左から1〜5。偏りがなければ同じくらい）", "", pos.to_frame("曲数").T.to_markdown(), "",
             f"図：`図_本番の分析_{args.名前}.png`", "",
             "## 読み方", "",
             "- p（主）は、他人のメモリの人を受けたメモリごとの平均にまとめてから、メモリなしの人と比べた値（Welch の t 検定）。同じメモリを受けた人どうしは似るので、1人ずつ独立とみなすと差を言い過ぎる。",
             "- 95%信頼区間（主）は、主な比べの差（他人のメモリ − メモリなし）について「本当の差がありそうな幅」。0 をまたいでいれば、差の向きもはっきりしない。",
             "- p（参考）は、1人ずつ独立とみなした Welch の t 検定（先輩の論文で普通のやり方）。主の p と比べるためだけに並べる。",
             "- 人数が少ないと、差があっても p は小さくなりにくい。各20人では、見つけられるのは大きな効果に限られる。",
             "- 「中身の効果」は、他人のメモリの人が、自分のメモリの向きへ、ほかのメモリの向きより多く動いたか。どのメモリでも同じ向きの動き（メモリがあること自体の効果）は差に残らない。p は、メモリと向きの対応を入れ替えた並べ替え検定（同じメモリの人には同じ入れ替え先）。",
             "- 「メモリの向きへのずれ」は、事前の試しでAIの選曲が動いた向きに、参加者の選曲がどれだけ寄ったか。メモリなしの参加者は、すべてのメモリの向きの平均に映した（仮）。",
             "- 「ずれ2」の基準（メモリなしの平均）は、メモリなしの人自身については、その人を除いて計算した。", ""]
    if "ans_funnel_other_taste" in df:
        f = df.groupby("condition")["ans_funnel_other_taste"].apply(lambda s: pd.to_numeric(s, errors="coerce").mean()).round(2)
        lines += ["## じょうご型の答え（別の人の好みを感じたか、7段階の平均）", "", f.to_frame("平均").to_markdown(), ""]
    (res / f"本番の分析_{args.名前}_報告.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
