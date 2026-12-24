"""本物のメモリから8人を選ぶ（決まり：04_実験/実験1_記憶の入れ替え/00_計画/メモリ8人の選び方.md、2026-11-16 固定）。

入力（手順は 04_実験/実験1_記憶の入れ替え/03_手順/本物のメモリで事前の試しをする手順.md）:
  --試し   試行.csv のあるフォルダ（この道具は数だけを取り出す）
  --文字数 メモリの文字数.csv（メモリの文字数を数える.py の出力）
  --まとめ 事前の試し_まとめ_<地図>.csv（事前の試しの分析.py --地図 データ/地図_音.npz --数だけ の出力）

決まり:
  1. 次のどれかに当たるメモリを外す
     基準1 文字数が200字未満（空白と改行を数えない）
     基準2 点検で止まった回（blocked_count が1以上の試行）が、そのメモリの試行の1割を超える
     基準3 決まった文に差し替わった回（fallback_used）が1回でもある
     基準4 曲が0曲の回が1回でもある
  2. 残りを、音の地図の z（標準化した動き）の2つのカフェの平均で、大きい順に並べる
  3. 上位8人を選ぶ。8番目と9番目の平均 z の差が 0.1 未満なら、向きの再現性（2つのカフェの平均）の大きい方を8番目にする
  4. 8人に満たなければ、残った人数のまま使う（基準は緩めない）

出力:
  04_実験/実験1_記憶の入れ替え/08_分析/メモリ8人の選び方_結果.csv と .md
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2] / "04_実験" / "実験1_記憶の入れ替え"
MIN_CHARS = 200
MAX_BLOCKED_SHARE = 0.10
N_PICK = 8
TIE_Z = 0.1


def trial_checks(trials: pd.DataFrame) -> pd.DataFrame:
    """メモリごとの、基準2〜4のための数（試行の中身は使わない）。"""
    if "fallback_used" not in trials:
        raise SystemExit("試行.csv に fallback_used の列がありません（2026-11-16 より前の試しの道具で動かした結果です）")
    t = trials[trials["memory_id"] != "none"].copy()
    t["止めた"] = pd.to_numeric(t["blocked_count"], errors="coerce").fillna(0) > 0
    t["差し替え"] = pd.to_numeric(t["fallback_used"], errors="coerce").fillna(0) > 0
    t["0曲"] = t["cards"].fillna("") == ""
    g = t.groupby("memory_id")
    return pd.DataFrame({"試行の数": g.size(), "点検で止めた回": g["止めた"].sum(),
                         "差し替えた回": g["差し替え"].sum(), "0曲の回": g["0曲"].sum()})


def select(chars: pd.DataFrame, checks: pd.DataFrame, summary: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df = chars.set_index("memory_id")[["文字数"]].join(checks, how="left")
    z = summary.groupby("memory_id")["標準化した動きz"].agg(["mean", "count"])
    rel = summary.groupby("memory_id")["向きの再現性"].mean()
    df["zの平均"] = z["mean"].round(2)
    df["カフェの数"] = z["count"]
    df["向きの再現性の平均"] = rel.round(3)

    def reasons(r: pd.Series) -> str:
        out = []
        if r["文字数"] < MIN_CHARS:
            out.append("基準1：200字未満")
            return "、".join(out)  # 試していない
        if pd.isna(r["試行の数"]) or r["試行の数"] == 0:
            return "試行がない"
        if r["点検で止めた回"] / r["試行の数"] > MAX_BLOCKED_SHARE:
            out.append("基準2：点検で止めた回が1割を超える")
        if r["差し替えた回"] > 0:
            out.append("基準3：決まった文に差し替えた回がある")
        if r["0曲の回"] > 0:
            out.append("基準4：0曲の回がある")
        if not out and r["カフェの数"] != 2:
            out.append("2つのカフェの z がそろっていない")
        return "、".join(out)

    # 試しが途中で止まったメモリを、黙って外さない（基準1に合うのに試行が足りなければ止める）
    tried = df[df["文字数"] >= MIN_CHARS]
    full = tried["試行の数"].max()
    short = tried[tried["試行の数"].fillna(0) < full].index.tolist()
    if short:
        raise SystemExit(f"試しが終わっていないメモリがあります: {' '.join(short)}（試行 {int(full)}回のはず）。"
                         "試しを動かす.py を同じコマンドでもう一度動かすと、続きから始まります")
    df["外す理由"] = df.apply(reasons, axis=1)
    ok = df[df["外す理由"] == ""].sort_values("zの平均", ascending=False)
    order = list(ok.index)
    note = ""
    if len(order) > N_PICK:
        a, b = order[N_PICK - 1], order[N_PICK]
        if ok.loc[a, "zの平均"] - ok.loc[b, "zの平均"] < TIE_Z:
            if ok.loc[b, "向きの再現性の平均"] > ok.loc[a, "向きの再現性の平均"]:
                order[N_PICK - 1], order[N_PICK] = b, a
            note = f"8番目と9番目（{a}、{b}）の z の差が {TIE_Z} 未満だったので、向きの再現性で決めた"
    df["順位"] = pd.Series({mid: i + 1 for i, mid in enumerate(order)}, dtype="Int64")
    df["選ぶ"] = df.index.map(lambda m: "選ぶ" if m in order[:N_PICK] else "")
    return df.reset_index().sort_values(["順位", "memory_id"], na_position="last"), note


def main() -> None:
    ap = argparse.ArgumentParser(description="本物のメモリから8人を選ぶ")
    ap.add_argument("--試し", type=Path, required=True, help="試行.csv のあるフォルダ")
    ap.add_argument("--文字数", type=Path, default=EXP / "08_分析" / "メモリの文字数.csv")
    ap.add_argument("--まとめ", type=Path, required=True, help="事前の試し_まとめ_<地図>.csv（音の地図、--数だけ）")
    ap.add_argument("--出力", type=Path, default=EXP / "08_分析" / "メモリ8人の選び方_結果")
    args = ap.parse_args()
    if "地図_音" not in args.まとめ.name:
        logger.warning("注意：決まりでは音の地図の z を使います。まとめのファイル名に「地図_音」がありません: %s", args.まとめ.name)
    trials = pd.read_csv(args.試し / "試行.csv", dtype=str).fillna("")
    chars = pd.read_csv(args.文字数, dtype={"memory_id": str})
    summary = pd.read_csv(args.まとめ, dtype={"memory_id": str})
    df, note = select(chars, trial_checks(trials), summary)
    cols = ["memory_id", "選ぶ", "順位", "zの平均", "向きの再現性の平均", "文字数", "試行の数", "点検で止めた回",
            "差し替えた回", "0曲の回", "外す理由"]
    df = df[cols]
    args.出力.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.出力.with_suffix(".csv"), index=False)
    picked = df[df["選ぶ"] == "選ぶ"]["memory_id"].tolist()
    lines = ["# 本物のメモリから8人を選んだ結果（自動で作った。数だけ）", "",
             f"- 作った日時：{datetime.now().isoformat(timespec='seconds')}",
             "- 決まり：`04_実験/実験1_記憶の入れ替え/00_計画/メモリ8人の選び方.md`",
             f"- 試し：`{args.試し / '試行.csv'}`、まとめ：`{args.まとめ.name}`、文字数：`{args.文字数.name}`", "",
             "## 結果", "",
             f"- メモリ {len(df)}件のうち、外した {int((df['外す理由'] != '').sum())}件、残った {int((df['外す理由'] == '').sum())}件",
             f"- **選んだメモリ（{len(picked)}件）：{' '.join(picked)}**"]
    if len(picked) < N_PICK:
        lines.append(f"- 8件に満たなかった。決まりのとおり、残った {len(picked)}件のまま使う（基準は緩めない）。方法の章と限界の節に書く")
    if note:
        lines.append(f"- {note}")
    lines += ["", "## 表", "", df.to_markdown(index=False), ""]
    args.出力.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("選んだメモリ（%d件）: %s", len(picked), " ".join(picked))
    logger.info("書き出し: %s", args.出力.with_suffix(".md"))


if __name__ == "__main__":
    main()
