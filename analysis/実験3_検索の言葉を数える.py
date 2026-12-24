"""実験3：AI の検索の言葉に、M13 の好みに関わる語があったかを、数だけにして書き出す（2026-12-17）。

**研究室のPCで動かす道具。** 検索の言葉は `05_生データ/本番*/文あり/記録.jsonl` の search_plan の欄にある。
この道具は記録を読み、語があったか（0／1）だけを書き出す。検索の言葉そのものは書き出さない。

  M13 の好み：ガレージロック、オルタナティブ、フォークロック。好きなアーティストはカネコアヤノ。
**結果を見たあとに足した数え方。** M13 だけでなく、すべてのメモリとメモリなしを同じ決まりで数える。

数える語（大文字・小文字は区別しない。検索の言葉のどれか1つにあれば 1）
  ガレージ　　　garage・ガレージ
  オルタナ　　　alternative・alt rock・alt-rock・オルタナ
  フォークロック　folk rock・folk-rock・フォークロック
  3つのどれか　　上の3つのどれか
  フォーク　　　folk・フォーク（フォークロックも含む、広い数え方）
  ロック　　　　rock・ロック
  インディー　　indie・インディ
  カネコアヤノ　カネコアヤノ・kaneko ayano・かねこあやの・金子あやの
  日本の音楽　　japan・j-rock・j-pop・jrock・jpop・邦楽・日本
  rap（確かめ用）　実験3の測るもの1と同じ決まり。記録の「検索にrap」と一致するかを確かめる

書き出すもの（`05_分析と結果/検討中/実験3_書き出し/検索の言葉/`。Git に入れてよい。言葉は入っていない）
  検索の言葉_数だけ.csv   1回1行。組・番号・頼み・言い方・種・条件（実際の番号）・検索の言葉の数・上の印・記録の行の指紋
  検索の言葉_あらまし.md  頼み × 条件ごとの、印が 1 の回の割合。読んだ記録の指紋

使い方（研究室のPCで、分析の道具のフォルダで）
  uv run python 実験3_検索の言葉を数える.py
作り物で確かめるとき： uv run python 実験3_検索の言葉を数える.py --記録 作り物の記録.jsonl --出力先 一時フォルダ
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path
from typing import Any

import 実験3_共通 as c

logger = logging.getLogger(__name__)

語 = {
    "ガレージ": r"garage|ガレージ",
    "オルタナ": r"alternative|alt[\s\-]?rock|オルタナ",
    "フォークロック": r"folk[\s\-]?rock|フォーク\s*ロック",
    "フォーク": r"folk|フォーク",
    "ロック": r"rock|ロック",
    "インディー": r"indie|インディ",
    "カネコアヤノ": r"カネコ\s*アヤノ|kaneko\s*ayano|かねこ\s*あやの|金子\s*あやの",
    "日本の音楽": r"japan|j[\s\-]?rock|j[\s\-]?pop|邦楽|日本",
}
語の形 = {k: re.compile(v, re.IGNORECASE) for k, v in 語.items()}
印の列 = ["ガレージ", "オルタナ", "フォークロック", "3つのどれか", "フォーク", "ロック", "インディー", "カネコアヤノ", "日本の音楽", "rap"]


def 印を付ける(検索の言葉: list[str]) -> dict[str, int]:
    """検索の言葉のどれかに語があれば 1。言葉そのものは返さない。"""
    印 = {k: int(any(f.search(q) for q in 検索の言葉)) for k, f in 語の形.items()}
    印["3つのどれか"] = int(印["ガレージ"] or 印["オルタナ"] or 印["フォークロック"])
    印["rap"] = int(bool(c.rapの語(検索の言葉)))
    return 印


def 記録の場所() -> list[tuple[str, Path]]:
    return [(名, c.生データの場所(False, 名) / c.文ありの名(False) / "記録.jsonl") for 名 in ("M05", "7つのメモリ")]


def 数える(場所たち: list[tuple[str, Path]]) -> tuple[list[dict[str, Any]], list[str]]:
    行, 指紋 = [], []
    for 名, p in 場所たち:
        if not p.exists():
            raise FileNotFoundError(f"記録がない: {p}")
        指紋.append(f"{c.ファイルの指紋(p)}  {名}/{p.name}")
        最後 = {r["番号"]: r for r in c.記録を読む(p)}          # やり直したときは、あとの記録を使う（実験3_確かめる.py と同じ）
        for k in sorted(最後):
            r = 最後[k]
            q = [str(x) for x in (r.get("search_plan") or [])]
            印 = 印を付ける(q)
            記録のrap = int((r.get("数") or {}).get("検索にrap", -1))
            if 記録のrap != 印["rap"]:
                raise ValueError(f"{名} の {k} 番：rap の印が記録の「検索にrap」と合わない（数え方を見直す）")
            行.append({"組": c.組の名前(名), "番号": k, "頼み": r["頼みの種類"], "言い方": r["言い方"], "種": r["種"],
                      "条件": c.実際の番号(r["条件"]), "検索の言葉の数": len(q), **印, "記録の行の指紋": r.get("この行の指紋", "")})
    return 行, 指紋


def あらまし(行: list[dict[str, Any]], 指紋: list[str]) -> str:
    組 = sorted({(r["頼み"], r["条件"]) for r in 行}, key=lambda x: (x[0] != "曖昧", x[1] != "なし", x[1]))
    s = ["# 実験3　検索の言葉に M13 の好みに関わる語があった回の割合", "",
         "この報告は `分析の道具/実験3_検索の言葉を数える.py` が、研究室のPCで記録から自動で作った。検索の言葉そのものは入っていない。",
         "結果を見たあとに足した数え方（研究者の依頼 2026-12-17 夜）。語の決まりは道具の頭書きのとおり。", "",
         "## 読んだ記録の指紋（SHA-256）", "", *[f"- `{x}`" for x in 指紋], "",
         "rap の印は、すべての回で記録の「検索にrap」と一致した（一致しなければ道具が止まる）。", "",
         "## 印が 1 の回の割合（各ます目 200回。メモリなしは M08 の組のもの）", "",
         "| 頼み | 条件 | 回数 | " + " | ".join(印の列) + " |", "|---|---|---|" + "---|" * len(印の列)]
    for 頼, 条 in 組:
        q = [r for r in 行 if r["頼み"] == 頼 and r["条件"] == 条]
        s.append(f"| {頼} | {'メモリなし' if 条 == 'なし' else 条} | {len(q)} | " +
                 " | ".join(f"{sum(r[k] for r in q) / len(q):.3f}" for k in 印の列) + " |")
    return "\n".join(s) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--記録", type=Path, default=None, help="作り物で確かめるときの記録（1つ）")
    ap.add_argument("--出力先", type=Path, default=c.書き出し / "検索の言葉")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    場所たち = [("作り物", a.記録)] if a.記録 else 記録の場所()
    行, 指紋 = 数える(場所たち)
    a.出力先.mkdir(parents=True, exist_ok=True)
    with (a.出力先 / "検索の言葉_数だけ.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(行[0]))
        w.writeheader()
        w.writerows(行)
    (a.出力先 / "検索の言葉_あらまし.md").write_text(あらまし(行, 指紋), encoding="utf-8")
    logger.info("%d回を数えた。書き出した: %s", len(行), a.出力先)


if __name__ == "__main__":
    main()
