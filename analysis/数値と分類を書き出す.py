"""Music4All の数値4つと分類の記号を、分析で使える1枚のCSVに書き出す。

本実験が使った曲の一覧（`データ/全曲の一覧.csv`、109,269曲）と同じ順・同じ曲について、
Music4All の `id_metadata.csv` / `id_genres.csv` / `id_lang.csv` / `id_tags.csv` から
次の列を集めて1枚にする。

数値（そのまま）: tempo, valence, energy, danceability
参考の数値      : duration_ms, release, popularity
分類（そのまま）: key(0-11), mode(0/1), lang, genres, tags
分類（作った列）: 器楽曲, 大ジャンル

「作った列」は、このプログラムが元の列から決めたもので、Music4All には無い。
どう決めたかは、書き出す説明ファイルに全部書く。

標準化（平均を引いて標準偏差で割る）は **しない**。
分析のときに決めるべきことなので、ここでは生の値を置き、基準の数（平均と標準偏差）だけを
説明ファイルに書き残す。

Music4All のフォルダは読むだけで、書き換えない。

使い方:
    uv run python 数値と分類を書き出す.py --music4all "<Music4All のフォルダ>"
    uv run python 数値と分類を書き出す.py --music4all "…" --一覧 データ/全曲の一覧.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

csv.field_size_limit(10_000_000)

# 本文で使う4つの数値。この順で書き出す。
NUMBERS: Tuple[str, ...] = ("tempo", "valence", "energy", "danceability")

# 参考に付ける数値（本文の指標には使わない予定）。
EXTRA_NUMBERS: Tuple[str, ...] = ("duration_ms", "release", "popularity")

# 「大ジャンル」を決めるときに代表として採るジャンルと、その優先順（全曲での多い順）。
# 2026-12-08 に全109,269曲で数えた上位14種。どれにも当たらない曲は「その他」。
MAJOR_GENRES: Tuple[str, ...] = (
    "rock", "pop", "electronic", "alternative rock", "indie rock", "metal",
    "folk", "singer-songwriter", "classic rock", "soul", "experimental",
    "rap", "indie pop", "hard rock",
)

# Music4All の lang 列で器楽曲を表す値。綴りが INSTRUMENTAL ではないので注意。
INSTRUMENTAL_CODE = "INTRUMENTAL"

OUT_COLUMNS: Tuple[str, ...] = (
    ("id",)
    + NUMBERS
    + ("key", "mode", "lang", "器楽曲", "大ジャンル", "genres", "tags")
    + EXTRA_NUMBERS
)


def read_tsv(path: Path) -> Dict[str, Dict[str, str]]:
    """Music4All のタブ区切りファイルを、id をキーにした辞書で読む。

    Args:
        path: 読むファイル。

    Returns:
        id から、その行の辞書への対応。

    Raises:
        FileNotFoundError: ファイルが無いとき。
    """
    try:
        with path.open(encoding="utf-8") as f:
            return {row["id"]: row for row in csv.DictReader(f, delimiter="\t")}
    except FileNotFoundError:
        logger.error("Music4All のファイルが見つかりません: %s", path)
        raise


def read_song_ids(path: Path) -> List[str]:
    """曲の一覧（実験と同じもの）から、曲のIDを順番どおりに読む。

    Args:
        path: `全曲の一覧.csv`。

    Returns:
        曲のIDの並び。
    """
    with path.open(encoding="utf-8-sig") as f:
        return [row["id"] for row in csv.DictReader(f)]


def pick_major_genre(genres: List[str]) -> str:
    """曲の持つジャンルから、代表の1つ（大ジャンル）を決める。

    曲は平均2.35個のジャンルを持つ。そのうち `MAJOR_GENRES` に入るものを、
    全曲での多い順がいちばん早いものを代表にする。どれも入らなければ「その他」。

    Args:
        genres: その曲のジャンルの並び。

    Returns:
        代表のジャンル名、または「その他」。
    """
    best: str | None = None
    best_rank = len(MAJOR_GENRES)
    for g in genres:
        if g in MAJOR_GENRES:
            rank = MAJOR_GENRES.index(g)
            if rank < best_rank:
                best, best_rank = g, rank
    return best if best is not None else "その他"


def split_list(value: str) -> List[str]:
    """Music4All のカンマ区切りの列を、前後の空白を落として並びにする。"""
    return [x.strip() for x in value.split(",") if x.strip()]


def build_rows(ids: List[str], m4a: Path) -> List[Dict[str, object]]:
    """曲のIDの並びに対して、書き出す行を作る。

    Args:
        ids: 曲のIDの並び（実験と同じ一覧の順）。
        m4a: Music4All のフォルダ。

    Returns:
        書き出す行の並び。

    Raises:
        KeyError: 一覧にある曲が Music4All に無いとき。
    """
    meta = read_tsv(m4a / "id_metadata.csv")
    genres = read_tsv(m4a / "id_genres.csv")
    tags = read_tsv(m4a / "id_tags.csv")
    langs = read_tsv(m4a / "id_lang.csv")

    rows: List[Dict[str, object]] = []
    for sid in ids:
        try:
            m = meta[sid]
        except KeyError:
            logger.error("Music4All の id_metadata.csv に無い曲があります: %s", sid)
            raise
        gs = split_list(genres.get(sid, {}).get("genres", ""))
        ts = split_list(tags.get(sid, {}).get("tags", ""))
        lang = langs.get(sid, {}).get("lang", "")
        row: Dict[str, object] = {"id": sid}
        for col in NUMBERS:
            row[col] = float(m[col])
        # key と mode は "6.0" "1.0" のように小数で入っているので、整数に直す。
        row["key"] = int(float(m["key"]))
        row["mode"] = int(float(m["mode"]))
        row["lang"] = lang
        row["器楽曲"] = 1 if lang == INSTRUMENTAL_CODE else 0
        row["大ジャンル"] = pick_major_genre(gs)
        row["genres"] = "|".join(gs)
        row["tags"] = "|".join(ts)
        for col in EXTRA_NUMBERS:
            row[col] = float(m[col]) if m.get(col, "") else ""
        rows.append(row)
    return rows


def write_csv(rows: List[Dict[str, object]], out: Path) -> None:
    """行をCSVに書き出す。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(OUT_COLUMNS))
        w.writeheader()
        w.writerows(rows)


def write_explanation(rows: List[Dict[str, object]], out: Path, source: Path, listing: Path) -> None:
    """標準化の基準・分布・作った列の決め方を、説明ファイルに書き出す。"""
    lines: List[str] = []
    lines.append("# 全曲の数値と分類（書き出しの説明）\n")
    lines.append(f"- 作ったもの: `数値と分類を書き出す.py`")
    lines.append(f"- 曲の一覧: `{listing}`（{len(rows)}曲）")
    lines.append(f"- Music4All: `{source}`（読むだけ。書き換えていない）\n")

    lines.append("## 標準化の基準（この一覧の全曲で計算した。分析のとき使う）\n")
    lines.append("| 数値 | 平均 | 標準偏差 | 最小 | 最大 |")
    lines.append("|---|---:|---:|---:|---:|")
    for col in NUMBERS:
        vals = [float(r[col]) for r in rows]
        lines.append(
            "| %s | %.4f | %.4f | %.3f | %.3f |"
            % (col, statistics.fmean(vals), statistics.pstdev(vals), min(vals), max(vals))
        )
    lines.append("")
    lines.append("標準化は「（その曲の値 − 平均）÷ 標準偏差」。標準偏差は母標準偏差（n で割るもの）。\n")

    lines.append("## 分類の分布\n")
    lines.append("### 大ジャンル（このプログラムが決めた列）\n")
    lines.append("| 大ジャンル | 曲数 | 割合 |")
    lines.append("|---|---:|---:|")
    for g, n in Counter(str(r["大ジャンル"]) for r in rows).most_common():
        lines.append("| %s | %d | %.1f%% |" % (g, n, 100 * n / len(rows)))
    lines.append("")
    lines.append(
        "決め方: 曲の持つジャンルのうち、全曲での多い順がいちばん早いものを代表にする。"
        "優先順は " + " > ".join(MAJOR_GENRES) + "。どれも持たない曲は「その他」。\n"
    )

    lines.append("### key（0=C, 1=C#, … 11=B。Music4All の値そのまま）\n")
    lines.append("| key | 曲数 |")
    lines.append("|---:|---:|")
    kc = Counter(int(r["key"]) for r in rows)  # type: ignore[arg-type]
    for k in sorted(kc):
        lines.append("| %d | %d |" % (k, kc[k]))
    lines.append("")

    lines.append("### mode（1=長調、0=短調。Music4All の値そのまま）\n")
    mc = Counter(int(r["mode"]) for r in rows)  # type: ignore[arg-type]
    lines.append("| mode | 曲数 |")
    lines.append("|---:|---:|")
    for m in sorted(mc, reverse=True):
        lines.append("| %d | %d |" % (m, mc[m]))
    lines.append("")

    lines.append("### 器楽曲（このプログラムが決めた列）\n")
    ic = Counter(int(r["器楽曲"]) for r in rows)  # type: ignore[arg-type]
    lines.append(f"- 器楽曲（lang が `{INSTRUMENTAL_CODE}`）: {ic.get(1, 0)}曲")
    lines.append(f"- 歌あり: {ic.get(0, 0)}曲")
    lines.append(
        f"- 注意: Music4All の綴りは `{INSTRUMENTAL_CODE}` で、INSTRUMENTAL ではない（元データの誤記）。\n"
    )

    lines.append("### lang（上位10）\n")
    lines.append("| lang | 曲数 |")
    lines.append("|---|---:|")
    for lg, n in Counter(str(r["lang"]) for r in rows).most_common(10):
        lines.append("| %s | %d |" % (lg, n))
    lines.append("")

    lines.append("## 注意\n")
    lines.append("- 標準化していない生の値を書き出している。分析の側で標準化する。")
    lines.append("- `genres` と `tags` は `|` でつないである（元はカンマ区切り）。")
    lines.append("- `popularity` は Music4All の id_metadata.csv のもの。")
    lines.append("- このファイルは Music4All から作ったので Git に入れない。消えても作り直せる。")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """コマンドから呼ばれる入口。"""
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Music4All の数値4つと分類を1枚のCSVに書き出す")
    p.add_argument("--music4all", required=True, help="Music4All のフォルダ（読むだけ）")
    p.add_argument("--一覧", default=str(here / "データ" / "全曲の一覧.csv"), help="実験と同じ曲の一覧")
    p.add_argument("--出力", default=str(here / "データ" / "全曲の数値と分類.csv"), help="書き出すCSV")
    p.add_argument("--説明", default=str(here / "結果" / "全曲の数値と分類の説明.md"), help="書き出す説明")
    args = p.parse_args()

    m4a = Path(args.music4all)
    if not m4a.is_dir():
        logger.error("Music4All のフォルダが見つかりません: %s", m4a)
        sys.exit(1)
    listing = Path(getattr(args, "一覧"))
    if not listing.is_file():
        logger.error("曲の一覧が見つかりません: %s", listing)
        sys.exit(1)

    ids = read_song_ids(listing)
    logger.info("曲の一覧を読みました: %d曲（%s）", len(ids), listing)
    rows = build_rows(ids, m4a)
    out = Path(getattr(args, "出力"))
    write_csv(rows, out)
    write_explanation(rows, Path(getattr(args, "説明")), m4a, listing)
    logger.info("書き出しました: %s（%d行、%d列）", out, len(rows), len(OUT_COLUMNS))
    logger.info("説明を書き出しました: %s", Path(getattr(args, "説明")))


if __name__ == "__main__":
    main()
