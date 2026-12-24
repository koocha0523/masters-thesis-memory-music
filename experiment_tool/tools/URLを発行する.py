"""参加者ごとの専用URL（推測できない合言葉つき）を出す。

ふつうは割り付け表の、まだURLを出していない行から順に出す。
パイロットの試しでは --テスト で、条件・メモリ・カフェの順番を指定して出せる（参加者IDは T で始まる）。
表示するのは参加者IDとURLだけ（メモリの中身は表示しない）。

使い方:
    uv run python tools/URLを発行する.py                       # 割り付け表の次の1人
    uv run python tools/URLを発行する.py --数 3                 # 次の3人
    uv run python tools/URLを発行する.py --テスト --条件 other --メモリ 研究者本人 --順番 AB
    uv run python tools/URLを発行する.py --テスト --条件 other --メモリ 自動 --除く M05 --順番 BA
      （--メモリ 自動：選んだ8人のメモリ（08_分析/メモリ8人の選び方_結果.csv）から無作為に1つ選ぶ。
        --除く に書いたメモリは選ばない。協力者がメモリの提供者でもあるとき、本人のメモリを除くのに使う。
        どのメモリになったかは画面に出さない（記録と状態のファイルに残る）。2026-11-18）
    （先に ./init.sh で外からの入口を開いておく。このPCの中だけで試すなら --ローカル をつける）
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import secrets
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import BASE_DIR, load_config  # noqa: E402
from app.entry import make_state  # noqa: E402
from app.memories import MemoryBank  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)
TUNNEL_FILE = BASE_DIR / "実行中" / "トンネルのURL.txt"


def base_url(arg: str | None, port: int, local: bool) -> str | None:
    """URLの頭の部分。外からの入口が開いていなければ None（このPCの中だけのURLを黙って出さない）。"""
    if arg:
        return arg.rstrip("/")
    if local:
        return f"http://127.0.0.1:{port}"
    if TUNNEL_FILE.exists() and TUNNEL_FILE.read_text().strip():
        return TUNNEL_FILE.read_text().strip().rstrip("/")
    return None


def issue(state_dir: Path, row: dict[str, str], is_test: bool) -> str:
    """状態のファイルを作り、合言葉を返す（作り方は app/entry.py と同じ。2026-11-18 そちらへまとめた）。"""
    return make_state(state_dir, row, is_test, "issued")["token"]


def main() -> None:
    ap = argparse.ArgumentParser(description="参加者の専用URLを出す")
    ap.add_argument("--数", type=int, default=1)
    ap.add_argument("--URL", help="外から入るときの頭の部分（なければ init.sh が書いたトンネルのURL）")
    ap.add_argument("--テスト", action="store_true")
    ap.add_argument("--条件", choices=["none", "other"])
    ap.add_argument("--メモリ", help="--条件 other のときのメモリのID（ファイル名から .txt を除いたもの）。"
                                   "「自動」なら選んだ8人のメモリから無作為に選ぶ")
    ap.add_argument("--除く", nargs="*", default=[], help="--メモリ 自動 で選ばないメモリのID（本人のメモリなど）")
    ap.add_argument("--順番", choices=["AB", "BA"], default="AB")
    ap.add_argument("--ローカル", action="store_true", help="このPCの中だけで試すURL（http://127.0.0.1…）を出す")
    ap.add_argument("--指示", default="", help="AIへの指示の版（設定.toml の [ai_versions] の名前。例：最小版）。書かなければ本番の指示")
    args = ap.parse_args()

    cfg = load_config()
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    head = base_url(args.URL, cfg.port, args.ローカル)
    if head is None:
        logger.error("外からの入口が開いていません。先に ./init.sh を動かしてください"
                     "（このPCの中だけで試すなら --ローカル をつける）")
        sys.exit(1)
    used = {p.stem for p in cfg.state_dir.glob("*.json")}
    if args.指示 and args.指示 not in cfg.raw.get("ai_versions", {}):
        logger.error("その指示の版はありません: %s（設定.toml の [ai_versions] にあるもの: %s）", args.指示,
                     list(cfg.raw.get("ai_versions", {})))
        sys.exit(1)

    if args.テスト:
        if args.条件 is None or (args.条件 == "other" and not args.メモリ):
            logger.error("--テスト では --条件 を、other のときは --メモリ も指定してください")
            sys.exit(1)
        if args.メモリ:
            args.メモリ = unicodedata.normalize("NFC", args.メモリ)  # memories.py と同じ形にそろえる（2026-11-18）
        pool: list[str] = []
        if args.メモリ == "自動":
            chosen = BASE_DIR.parents[2] / "04_実験" / "実験1_記憶の入れ替え" / "08_分析" / "メモリ8人の選び方_結果.csv"
            if not chosen.exists():
                logger.error("選んだメモリの一覧がありません: %s", chosen)
                sys.exit(1)
            with chosen.open(encoding="utf-8") as f:
                selected = [r["memory_id"] for r in csv.DictReader(f) if r.get("選ぶ") == "選ぶ"]
            have = set(MemoryBank(cfg.memory_dir).ids())
            skip = {unicodedata.normalize("NFC", x) for x in args.除く}
            pool = [m for m in selected if m in have and m not in skip]
            if len(pool) < args.数:
                logger.error("自動で選べるメモリが足りません（選べるのは %d件）", len(pool))
                sys.exit(1)
        elif args.メモリ and args.メモリ not in MemoryBank(cfg.memory_dir).ids():
            logger.error("そのメモリはありません: %s（あるもの: %s）", args.メモリ, MemoryBank(cfg.memory_dir).ids())
            sys.exit(1)
        rows = []
        n = 1
        for _ in range(args.数):
            while f"T{n:03d}" in used:
                n += 1
            used.add(f"T{n:03d}")
            mem = ""
            if args.条件 == "other":
                if pool:  # 自動：同じ回に出す人どうしで重ならないように選ぶ
                    mem = secrets.choice(pool)
                    pool.remove(mem)
                else:
                    mem = args.メモリ
            rows.append({"participant_id": f"T{n:03d}", "condition": args.条件, "cafe_order": args.順番,
                         "memory_id": mem, "block": "", "ai_version": args.指示})
    else:
        if not cfg.assignment_file.exists():
            logger.error("割り付け表がありません。先に tools/割り付け表を作る.py を動かしてください")
            sys.exit(1)
        with cfg.assignment_file.open(encoding="utf-8") as f:
            table = list(csv.DictReader(ln for ln in f if not ln.startswith("#")))
        rows = [r for r in table if r["participant_id"] not in used][: args.数]
        if not rows:
            logger.error("割り付け表の全員に、もうURLを出しました")
            sys.exit(1)

    for r in rows:
        token = issue(cfg.state_dir, r, args.テスト)
        logger.info("%s  %s/p/%s", r["participant_id"], head, token)


if __name__ == "__main__":
    main()
