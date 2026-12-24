"""実験2の割り付け表を作る（2026-12-01。実験の前に1回だけ。あとで変えない）。

実験2の決まり：
  - 全員、課題1＝メモリなし、課題2＝メモリ M5（伏せた番号）。条件の列は実験1と同じ "other"。
  - カフェの順（A→B／B→A）を半々にする。2人ごとの区切り（ブロック）に AB と BA を1回ずつ入れ、区切りの中の順を無作為にする。
  - コミュニティごとに別の案内のURLを配る。割り付けもコミュニティごとに分け、
    どのコミュニティの中でもカフェの順が半々になるようにする：
      community 1 ＝ ① 実験1からの流入の心配がない、まったく新しいコミュニティ（案内のURLの末尾 ?c=1）
      community 2 ＝ ② 実験1からの流入の可能性があるコミュニティ（?c=2）
      community 0 ＝ 印のないURLで来た人（案内のURLの末尾が消えたなど）
  - memory_id の列は空にし、memory_blind に伏せた番号だけを書く（サーバーが引く）。

表がすでにあるときは、上書きしない。

使い方（A-2_パイロット版 のフォルダで）:
    PILOT_CONFIG=設定_実験2.toml uv run python tools/割り付け表_実験2を作る.py --種 20261202
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import load_config  # noqa: E402

COMMUNITIES = {"1": ("① 新しいコミュニティ", 80), "2": ("② 実験1から流入の可能性があるコミュニティ", 80),
               "0": ("印なし", 40)}
COLS = ["participant_id", "block", "position_in_block", "condition", "cafe_order", "memory_id", "memory_blind",
        "community", "seed"]


def make_rows(seed: int, blind: str) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for c, (_, n) in COMMUNITIES.items():
        for b in range(n // 2):
            orders = ["AB", "BA"]
            rng.shuffle(orders)
            for i, order in enumerate(orders):
                k = b * 2 + i + 1
                rows.append({"participant_id": f"E2-{c}-{k:03d}", "block": f"{c}-{b + 1}", "position_in_block": str(i + 1),
                             "condition": "other", "cafe_order": order, "memory_id": "", "memory_blind": blind,
                             "community": c, "seed": str(seed)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="実験2の割り付け表を作る")
    ap.add_argument("--種", type=int, required=True, help="無作為の種（記録に残す）")
    ap.add_argument("--メモリ", default="M5", help="課題2で入れるメモリの伏せた番号（研究者の決定：M5）")
    a = ap.parse_args()
    cfg = load_config()
    out: Path = cfg.assignment_file
    if cfg.experiment_name != "実験2":
        print(f"【止まりました】実験2の設定ファイルで動かしてください（いまの設定：{cfg.experiment_name}）")
        return 1
    if out.exists():
        print(f"【止まりました】割り付け表はもうあります。上書きしません: {out}")
        return 1
    rows = make_rows(a.種, a.メモリ)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        f.write(f"# 実験2の割り付け表（{datetime.now().isoformat(timespec='seconds')} tools/割り付け表_実験2を作る.py、種 {a.種}）。"
                "変えない。community：1＝①新しい、2＝②実験1から流入の可能性、0＝印なし\n")
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    for c, (name, _) in COMMUNITIES.items():
        rs = [r for r in rows if r["community"] == c]
        ab = sum(r["cafe_order"] == "AB" for r in rs)
        print(f"community {c}（{name}）：{len(rs)}行（A→B {ab}、B→A {len(rs) - ab}）")
    print(f"書いた: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
