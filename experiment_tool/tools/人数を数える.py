"""いま何人集まったかを数える。

読むのは状態のフォルダ（設定.toml の state_dir）だけ。表示するのは人数だけで、答え・会話・メモリの中身は出さない。
テストの人（is_test。T で始まる人など）は別に数え、本番の人数には入れない。

使い方（A-2_パイロット版 のフォルダで）:
    uv run python tools/人数を数える.py

数え方:
  分析に使える ＝ 課題2を終えた人（課題2のあとの画面まで進んだ人）。書き出す.py が「使う」とする人と同じ決まり
  そのうち最後まで ＝ 終わりの画面まで進んだ人
  いま受けている ＝ 課題2を終えておらず、2分以内に画面が動いている人（待機中の人を含む）
  途中で止まった ＝ 課題2を終えておらず、2分以上画面が動いていない人（やめた人、閉じた人）
    2026-11-20：「待機の画面で離れた人」（実験を1秒も受けていない）を別に数え、止まった画面ごとの人数も出すようにした
"""

from __future__ import annotations

import collections
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_config  # noqa: E402
from app.session import SCREENS  # noqa: E402

AFTER_TASK2 = set(SCREENS[SCREENS.index("task2") + 1:]) | {"funnel4"}  # funnel4 は実験2だけ（2026-12-01）
WHERE = {None: "待機の画面", "ready": "順番が来た画面", "consent": "同意", "pre": "年齢などの質問", "practice": "練習",
         "task1_intro": "課題1の前", "task1": "課題1", "conf1": "課題1の自信", "task2_intro": "課題2の前（休憩）",
         "task2": "課題2"}


# 筆者の判断で分析から除く人（2026-11-30。書き出す.py と同じ表を読む）
# 2026-12-01：実験2の設定で動かしたときは、実験2のフォルダの表を読む
_CFG = load_config()
DROP_LIST = (Path(_CFG.raw["paths"]["experiment_dir"]) if Path(_CFG.raw["paths"]["experiment_dir"]).is_absolute()
             else (Path(__file__).resolve().parent.parent / _CFG.raw["paths"]["experiment_dir"]).resolve()) / "09_判断の記録" / "分析から除く人.csv"


def read_drop_list() -> set[str]:
    if not DROP_LIST.exists():
        return set()
    with DROP_LIST.open(encoding="utf-8-sig", newline="") as f:
        return {r["participant_id"].strip() for r in csv.DictReader(ln for ln in f if not ln.startswith("#"))
                if r.get("participant_id", "").strip()}


DROPPED = read_drop_list()


def status(st: dict, now: float, timeout: float) -> str:
    screen = st.get("screen")
    if screen in AFTER_TASK2:
        return "研究者の判断で除く" if st.get("participant_id") in DROPPED else "使える"
    if screen == "declined":
        return "同意しなかった"
    if now - float(st.get("last_seen") or st.get("issued_at") or 0) < timeout:
        return "受けている"
    if not st.get("admitted") and screen is None:
        return "待機で離れた"
    return "止まった"


def main() -> None:
    cfg = load_config()
    now = time.time()
    timeout = float(cfg.raw.get("experiment", {}).get("heartbeat_timeout_s", 120))
    states = []
    for p in sorted(cfg.state_dir.glob("*.json")):
        try:
            states.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            print(f"（読めない状態のファイル: {p.name}）")
    real = [s for s in states if not s.get("is_test")]
    tests = [s for s in states if s.get("is_test")]
    by = collections.defaultdict(list)
    for s in real:
        by[status(s, now, timeout)].append(s)
    usable = by["使える"]

    print(f"いま: {time.strftime('%Y-%m-%d %H:%M')}　（状態のフォルダ: {cfg.state_dir.name}）")
    print(f"受け付けた人（同意して割り振った人）: {len(real)}人")
    print(f"  ★分析に使える（課題2を終えた）: {len(usable)}人"
          f"（そのうち最後まで: {sum(s.get('screen') == 'end' for s in usable)}人）")
    if by["研究者の判断で除く"]:
        print(f"  課題2を終えたが、研究者の判断で除く: {len(by['研究者の判断で除く'])}人"
              f"（{'、'.join(s['participant_id'] for s in by['研究者の判断で除く'])}。理由は 09_判断の記録/分析から除く人.csv）")
    print(f"  いま受けている: {len(by['受けている'])}人")
    print(f"  待機の画面で離れた（実験は始めていない）: {len(by['待機で離れた'])}人")
    print(f"  実験の途中で止まった: {len(by['止まった'])}人")
    if by["止まった"]:
        where = collections.Counter(WHERE.get(s.get("screen"), str(s.get("screen"))) for s in by["止まった"])
        print("    止まった画面: " + "、".join(f"{k} {v}人" for k, v in where.most_common()))
    if by["同意しなかった"]:
        print(f"  同意しなかった: {len(by['同意しなかった'])}人")
    withdrawn = [s for s in real if s.get("withdrawal_requested")]
    if withdrawn:
        print(f"  データの取り消しを申し出た: {len(withdrawn)}人（研究者が対応する）")

    print("\n分析に使える人の内訳:")
    c = collections.Counter((s.get("condition"), "".join(s.get("cafe_order") or [])) for s in usable)
    for cond, name in (("none", "メモリなし"), ("other", "他人のメモリ")):
        print(f"  {name}: {sum(v for (k, _), v in c.items() if k == cond)}人"
              f"（A→B {c.get((cond, 'AB'), 0)}人、B→A {c.get((cond, 'BA'), 0)}人）")
    mem = collections.Counter(s.get("memory_blind") or s.get("memory_id") for s in usable if s.get("condition") == "other")
    if mem:
        print("  他人のメモリの内訳: " + "、".join(f"{k} {v}人" for k, v in sorted(mem.items())))
    if cfg.experiment_name == "実験2":  # 2026-12-01：コミュニティと、以前の参加の答え（人数だけ）
        names = {"1": "①新しい", "2": "②実験1から流入の可能性", "0": "印なし"}
        com = collections.Counter(s.get("community", "0") for s in usable)
        print("  コミュニティ: " + "、".join(f"{names.get(k, k)} {v}人" for k, v in sorted(com.items())))
        past = collections.Counter(next((a.get("funnel_past_similar") for a in (s.get("answers") or {}).values()
                                         if "funnel_past_similar" in a), "（未回答）") for s in usable)
        print("  以前の参加: " + "、".join(f"{k} {v}人" for k, v in past.most_common()))
    else:
        blocks = collections.Counter(str(s.get("block")) for s in usable)
        print(f"  4人の区切りが全員そろった数: {sum(v == 4 for v in blocks.values())}区切り")

    try:
        with cfg.assignment_file.open(encoding="utf-8") as f:
            n_rows = sum(1 for _ in csv.DictReader(ln for ln in f if not ln.startswith("#")))
        used = {s["participant_id"] for s in states}
        print(f"\n割り付け表: {n_rows}行のうち、残り {n_rows - len([s for s in real if s['participant_id'] in used])}行")
    except OSError:
        print("\n割り付け表が読めません")
    if tests:
        print(f"（テストの人 {len(tests)}人は数に入れていません）")


if __name__ == "__main__":
    main()
