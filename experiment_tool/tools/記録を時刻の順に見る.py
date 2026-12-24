"""1人の参加者の記録（生データ）を、時刻の順に、人が読める形で並べる。筆者が動かす。

ねらい（2026-11-18）：画面の録画（参加者がどうPCを動かしたか）と、実験の道具が書いた記録が合っているかを、
目で見比べるため。生データは読むだけで、書き換えない。

時刻は日本時間（記録は世界標準時で書いてある）。「経過」は、その人の最初の操作（URLを開いた時）からの時間。
録画の時計と、このPCの時計はずれていることがあるので、録画の中で同じ出来事（たとえば同意を押した瞬間）を
1つ見つけて合わせ、そこからの差で見比べるとよい。

使い方（A-2_パイロット版 のフォルダで）:
    uv run python tools/記録を時刻の順に見る.py --参加者 T001
    uv run python tools/記録を時刻の順に見る.py --参加者 T001 --出力 ~/Desktop/T001の記録.md   # ファイルにも書く
    uv run python tools/記録を時刻の順に見る.py --一覧      # 記録のある参加者IDの一覧だけを出す
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import load_config  # noqa: E402

JST = timezone(timedelta(hours=9))
SCREEN_NAMES = {
    "consent": "同意", "tutorial": "使い方の練習", "practice": "練習", "task1_intro": "課題1の準備", "task1": "課題1",
    "break": "休憩", "task2_intro": "課題2の準備", "task2": "課題2", "conf1": "質問（課題1の自信）", "conf2": "質問（課題2の自信）", "funnel1": "質問（じょうご1）",
    "funnel2": "質問（じょうご2）", "funnel3": "質問（じょうご3）", "post": "質問", "pre": "質問", "debrief": "種明かし", "end": "終わり",
    "waiting": "待機", "declined": "同意しない",
}
SKIP_KEYS = {"ts", "participant_id", "run_id", "event", "settings", "condition", "memory_id", "cafe_order", "screen",
             "task", "cafe", "task_memory", "cafe_image", "phase", "is_test"}


def load_titles(m4a: Path) -> dict[str, str]:
    """曲のID → 「曲名 / 歌手名」。"""
    out: dict[str, str] = {}
    p = m4a / "id_information.csv"
    if not p.exists():
        return out
    with p.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["id"]] = f"{r['song']} / {r['artist']}"
    return out


def songs(ids: Any, titles: dict[str, str]) -> str:
    if isinstance(ids, str):
        ids = [x for x in ids.split("|") if x]
    return "、".join(f"「{titles.get(i, i)}」" for i in (ids or []))


def describe(r: dict[str, Any], titles: dict[str, str]) -> str:
    """出来事を一言にする。知らない出来事は、中身をそのまま短く並べる。"""
    e = r["event"]
    if e == "session_start":
        return f"記録の始まり（条件 {r.get('condition')}、メモリ {r.get('memory_id') or 'なし'}、カフェの順 {''.join(r.get('cafe_order') or [])}）"
    if e == "opened":
        return "URLを開いた"
    if e == "waiting":
        return f"待機の画面になった（そのとき受けている人 {r.get('active')}人）"
    if e == "admitted":
        return f"順番が来た（待った {r.get('waited_s')}秒）"
    if e == "screen_enter":
        return f"画面に入った：{SCREEN_NAMES.get(r.get('screen'), r.get('screen'))}"
    if e == "screen_exit":
        return f"画面を出た（その画面にいた {r.get('duration_s')}秒）"
    if e == "consent":
        return "同意した" if r.get("agree") else "同意しなかった"
    if e == "chat_user":
        return f"参加者が書いた{'（練習の台本）' if r.get('scripted') else ''}：「{r.get('text', '')}」"
    if e == "ai_prewarm":
        return f"（裏で）AIに指示を先に読ませた {r.get('gen_s')}秒"
    if e in ("ai_reply", "scripted_reply"):
        head = "AIの答え" if e == "ai_reply" else "練習の決まった答え"
        extra = ""
        if e == "ai_reply":
            calls = r.get("calls") or []
            backends = sorted({c.get("backend", "?") for c in calls}) if calls else []
            extra = (f"（発言から {r.get('total_s', '?')}秒{'、' + '・'.join(backends) if backends else ''}"
                     f"{'、点検で止めた ' + str(r.get('blocked_count')) + '回' if r.get('blocked_count') else ''}"
                     f"{'、画面を移ったあとに届いた' if r.get('arrived_after_screen_change') else ''}）")
        return f"{head}{extra}：「{r.get('shown_text', '')}」 出した5曲（画面の順）：{songs(r.get('cards'), titles)}"
    if e == "ai_error":
        return f"AIの答えを作れなかった：{r.get('error')}"
    if e == "leak_blocked":
        return f"（裏で）AIの一文を点検で止めた回 {r.get('blocked_count')}"
    if e == "pick":
        verb = {"add": "選んだ", "remove": "外した"}.get(r.get("action"), r.get("action"))
        how = {"button": "ボタンで", "drag": "引っぱって"}.get(r.get("how"), r.get("how") or "")
        pos = f"、左から{r.get('display_position')}番目" if r.get("display_position") else ""
        return f"曲を{how}{verb}：{songs([r.get('song_id')], titles)}（{r.get('first_seen') or ''}{pos}。選んでいる曲 {len(r.get('picks_after') or [])}曲）"
    if e == "listen":
        verb = {"play": "試聴を始めた", "pause": "試聴を止めた", "ended": "試聴が最後まで流れた", "stop": "試聴が止まった（ほかの曲を押したなど）",
                "error": "試聴できなかった"}.get(r.get("action"), r.get("action"))
        heard = f"（聴いた {r.get('listened_s')}秒）" if r.get("listened_s") is not None and r.get("action") != "play" else ""
        return f"{verb}：{songs([r.get('song_id')], titles)}{heard}"
    if e == "copy":  # 2026-11-18〜：カードのコピーのボタン
        where = {"proposal": "提案のカードから", "tray": "選んだ曲の欄から"}.get(r.get("where"), "")
        return f"曲名をコピーした{'' if r.get('copied', True) else '（コピーに失敗）'}：{songs([r.get('song_id')], titles)}（{where}）"
    if e == "time_up":
        return f"時間になった（選んでいる曲 {r.get('n_picks')}曲）"
    if e == "decided":
        return f"「終了」を押した（選んだ曲 {r.get('n_picks')}曲）"
    if e == "grace_over":
        return f"時間を過ぎたので次へ進めた（選んだ曲 {r.get('n_picks')}曲）"
    if e == "final_selection":
        return f"最後に選んだ曲：{songs([p.get('song_id') for p in r.get('picks', [])], titles)}"
    if e == "answers":
        return f"質問に答えた（{r.get('part')}）：{json.dumps(r.get('answers', {}), ensure_ascii=False)}"
    if e == "withdrawal_request":
        return "取り消しを申し出た"
    if e == "mobile_blocked":
        return "スマホなので止めた"
    rest = {k: v for k, v in r.items() if k not in SKIP_KEYS}
    return f"{e}：{json.dumps(rest, ensure_ascii=False)[:300]}"


def main() -> None:
    ap = argparse.ArgumentParser(description="1人の記録を時刻の順に並べる（研究者が見比べる用）")
    ap.add_argument("--参加者", help="参加者ID（例：T001）")
    ap.add_argument("--フォルダ", type=Path, help="生データのフォルダ（なければ 設定.toml の raw_log_dir）")
    ap.add_argument("--出力", type=Path, help="同じものを Markdown のファイルにも書く")
    ap.add_argument("--一覧", action="store_true", help="記録のある参加者IDの一覧だけを出す")
    args = ap.parse_args()
    cfg = load_config()
    folder = args.フォルダ or cfg.raw_log_dir
    files = sorted(folder.glob("*.jsonl"))
    if args.一覧 or not args.参加者:
        ids: dict[str, int] = defaultdict(int)
        for f in files:
            ids[f.name.split("_")[0]] += 1
        print(f"記録のある参加者（{folder}）：")
        for pid, n in sorted(ids.items()):
            print(f"  {pid}（ファイル {n}）")
        if not args.参加者:
            print("\n--参加者 T001 のように1人を指定してください")
        return
    mine = [f for f in files if f.name.split("_")[0] == args.参加者]
    if not mine:
        sys.exit(f"{args.参加者} の記録がありません（{folder}）")
    rows: list[dict[str, Any]] = []
    for f in mine:  # サーバーを起動し直すと、同じ人でもファイルが分かれる
        with f.open(encoding="utf-8") as fh:
            rows += [json.loads(ln) for ln in fh if ln.strip()]
    rows.sort(key=lambda r: r["ts"])
    titles = load_titles(cfg.music4all_dir)
    t0 = next((datetime.fromisoformat(r["ts"]) for r in rows if r["event"] == "opened"), datetime.fromisoformat(rows[0]["ts"]))
    lines = [f"# {args.参加者} の記録（時刻の順）", "",
             f"- ファイル：{', '.join(f.name for f in mine)}",
             f"- 時刻は日本時間。経過は最初に URL を開いた時（{t0.astimezone(JST):%Y-%m-%d %H:%M:%S}）から", "",
             "| 時刻 | 経過 | 画面 | 出来事 |", "|---|---|---|---|"]
    for r in rows:
        t = datetime.fromisoformat(r["ts"])
        el = (t - t0).total_seconds()
        sign = "-" if el < 0 else ""
        el = abs(el)
        screen = SCREEN_NAMES.get(r.get("screen"), r.get("screen") or "")
        text = describe(r, titles).replace("|", "｜").replace("\n", " ")
        lines.append(f"| {t.astimezone(JST):%H:%M:%S.%f}"[:-3] + f" | {sign}{int(el // 60):02d}:{el % 60:06.3f} | {screen} | {text} |")
    out = "\n".join(lines) + "\n"
    print(out)
    if args.出力:
        args.出力.expanduser().write_text(out, encoding="utf-8")
        print(f"書き出し：{args.出力}")


if __name__ == "__main__":
    main()
