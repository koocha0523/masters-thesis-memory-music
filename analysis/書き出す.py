"""生データ（1行1件の JSON Lines）を、表計算ソフトで開ける表（CSV）に書き出す。

データの流れ（全体）：`../../../04_実験/実験1_記憶の入れ替え/00_計画/データの流れ.md`
  生データ（05_生データ/。読むだけ）→ この道具 → 表（書き出し先）→ 本番の分析.py → 結果

決まり（3つだけ）：
1. 書き出すのは、同意して、取り消しを申し出ていない人だけ。試しのURL（is_test）の人も書き出さない（--試しも含める で含める）。
   途中でやめた人（課題2を終えていない人）は書き出し、参加者.csv の excluded を 1 にする（分析では使わない。人数は報告する）。
2. 書いた文（参加者の発言、AIの答えの文、AIの検索の言葉）は、ふつうの表には入れない。--文を含める のときだけ
   `文あり/` に書く（Git に入れない。名前など個人が分かる所を消してから、メモリそのものは入っていない）。
3. 表の列と説明は、このファイルの TABLES の1か所だけで決める。`列の説明.md` もそこから自動で作る。

使い方（このフォルダで）:
    uv run python 書き出す.py --記録 <生データのフォルダ> --出力 <書き出し先> [--曲の情報 <Music4All のフォルダ>] [--文を含める] [--試しも含める]
出力：表9つ、`列の説明.md`、`書き出しの記録.md`（いつ・何を読み・何人・何行書いたか）。画面には件数だけ出す。
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

P = ("participant_id", "参加者ID")
TASK = ("task", "課題。practice＝練習、task1＝課題1、task2＝課題2")
TS = ("ts", "記録の時刻（世界標準時。日本時間は +9時間）")
T_TASK = ("t_task_s", "その課題の画面に入ってからの秒数")
SONG = [("artist", "歌手名（--曲の情報 のときだけ）"), ("song", "曲名（--曲の情報 のときだけ）")]

TABLES: dict[str, dict[str, Any]] = {
    "participants": {"file": "参加者.csv", "row": "参加者1人", "cols": [
        P, ("condition", "条件。none＝課題2もメモリなし、other＝課題2で別の人のメモリ"),
        ("memory_id", "課題2で入れたメモリのID（メモリの文章は入れない。none の人は空）"),
        ("cafe_order", "カフェの順番（例 A>B ＝課題1が A、課題2が B）"), ("block", "割り付けのブロック"),
        ("image_task1", "課題1で見せた絵（ファイル名:中身の指紋）"), ("image_task2", "課題2で見せた絵"),
        ("excluded", "分析で使わないか（1＝使わない、0＝使う）"), ("exclude_reason", "使わない理由（unfinished＝課題2を終えていない。ほかの印＝研究者の判断で除いた人。印の意味は 09_判断の記録/分析から除く人.csv）"),
        ("heard_before", "質問2の答え（この実験の内容を事前に聞いていたか）"),
        ("experiment", "どの実験か（実験1／実験2。2026-12-01 追加）"),
        ("memory_blind", "課題2で入れたメモリの伏せた番号（実験2だけ。例 M5。実験2では memory_id は空）"),
        ("community", "どの案内のURLから来たか（実験2だけ。1＝①新しいコミュニティ、2＝②実験1から流入の可能性があるコミュニティ、0＝印なし）"),
        ("past_participation", "じょうご型の最後の問いの答え（実験2だけ。同じような実験に以前参加したことがあるか）"),
        ("waited_s", "入口で待った秒数"), ("browser", "ブラウザとOSの種類")]},
    "screens": {"file": "画面.csv", "row": "画面に1回入って出るまで", "cols": [
        P, ("seq", "その人の中で何番目の画面か"), ("screen", "画面の名前（consent＝同意、practice＝練習、task1_intro＝課題1の準備 など）"),
        ("entered_at", "入った時刻"), ("exited_at", "出た時刻"), ("duration_s", "いた秒数"),
        ("exit_reason", "出た理由（started＝始めるを押した、decided＝終了を押した、grace_timeout＝延長の時間切れ など）")]},
    "messages": {"file": "発言.csv", "row": "参加者の発言1つ（文は 文あり/発言_文.csv）", "cols": [
        P, TASK, ("turn", "その課題で何回目の発言か"), TS, T_TASK, ("n_chars", "文字数")]},
    "ai_replies": {"file": "AIの答え.csv", "row": "AIの答え1つ（文は 文あり/AIの答え_文.csv）", "cols": [
        P, TASK, ("turn", "何回目の答えか（発言の turn と同じ番号）"), TS, T_TASK,
        ("n_cards", "出した曲の数（0＝曲を探さない返事）"), ("n_chars", "答えの文の文字数"),
        ("search_rule", "検索するかを決めた道（AIの記録のまま）"), ("total_s", "送ってから答えが届くまでの秒数"),
        ("backend", "答えを作ったAI（llama-server か ollama）"), ("fallback_used", "決まった文に差し替えたか（1＝はい）")]},
    "shown_songs": {"file": "見せた曲.csv", "row": "AIが見せた曲1つ", "cols": [
        P, TASK, ("turn", "何回目の答えか"), ("position", "左からの位置（1〜5。並べ方は毎回無作為）"), ("song_id", "曲のID（Music4All）"), *SONG]},
    "pick_actions": {"file": "選ぶ操作.csv", "row": "曲を選ぶ・外す1回", "cols": [
        P, TASK, TS, T_TASK, ("action", "add＝選んだ、remove＝外した"), ("how", "button＝追加する・削除する、drag＝ドラッグ（11/17 より前は空）"),
        ("song_id", "曲のID"), ("display_position", "その曲が見せられた位置（1〜5）"), *SONG]},
    "final_picks": {"file": "最後の曲.csv", "row": "課題の終わりに選んでいた曲1つ", "cols": [
        P, TASK, ("slot", "選んだ曲の欄の何番目か（1〜8）"), ("song_id", "曲のID"), *SONG]},
    "listens": {"file": "試聴.csv", "row": "試聴の出来事1つ", "cols": [
        P, TASK, TS, T_TASK, ("song_id", "曲のID"), ("action", "play＝再生、pause＝止めた、stop＝ほかへ移った、ended＝最後まで、error＝再生できなかった"),
        ("listened_s", "その再生で聴いた秒数（飛ばした分は数えない）")]},
    "answers": {"file": "回答.csv", "row": "質問の答え1つ", "cols": [
        P, ("question_id", "質問のID（文面/質問.toml の id）"), ("answer", "答え")]},
}
TEXT_TABLES = {
    "messages_text": {"file": "文あり/発言_文.csv", "row": "★発言の文（個人が分かる所を消してから見せる・公開する）", "cols": [P, TASK, ("turn", "何回目の発言か"), ("text", "発言の文")]},
    "replies_text": {"file": "文あり/AIの答え_文.csv", "row": "★AIの答えの文（個人が分かる所を消してから見せる・公開する）", "cols": [
        P, TASK, ("turn", "何回目の答えか"), ("text", "答えの文"), ("queries", "AIが書いた検索の言葉（｜で区切る）")]},
}


def epoch(ts: str) -> float:
    return datetime.fromisoformat(ts).timestamp()


def browser_kind(ua: str) -> str:
    os_ = "Mac" if "Macintosh" in ua else "Windows" if "Windows" in ua else "その他"
    for key, name in (("Edg/", "Edge"), ("Chrome/", "Chrome"), ("Firefox/", "Firefox"), ("Safari/", "Safari")):
        if key in ua:
            return f"{name} / {os_}"
    return f"その他 / {os_}"


DEFAULT_DROP_LIST = Path(__file__).resolve().parents[3] / "04_実験" / "実験1_記憶の入れ替え" / "09_判断の記録" / "分析から除く人.csv"


def read_drop_list(path: Path | None) -> dict[str, str]:
    """筆者の判断で除く人。{参加者ID: exclude_reason}。ファイルがなければ空"""
    if path is None or not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(ln for ln in f if not ln.startswith("#"))
        return {r["participant_id"].strip(): r["exclude_reason"].strip() for r in rows if r.get("participant_id", "").strip()}


def build(pid: str, recs: list[dict[str, Any]], songs: dict[str, tuple[str, str]],
          drop_list: dict[str, str] | None = None) -> dict[str, list[dict[str, Any]]]:
    """1人分の記録（時刻の順）から、表の行を作る。"""
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    start: dict[str, float] = {}       # 課題の画面に入った時刻
    turn: dict[str, int] = defaultdict(int)
    reply: dict[str, int] = defaultdict(int)
    images: dict[str, str] = {}
    info = {"heard_before": "", "past_participation": "", "waited_s": "", "browser": ""}

    def tt(r: dict[str, Any]) -> str:
        s = start.get(r.get("task", ""))
        return "" if s is None else f"{epoch(r['ts']) - s:.3f}"

    def song(sid: str) -> dict[str, str]:
        a, s = songs.get(sid, ("", ""))
        return {"artist": a, "song": s}

    for r in recs:
        e, task = r["event"], r.get("task", "")
        if task and r.get("cafe_image"):
            images[task] = r["cafe_image"]
        if e == "opened":
            info["browser"] = browser_kind(r.get("user_agent", ""))
        elif e == "admitted":
            info["waited_s"] = r.get("waited_s", "")
        elif e == "screen_enter":
            if r.get("screen") in ("practice", "task1", "task2"):
                start[r["screen"]] = epoch(r["ts"])
            out["screens"].append({"participant_id": pid, "seq": len(out["screens"]) + 1, "screen": r.get("screen"), "entered_at": r["ts"]})
        elif e == "screen_exit":
            for s in reversed(out["screens"]):
                if s["screen"] == r.get("screen") and "exited_at" not in s:
                    s.update(exited_at=r["ts"], duration_s=r.get("duration_s", ""), exit_reason=r.get("reason", ""))
                    break
        elif e == "chat_user":
            turn[task] += 1
            out["messages"].append({"participant_id": pid, "task": task, "turn": turn[task], "ts": r["ts"], "t_task_s": tt(r), "n_chars": len(r.get("text", ""))})
            out["messages_text"].append({"participant_id": pid, "task": task, "turn": turn[task], "text": r.get("text", "")})
        elif e in ("ai_reply", "scripted_reply"):
            reply[task] += 1
            cards = r.get("cards") or []
            out["ai_replies"].append({
                "participant_id": pid, "task": task, "turn": reply[task], "ts": r["ts"], "t_task_s": tt(r), "n_cards": len(cards),
                "n_chars": len(r.get("shown_text", "")), "search_rule": r.get("search_rule", "scripted" if e == "scripted_reply" else ""),
                "total_s": r.get("total_s", ""), "backend": "+".join(sorted({c.get("backend", "") for c in r.get("calls") or [] if c.get("backend")})),
                "fallback_used": int(bool(r.get("fallback_used")))})
            out["replies_text"].append({"participant_id": pid, "task": task, "turn": reply[task], "text": r.get("shown_text", ""),
                                        "queries": "｜".join(q for q in r.get("search_plan") or [] if q)})
            for pos, sid in enumerate(cards, 1):
                out["shown_songs"].append({"participant_id": pid, "task": task, "turn": reply[task], "position": pos, "song_id": sid, **song(sid)})
        elif e == "pick":
            sid = r.get("song_id", "")
            out["pick_actions"].append({"participant_id": pid, "task": task, "ts": r["ts"], "t_task_s": tt(r), "action": r.get("action", ""),
                                        "how": r.get("how", ""), "song_id": sid, "display_position": r.get("display_position", ""), **song(sid)})
        elif e == "final_selection":
            out["final_picks"] = [x for x in out["final_picks"] if x["task"] != task]  # 同じ課題が2回あれば、最後を使う
            for slot, p in enumerate(r.get("picks") or [], 1):
                out["final_picks"].append({"participant_id": pid, "task": task, "slot": slot, "song_id": p.get("song_id", ""), **song(p.get("song_id", ""))})
        elif e == "listen":
            out["listens"].append({"participant_id": pid, "task": task, "ts": r["ts"], "t_task_s": tt(r), "song_id": r.get("song_id", ""),
                                   "action": r.get("action", ""), "listened_s": r.get("listened_s", "")})
        elif e == "answers":
            for qid, ans in (r.get("answers") or {}).items():
                out["answers"].append({"participant_id": pid, "question_id": qid, "answer": ans})
                if qid == "funnel_heard_before":
                    info["heard_before"] = ans
                if qid == "funnel_past_similar":  # 実験2で足した問い（2026-12-01）
                    info["past_participation"] = ans
    finished = any(r["event"] == "screen_exit" and r.get("screen") == "task2" for r in recs)
    reason = "" if finished else "unfinished"
    if finished and pid in (drop_list or {}):  # 課題2を終えていても、筆者の判断で除く人（分析から除く人.csv）
        reason = drop_list[pid]
    first = recs[0]
    out["participants"].append({
        "participant_id": pid, "condition": first.get("condition", ""), "memory_id": first.get("memory_id") or "",
        "cafe_order": ">".join(first.get("cafe_order") or []), "block": first.get("block", ""),
        "image_task1": images.get("task1", ""), "image_task2": images.get("task2", ""),
        "excluded": int(bool(reason)), "exclude_reason": reason,
        "experiment": first.get("experiment") or "実験1", "memory_blind": first.get("memory_blind") or "",
        "community": first.get("community") or "", **info})
    return out


def write_csv(path: Path, cols: list[tuple[str, str]], rows: list[dict[str, Any]], drop: set[str]) -> int:
    names = [c for c, _ in cols if c not in drop]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # 表計算ソフトで日本語が化けないよう BOM つき
        w = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in names} for r in rows)
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="生データを表に書き出す")
    ap.add_argument("--記録", required=True, type=Path)
    ap.add_argument("--出力", required=True, type=Path)
    ap.add_argument("--曲の情報", type=Path)
    ap.add_argument("--文を含める", action="store_true")
    ap.add_argument("--試しも含める", action="store_true")
    ap.add_argument("--除く人", type=Path, default=DEFAULT_DROP_LIST,
                    help="研究者の判断で除く人の表（既定：04_実験/実験1_記憶の入れ替え/09_判断の記録/分析から除く人.csv）")
    a = ap.parse_args()
    drop_list = read_drop_list(a.除く人)

    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    files = sorted(a.記録.glob("*.jsonl"))
    for p in files:
        for line in p.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                by[r["participant_id"]].append(r)
    songs: dict[str, tuple[str, str]] = {}
    if a.曲の情報:
        with (a.曲の情報 / "id_information.csv").open(encoding="utf-8", newline="") as f:
            songs = {r["id"]: (r["artist"], r["song"]) for r in csv.DictReader(f, delimiter="\t")}

    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped = {"取り消しの申し出": 0, "同意しなかった・同意の前に閉じた": 0, "試しのURL": 0}
    for pid, recs in sorted(by.items()):
        recs.sort(key=lambda r: r["ts"])
        if any(r["event"] == "withdrawal_request" for r in recs):
            skipped["取り消しの申し出"] += 1
            continue
        if not any(r["event"] == "consent" and r.get("agree") for r in recs):
            skipped["同意しなかった・同意の前に閉じた"] += 1
            continue
        if recs[0].get("is_test") and not a.試しも含める:
            skipped["試しのURL"] += 1
            continue
        for k, rows in build(pid, recs, songs, drop_list).items():
            tables[k].extend(rows)

    drop = set() if a.曲の情報 else {"artist", "song"}
    todo = {**TABLES, **(TEXT_TABLES if a.文を含める else {})}
    counts = {t["file"]: write_csv(a.出力 / t["file"], t["cols"], tables.get(k, []), drop) for k, t in todo.items()}

    book = ["# 列の説明", "", "`書き出す.py` が自動で作る（説明を直すときは、道具の TABLES を直す）。", ""]
    for t in todo.values():
        book += [f"## {t['file']}", "", f"1行：{t['row']}", "", "| 列 | 意味 |", "|---|---|"]
        book += [f"| `{c}` | {d} |" for c, d in t["cols"] if c not in drop] + [""]
    (a.出力 / "列の説明.md").write_text("\n".join(book), encoding="utf-8")

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
    n_out = len(tables["participants"])
    n_ex = sum(1 for r in tables["participants"] if r["excluded"])
    n_unf = sum(1 for r in tables["participants"] if r["exclude_reason"] == "unfinished")
    by_judge = [f"{r['participant_id']}（{r['exclude_reason']}）" for r in tables["participants"]
                if r["excluded"] and r["exclude_reason"] != "unfinished"]
    log =["# 書き出しの記録", "",
           f"- 書き出した時刻：{datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}",
           f"- 読んだ生データ：`{a.記録}`（{len(files)}ファイル、{len(by)}人）",
           f"- 道具の版（Git）：{commit}",
           f"- 指定：文を含める={a.文を含める}、試しも含める={a.試しも含める}、曲の情報={'あり' if a.曲の情報 else 'なし'}",
           "- 書き出さなかった人：" + "、".join(f"{k} {v}人" for k, v in skipped.items()),
           f"- 書き出した人：{n_out}人（うち excluded=1 の {n_ex}人は分析では使わない："
           f"課題2を終えていない人 {n_unf}人、研究者の判断で除いた人 {len(by_judge)}人"
           + (f"＝{'、'.join(by_judge)}" if by_judge else "") + "）",
           f"- 研究者の判断で除く人の表：`{a.除く人}`（{len(drop_list)}人）", "",
           "| 表 | 行数 |", "|---|---|"] + [f"| {f} | {n} |" for f, n in counts.items()] + [
           "", "## 読んだファイル", ""] + [f"- {p.name}" for p in files]
    (a.出力 / "書き出しの記録.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"生データ {len(files)}ファイル・{len(by)}人 → 書き出した人 {n_out}人（分析で使わない {n_ex}人）。書き出さなかった人："
          + "、".join(f"{k} {v}人" for k, v in skipped.items()))
    for f, n in counts.items():
        print(f"  {f}: {n}行")
    return 0


if __name__ == "__main__":
    sys.exit(main())
