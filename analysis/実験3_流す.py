"""実験3：曖昧／はっきりした頼み × メモリなし／M05 の AI だけの試しを流す（2026-12-16）。

  計画　：流す順の表（800行）を、決まったくじ（20261216）で作る。流す前に固めた。
  流す　：研究室のPCで、表の順に1回ずつ AI に頼み、1回1行の完全な記録を書く。止まっても、もう一度動かせば続きから。

AI のやり取りは、実験のサーバーと同じ `app/assistant.py` の Assistant.turn をそのまま呼ぶ（設定は `設定_実験2.toml`）。
この道具が自分で書いた AI の手順はない（検索の言葉を書かせる→曲の倉庫を検索→番号で5曲を選ばせる→説明→点検、はすべて実験の道具のもの）。

実験2の参加者の「課題の1回目」と違うのは、次の3つだけ：
  1. 乱数の種を回ごとに変える（42、1〜19）。実験の種は 42 に固定で、同じ文ならほぼ同じ答えが返るため
  2. 説明の文を少しずつ画面に出す仕組み（stream）を使わない。画面がないため。検索の言葉と5曲は、説明より前に決まる
  3. 頼みの文は参加者の発言ではなく、筆者が決めた文例（`01_刺激/頼みの文例.md`）
そろえるもの：AI のモデル・指示文・決まった文・生成の設定（種を除く）・曲の倉庫（音のある曲だけ）・点検の決まり・メモリ。
課題の1回目なので、前の会話・選んだ曲の知らせ・除く曲はない（サーバーでも1回目は空）。
M05 は、実験2のサーバーと同じく、伏せた番号 M5 → 対応表 → メモリの置き場所 で読む。

記録（Git に入れない）：
  05_生データ/本番/始めの控え.json   … 実験2の記録の頭書きと同じ欄（AI・指示文・曲の倉庫など）。メモリは指紋と更新日時だけ
  05_生データ/本番/文あり/記録.jsonl … 1回1行。AI に渡したもの・返ってきたもの・数。各行に前の行の指紋を入れる
  05_生データ/本番/動いた記録.log    … 画面に出した進み具合（AI の文・検索の言葉は出さない）

使い方（分析の道具のフォルダで）：
  計画：uv run python 実験3_流す.py 計画 [--組 7つのメモリ]
  流す：uv run --project ../../../03_プロトタイプ/検討中/A-2_パイロット版 python 実験3_流す.py 流す [--組 7つのメモリ] [--最大 8]
  作り物で確かめる：同じ命令に --作り物 --出力先 <フォルダ>

組（2026-12-16 昼に足した。`実験3_共通.py` の 組たち）：
  M05          … はじめの 800回（メモリなし／M05）。--組 を書かなければこれ。記録は 05_生データ/本番/
  7つのメモリ  … ほかの7つのメモリ（伏せた番号 M1〜M4・M6〜M8）の 2,800回。記録は 05_生データ/本番_7つのメモリ/
                 メモリなしの回は流さない（M05 の組のものを共通に使う）
  なしの確かめ … M05 の組のメモリなしの回を、言い方ごとに1回ずつ（20回）流し直す。使い回してよいかを見るため
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import json
import logging
import random
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import 実験3_共通 as c

logger = logging.getLogger("実験3")
くじの種 = 20261216


# ───────────────────────── 計画 ─────────────────────────

def 計画(名: str) -> None:
    """流す順の表を作る。組ごとに作り方が違う（下）。どれもくじで、くじの種は 組たち に書いてある。"""
    g = c.組たち[名]
    文例 = c.文例を読む()
    if 名 == "M05":
        行 = _計画_M05(文例)
    elif 名 == "7つのメモリ":
        行 = _計画_7つ(文例, g)
    else:
        行 = _計画_なしの確かめ(文例, g)
    g.流す順.parent.mkdir(parents=True, exist_ok=True)
    tmp = g.流す順.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(行[0]))
        w_.writeheader()
        w_.writerows(行)
    if g.流す順.exists() and g.流す順.read_bytes() != tmp.read_bytes():
        tmp.unlink()
        raise SystemExit("流す順の表がすでにあり、中身が違います。上書きしません（固めた表は変えない）")
    tmp.replace(g.流す順)
    logger.info("流す順（%s）：%d回 → %s（指紋 %s）", 名, len(行), g.流す順, c.ファイルの指紋(g.流す順)[:16])


def _計画_7つ(文例: dict, g: c.組) -> list[dict]:
    """7つのメモリ。種ごとのかたまりで流す（かたまりの順はくじ）。かたまりの中は、言い方の順をくじで決め、
    1つの言い方・1つの種で7つのメモリを続けて流す（メモリの順もくじ）。
    種ごとにまとめるのは、もし締切までに流し終わらなくても、終わった種のぶんは、どの言い方・どのメモリも同じ数そろうようにするため。"""
    rng = random.Random(g.くじの種)
    種の順 = list(c.種たち)
    rng.shuffle(種の順)
    行: list[dict] = []
    k = 0
    for s in 種の順:
        言い方たち = sorted(文例)
        rng.shuffle(言い方たち)
        for w in 言い方たち:
            k += 1
            条 = list(g.条件たち)
            rng.shuffle(条)
            v = 文例[w]
            for j, 条件 in enumerate(条, 1):
                行.append({"番号": len(行) + 1, "組": k, "組の中の順": j, "頼みの種類": v.種類, "言い方": w,
                          "カフェ": v.カフェ, "種": s, "条件": 条件})
    return 行


def _計画_なしの確かめ(文例: dict, g: c.組) -> list[dict]:
    """なしの確かめ。言い方ごとに、種をくじで1つ選び、メモリなしを1回流し直す（20回。並びもくじ）。"""
    rng = random.Random(g.くじの種)
    選んだ = [(w, rng.choice(c.種たち)) for w in sorted(文例)]
    rng.shuffle(選んだ)
    return [{"番号": i, "組": i, "組の中の順": 1, "頼みの種類": 文例[w].種類, "言い方": w, "カフェ": 文例[w].カフェ,
             "種": s, "条件": "なし"} for i, (w, s) in enumerate(選んだ, 1)]


def _計画_M05(文例: dict) -> list[dict]:
    """M05（はじめの 800回。2026-12-16 に固めた表と同じ作り方）。1つの言い方・1つの種で、メモリなしと M05 を組にして続けて流す。
    どちらが先か、組の並びはくじ。"""
    rng = random.Random(くじの種)
    組たち = [(w, s) for w in sorted(文例) for s in c.種たち]
    rng.shuffle(組たち)
    行 = []
    for k, (w, s) in enumerate(組たち, 1):
        順 = ["なし", "M05"] if rng.random() < 0.5 else ["M05", "なし"]
        for j, 条件 in enumerate(順, 1):
            v = 文例[w]
            行.append({"番号": len(行) + 1, "組": k, "組の中の順": j, "頼みの種類": v.種類, "言い方": w,
                      "カフェ": v.カフェ, "種": s, "条件": 条件})
    return 行


# ───────────────────────── AI の呼び出しを記録する ─────────────────────────

class 記録するAI:
    """実験の道具の AI（または作り物）を包み、1回ごとに「渡したもの」と「返ってきたもの」を控える。
    AI への指示（メモリ入り）は、文の代わりに指紋を書く（メモリの文を記録に入れないため）。"""

    def __init__(self, inner: Any, 指示: str) -> None:
        self.inner = inner
        self.指示 = 指示
        self.calls: list[dict[str, Any]] = []

    @property
    def cfg(self) -> Any:
        return self.inner.cfg

    async def chat(self, messages: list[dict[str, Any]], use_tools: bool = True,
                   options: dict[str, Any] | None = None, on_delta=None):
        reply = await self.inner.chat(messages, use_tools=use_tools, options=options, on_delta=on_delta)
        渡した = [{"role": m["role"],
                 "content": (f"（AIへの指示。指紋 {c.指紋(m['content'])[:16]}）"
                             if m["role"] == "system" and m["content"] == self.指示 else m["content"])}
                for m in messages]
        # 送った生成の設定：llm.py と同じ式（設定の generation に、その回だけの上書き options を重ねる）
        self.calls.append({"渡したもの": 渡した, "送った生成の設定": self.inner.cfg.generation | (options or {}),
                           "返事": reply.content,
                           "backend": reply.timing.backend, "切り替えの理由": reply.timing.fallback_reason,
                           "待ち秒": reply.timing.wait_s, "作る秒": reply.timing.gen_s})
        return reply


# ───────────────────────── 準備 ─────────────────────────

def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=c.APP_DIR, capture_output=True, text=True, timeout=20, check=False)
    return r.stdout.strip()


def 部品(作り物: bool, 出力先: Path | None, g: c.組) -> dict[str, Any]:
    """設定・曲の倉庫・AI・指示の組み立て・メモリ（組の条件ごと）を用意する。"""
    sys.path.insert(0, str(c.APP_DIR))
    from app.config import load_config
    from app.memories import MemoryBank
    from app.prompts import PromptBuilder
    from app.services import load_blind_map

    cfg = load_config(c.設定)
    prompts = PromptBuilder(cfg.texts_dir, cfg.songs_to_pick, cfg.songs_per_reply)
    if 作り物:
        import 実験3_作り物 as f
        if 出力先 is None:
            raise SystemExit("作り物で動かすときは --出力先 を指定してください（本番の記録の場所には書かない）")
        catalog, client = f.作り物の倉庫(cfg, require_audio=False), f.作り物のAI(cfg, prompts.fixed)
        メモリの文 = {条件: f"{f.作り物のメモリ}（{b}）" for 条件, b in g.伏せた番号}
        メモリ = {条件: {"伏せた番号": b, "作り物": True} for 条件, b in g.伏せた番号}
    else:
        from app.catalog import Catalog
        from app.llm import LlmClient
        catalog, client = Catalog(cfg, require_audio=True), LlmClient(cfg)   # 実験のサーバーと同じ（音のある曲だけ）
        対応 = load_blind_map(cfg.blind_map_file)
        bank = MemoryBank(cfg.memory_dir)
        更新 = lambda q: datetime.fromtimestamp(q.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        メモリの文, メモリ = {}, {}
        for 条件, b in g.伏せた番号:
            mid = 対応[b]
            メモリの文[条件] = bank.get(mid)
            ファイル = [q for q in cfg.memory_dir.glob("*.txt")
                    if unicodedata.normalize("NFC", q.stem) == unicodedata.normalize("NFC", mid)]
            メモリ[条件] = {"伏せた番号": b, "対応表の指紋": c.ファイルの指紋(cfg.blind_map_file),
                          "メモリの指紋": bank.digest(mid), "メモリの文字数": bank.n_chars(mid),
                          "対応表の更新日時": 更新(cfg.blind_map_file),
                          "メモリのファイルの更新日時": 更新(ファイル[0]) if ファイル else ""}
        # ID と中身は書かない。更新日時は、実験2を始めたあとに変わっていないかを確かめるため
        if len(set(メモリの文.values())) != len(メモリの文):
            raise SystemExit("組の中に、同じ中身のメモリが2つあります。対応表を研究者に確かめてもらってください")
    場所 = 出力先 if 出力先 else c.生データの場所(False, g.名)
    return {"cfg": cfg, "prompts": prompts, "catalog": catalog, "client": client, "メモリの文": メモリの文,
            "メモリ": メモリ, "場所": 場所, "作り物": 作り物, "組": g}


async def 控えを作る(p: dict[str, Any]) -> dict[str, Any]:
    """始めの控え。上の段は、実験2のサーバーが起動のたびに記録の頭に書いた欄（app/services.py の header）と同じ名前・同じ作り方。
    下の段は、実験3の道具と材料の指紋（流している途中で変わっていないかを、続きから流すときに確かめる）。"""
    cfg, prompts, cl, cat = p["cfg"], p["prompts"], p["client"], p["catalog"]
    return {
        "作り物": p["作り物"],
        # ── 実験2の頭書きと同じ欄 ──
        "app_commit": _git("rev-parse", "HEAD"),
        "ollama_version": await cl.version(), "model": cfg.model, "model_digest": await cl.model_digest(),
        "generation": cfg.generation, "think": cfg.think, "num_ctx": cfg.num_ctx, "num_parallel": cfg.num_parallel,
        "llama_server": ({k: str(v) for k, v in cfg.llama.__dict__.items()} if cfg.llama else None),
        **prompts.record(),
        "catalog": {"include_terms": list(cfg.include_terms), "exclude_terms": list(cfg.exclude_terms),
                    "n_songs": len(cat.songs), "fingerprint": cat.fingerprint(),
                    "synonyms": cfg.synonyms, "search_limit": cfg.search_limit, "tool_limit": cfg.tool_limit},
        "leakcheck": cfg.raw["leakcheck"], "ai": cfg.raw["ai"],
        # ── 実験3で足したもの ──
        "まだ記録していない手直し": _git("status", "--porcelain", "--", "app", "文面", c.設定.name).splitlines(),
        "実験2の記録の場所": str(cfg.raw_log_dir),
        **({"メモリ": p["メモリ"]["M05"]} if p["組"].名 == "M05" else {"組": p["組"].名, "メモリたち": p["メモリ"]}),
        "指示の指紋": {条件: c.指紋(prompts.build(p["メモリの文"].get(条件, ""))) for 条件 in p["組"].条件たち},
        "種たち": c.種たち,
        "道具の指紋": {q: c.ファイルの指紋(c.HERE / q) for q in ("実験3_流す.py", "実験3_共通.py")},
        "文例の指紋": c.ファイルの指紋(c.文例_toml), "流す順の指紋": c.ファイルの指紋(p["組"].流す順),
        "曲の表の指紋": c.ファイルの指紋(c.曲の表),
    }


# ───────────────────────── 流す ─────────────────────────

def _書く(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


async def 流す(作り物: bool, 出力先: Path | None, 最大: int, やり直す: bool, 名: str) -> None:
    g = c.組たち[名]
    p = 部品(作り物, 出力先, g)
    from app.assistant import Assistant  # 部品() が sys.path を通したあとで読む
    場所, cfg, prompts = p["場所"], p["cfg"], p["prompts"]
    文例, 順 = c.文例を読む(), c.表を読む(g.流す順)
    (場所 / c.文ありの名(作り物)).mkdir(parents=True, exist_ok=True)
    控え_path, 記録_path, log_path = 場所 / "始めの控え.json", 場所 / c.文ありの名(作り物) / "記録.jsonl", 場所 / "動いた記録.log"
    控え = json.loads(json.dumps(await 控えを作る(p), ensure_ascii=False))   # 書いたファイルと同じ形にそろえて比べる（組 → 並び など）
    if 控え_path.exists():
        前の控え = json.loads(控え_path.read_text(encoding="utf-8"))
        違い = [k for k in 控え if 前の控え.get(k) != 控え[k]]
        if 違い:
            raise SystemExit(f"前に始めたときと、次が違います：{違い}。同じ条件で続けられないので止めます")
    else:
        控え_path.write_text(json.dumps({"作った時刻": datetime.now(timezone.utc).isoformat(timespec="seconds"), **控え},
                                       ensure_ascii=False, indent=1), encoding="utf-8")
    最初の前 = c.ファイルの指紋(控え_path)
    記録 = c.記録を読む(記録_path)
    n, 説明 = c.連鎖を確かめる(記録, 最初の前)
    if 説明:
        raise SystemExit(f"記録の指紋が合いません（{説明}）。記録を直さずに、研究者に知らせてください")
    前 = 記録[-1]["この行の指紋"] if 記録 else 最初の前
    最後 = {r["番号"]: r for r in 記録}
    todo = [r for r in 順 if int(r["番号"]) not in 最後 or (やり直す and 最後[int(r["番号"])].get("エラー"))]
    if 最大:
        todo = todo[:最大]
    template = prompts.build(None)
    systems = {条件: prompts.build(p["メモリの文"].get(条件, "")) for 条件 in g.条件たち}
    印 = c.曲の印()
    _書く(log_path, f"== {datetime.now():%Y-%m-%d %H:%M:%S} 始める：残り {len(todo)}回（終わっている回 {len(最後)}）")
    logger.info("残り %d回（全部で %d回、終わっている回 %d）", len(todo), len(順), len(最後))
    for k, row in enumerate(todo, 1):
        v, 種, 条件 = 文例[row["言い方"]], int(row["種"]), row["条件"]
        memory = p["メモリの文"].get(条件, "")
        system = systems[条件]
        p["client"].cfg = dataclasses.replace(cfg, generation={**cfg.generation, "seed": 種})
        rc = 記録するAI(p["client"], system)
        assistant = Assistant(cfg, p["catalog"], rc, prompts)
        t0, 始め = time.monotonic(), datetime.now().isoformat(timespec="seconds")
        try:
            res = await assistant.turn(system=system, template_text=template, history=[], user_text=v.文,
                                       memory=memory, allowed_texts=[v.文], exclude=set(), picks_note="")
            r = {k_: getattr(res, k_) for k_ in ("search_plan", "plan_raw", "search_rule", "tool_calls", "candidates",
                                                 "pick_raw", "ai_order", "cards", "filled_by_program", "attempts",
                                                 "shown_text", "blocked_count", "fallback_used", "had_thinking")}
            エラー = res.error or ""
        except Exception as e:  # noqa: BLE001  1回の失敗で全体を止めない。記録して、あとでやり直せるようにする
            r, エラー = {"search_plan": [], "cards": []}, f"{type(e).__name__}: {e}"[:300]
        数 = 印.数える(r["search_plan"], r["cards"])
        rec = {"番号": int(row["番号"]), "組": int(row["組"]), "組の中の順": int(row["組の中の順"]),
               "頼みの種類": v.種類, "言い方": v.番号, "カフェ": v.カフェ, "頼み": v.文, "条件": 条件, "種": 種,
               "やり直し": int(row["番号"]) in 最後, "始めた時刻": 始め, "終えた時刻": datetime.now().isoformat(timespec="seconds"),
               "秒": round(time.monotonic() - t0, 2), "指示の指紋": c.指紋(system), **r, "エラー": エラー,
               "やり取り": rc.calls, "数": 数, "前の行の指紋": 前}
        rec["この行の指紋"] = c.行の指紋(rec)
        _書く(記録_path, json.dumps(rec, ensure_ascii=False))
        前 = rec["この行の指紋"]
        be = "/".join(sorted({x["backend"] for x in rc.calls})) or "-"
        msg = (f"{k}/{len(todo)}  番号{rec['番号']:>3}  {v.種類:<4} {v.番号} 種{種:>2} {条件:<3}  "
               f"検索にrap {'あり' if 数['検索にrap'] else 'なし'}  hip hop区画 {数['hiphop区画の曲数']}/{数['曲数']}曲  "
               f"{rec['秒']:.1f}秒  {be}{'  エラー：' + エラー.split(':')[0] if エラー else ''}")
        _書く(log_path, msg)
        print(msg, flush=True)
    _書く(log_path, f"== {datetime.now():%Y-%m-%d %H:%M:%S} 終わり")
    await p["client"].close()
    logger.info("終わりました。次は：uv run ... python 実験3_確かめる.py --組 %s%s", 名, " --作り物 --出力先 " + str(出力先) if 作り物 else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("計画")
    k.add_argument("--組", default="M05", choices=list(c.組たち))
    s = sub.add_parser("流す")
    s.add_argument("--組", default="M05", choices=list(c.組たち))
    s.add_argument("--作り物", action="store_true", help="本物の AI と曲の倉庫を使わずに道具を確かめる（Mac 用）")
    s.add_argument("--出力先", type=Path, default=None, help="作り物のときの記録の場所")
    s.add_argument("--最大", type=int, default=0, help="この回数で止める（はじめの試し用）")
    s.add_argument("--エラーの回をやり直す", action="store_true", dest="やり直す")
    a = ap.parse_args()
    if a.cmd == "計画":
        計画(a.組)
    else:
        asyncio.run(流す(a.作り物, a.出力先, a.最大, a.やり直す, a.組))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in ("app", "httpx"):
        logging.getLogger(name).setLevel(logging.WARNING)
    main()
