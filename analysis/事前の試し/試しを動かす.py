"""事前の試し（AIだけ、人なし）：メモリが違うと、AIが選ぶ5曲の向きが変わるかを確かめるための試しを動かす。

実験の道具（03_プロトタイプ/検討中/A-2_パイロット版）のAIのやり取り（app/assistant.py）を、そのまま使う。
参加者の代わりに、決まった頼み方（シナリオ.toml）を1回だけ渡し、AIが選んだ5曲を記録する。
  条件：メモリなし ＋ ダミーのメモリ D01〜D12（ダミーのメモリ/*.txt）
  カフェ：A・B　　頼み方：4つ　　繰り返し：3回（乱数の種を変える）
同じメモリの試しは続けて動かす（AIへの指示の先読みが使い回せて速いため）。
2026-11-17：AIへの指示からカフェの情報（依頼書）を外した。カフェA・Bの違いは、頼み方の違いだけになる。
  シナリオの頼み方に "カフェ" = "A" のように書くと、そのカフェだけで使う（書かなければ両方で使う）。

使い方（A-2_パイロット版 の環境で動かす。Ollama が動いていること）:
    uv run --project ../../../03_プロトタイプ/検討中/A-2_パイロット版 python 試しを動かす.py
途中で止まっても、もう一度動かせば、終わっていない試行から続ける。
条件を絞るとき：… python 試しを動かす.py --条件 none D01
本物のメモリのとき（手順は 04_実験/実験1_記憶の入れ替え/03_手順/本物のメモリで事前の試しをする手順.md）:
  … python 試しを動かす.py --メモリ <メモリ_加工済み> --出力 <05_生データ/事前の試し_本物のメモリ>
       --シナリオ シナリオ_本物のメモリ.toml --最低文字数 200
  画面に出るのは番号・時間・曲の数だけ（メモリの中身、AIの一文、検索の言葉は出さない）
説明の文を書かせないとき（2026-11-19）：… python 試しを動かす.py --曲だけ
  AIが番号を選んだところで止める。選ぶ曲は説明を書かせるときと同じ（説明は番号を選んだあとに書かせる形のため）。
  一文（message）は空になり、点検で止めた回・差し替えた回は数えられない（いつも 0）。試しの設定.json に songs_only が残る。
出力:
    結果/試行.csv            （1行1試行。分析はこれだけを使う）
    結果/試しの設定.json      （モデルの名前と識別子、Ollama の版、指示の版、曲の一覧の識別子、日時）
"""

from __future__ import annotations

import asyncio
import csv
import dataclasses
import json
import logging
import platform
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parents[2] / "03_プロトタイプ" / "検討中" / "A-2_パイロット版"
sys.path.insert(0, str(APP_DIR))
from app.assistant import Assistant  # noqa: E402
from app.catalog import Catalog  # noqa: E402
from app.config import load_config  # noqa: E402
from app.llm import OllamaClient  # noqa: E402
from app.memories import MemoryBank  # noqa: E402
from app.prompts import PromptBuilder  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

OUT = HERE / "結果" / "試行.csv"
META = HERE / "結果" / "試しの設定.json"
# 別の設定（例：曲を絞らない一覧）で試すときは、環境変数 PILOT_CONFIG で設定を、--出力 で結果のフォルダを変える
FIELDS = ["memory_id", "cafe", "prompt_id", "rep", "seed", "queries", "n_candidates", "ai_order", "cards",
          "filled_by_program", "blocked_count", "fallback_used", "message", "total_s", "calls_s", "error", "ts", "backends"]
# fallback_used（決まった文に差し替えたか）は 2026-11-16 に足した。前の試しの 試行.csv にはこの列がない


def done_keys() -> set[tuple[str, str, str, str]]:
    if not OUT.exists():
        return set()
    with OUT.open(encoding="utf-8") as f:
        return {(r["memory_id"], r["cafe"], r["prompt_id"], r["rep"]) for r in csv.DictReader(f)}


async def main(only: list[str] | None, mem_dir: Path, scen_path: Path, min_chars: int,
               model: str | None = None, no_audio: bool = False, texts_dir: Path | None = None,
               songs_only: bool = False) -> None:
    cfg = load_config()
    if model:  # 研究室のPCでモデルを比べるとき（2026-11-16）。設定.toml と同じく、外部のクラウドのモデルは拒否する
        if "cloud" in model.lower():
            raise SystemExit(f"外部のクラウドで動くモデルは使えません: {model}")
        cfg = dataclasses.replace(cfg, model=model)
    scen = tomllib.load(scen_path.open("rb"))
    bank = MemoryBank(mem_dir)
    short = [mid for mid in bank.ids() if bank.n_chars(mid) < min_chars]
    if short:  # 8人の選び方の基準1（200字未満は試す前に外す）。番号だけを出す
        logger.info("文字数が %d字未満なので試さないメモリ: %s", min_chars, " ".join(short))
    conditions = ["none"] + [mid for mid in bank.ids() if mid not in short]
    if only:  # --条件 で、動かす条件を絞れる（例：--条件 none）
        conditions = [c for c in conditions if c in only]
    cat = Catalog(cfg, require_audio=not no_audio)
    # --文面：AIへの指示（AIへの指示.md と AIの決まった文.toml）だけを、別のフォルダのものに替えて試す（2026-11-18）
    prompts = PromptBuilder(texts_dir or cfg.texts_dir, cfg.songs_to_pick, cfg.songs_per_reply)
    client = OllamaClient(cfg)
    assistant = Assistant(cfg, cat, client, prompts)
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps({
        "started": datetime.now().isoformat(timespec="seconds"), "model": cfg.model,
        "model_digest": await client.model_digest(), "ollama_version": await client.version(),
        "generation": cfg.generation, "prompt_version": prompts.version, "catalog_fingerprint": cat.fingerprint(),
        "conditions": conditions, "scenario": scen, "texts_dir": str(texts_dir or cfg.texts_dir), "scenario_file": str(scen_path), "memory_dir": str(mem_dir),
        "min_chars": min_chars, "skipped_short": short, "songs_only": songs_only, "n_songs": len(cat.songs), "no_audio": no_audio,
        "host": platform.node(), "machine": platform.machine(),
        "memory_digests": {mid: bank.digest(mid) for mid in conditions if mid != "none"},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    done = done_keys()
    new_file = not OUT.exists()
    def prompts_for(cafe: str) -> list[dict]:
        """そのカフェで使う頼み方（"カフェ" を書いていない頼み方は、どのカフェでも使う）。"""
        out = []
        for p in scen["頼み方"]:
            only = p.get("カフェ")
            if only is None or cafe in ([only] if isinstance(only, str) else only):
                out.append(p)
        return out

    empty = [p["id"] for p in scen["頼み方"] if not str(p.get("文", "")).strip()]
    if empty:
        raise SystemExit(f"文が空の頼み方があります: {' '.join(empty)}（シナリオのファイルに文を書いてください）")
    total = len(conditions) * sum(len(prompts_for(c)) for c in scen["カフェ"]) * scen["繰り返し"]
    n_done = len(done)
    fields = FIELDS
    if not new_file:  # 前の試しの続きのときは、そのファイルの列に合わせる
        with OUT.open(encoding="utf-8") as f:
            fields = next(csv.reader(f))
    with OUT.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for mid in conditions:
            memory = "" if mid == "none" else bank.get(mid)
            # AIへの指示はメモリだけで決まる（カフェの情報は入れない）
            system, template = prompts.build(memory), prompts.build(None)
            warmed = False
            for cafe in scen["カフェ"]:
                todo = [(p, r) for p in prompts_for(cafe) for r in range(scen["繰り返し"])
                        if (mid, cafe, p["id"], str(r + 1)) not in done]
                if not todo:
                    continue
                if not warmed:
                    await assistant.prewarm(system)
                    warmed = True
                for p, r in todo:
                    seed = scen["乱数の種"][r]
                    # 繰り返しごとに乱数の種だけを変える（ほかの生成の設定は実験と同じ）
                    client.cfg = dataclasses.replace(cfg, generation={**cfg.generation, "seed": seed})
                    t = time.monotonic()
                    res = await assistant.turn(system=system, template_text=template, history=[],
                                               user_text=p["文"], memory=memory, allowed_texts=[p["文"]],
                                               songs_only=songs_only)
                    w.writerow({"memory_id": mid, "cafe": cafe, "prompt_id": p["id"], "rep": r + 1, "seed": seed,
                                "queries": "|".join(res.search_plan), "n_candidates": len(res.candidates),
                                "ai_order": "|".join(res.ai_order), "cards": "|".join(res.cards),
                                "filled_by_program": res.filled_by_program, "blocked_count": res.blocked_count,
                                "fallback_used": int(res.fallback_used),
                                "message": res.shown_text, "total_s": round(time.monotonic() - t, 2),
                                "calls_s": "|".join(str(round(c["gen_s"], 1)) for c in res.calls),
                                # どちらで作ったか（2026-11-17〜。L＝llama-server、O＝Ollama）
                                "backends": "|".join("L" if c.get("backend") == "llama-server" else "O" for c in res.calls),
                                "error": res.error or "", "ts": datetime.now().isoformat(timespec="seconds")})
                    f.flush()
                    n_done += 1
                    logger.info("%d/%d %s %s %s 回%d  %.1fs  曲%d", n_done, total, mid, cafe, p["id"], r + 1,
                                time.monotonic() - t, len(res.ai_order))
    await client.close()
    logger.info("終わりました: %s", OUT)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--条件", nargs="*", help="動かす条件だけを並べる（例：none D01）。なければすべて")
    ap.add_argument("--出力", type=Path, default=HERE / "結果", help="結果のフォルダ（試行.csv と 試しの設定.json を置く）")
    ap.add_argument("--メモリ", type=Path, default=HERE / "ダミーのメモリ", help="メモリのフォルダ")
    ap.add_argument("--シナリオ", type=Path, default=HERE / "シナリオ.toml", help="頼み方と繰り返しの回数のファイル")
    ap.add_argument("--最低文字数", type=int, default=0,
                    help="この文字数未満のメモリは試さない（本物のメモリでは 200。空白と改行は数えない）")
    ap.add_argument("--モデル", help="設定.toml のモデルの代わりに使うモデル（研究室のPCで速さを比べるとき）")
    ap.add_argument("--音なし", action="store_true",
                    help="曲の音のファイルがなくても動かす（音を運ぶ前に速さだけを測るとき。選曲の試しには使わない）")
    ap.add_argument("--文面", type=Path, help="AIへの指示.md と AIの決まった文.toml を置いた別のフォルダ（指示の版を比べるとき）")
    ap.add_argument("--曲だけ", action="store_true",
                    help="AIに番号を選ばせて並べたところで止め、説明の文を書かせない（速い。選ぶ曲は同じ。"
                         "説明の文がないので、点検で止めた回・差し替えた回は数えられない）")
    a = ap.parse_args()
    OUT, META = a.出力 / "試行.csv", a.出力 / "試しの設定.json"
    asyncio.run(main(a.条件, a.メモリ, a.シナリオ, a.最低文字数, a.モデル, a.音なし, a.文面, a.曲だけ))
