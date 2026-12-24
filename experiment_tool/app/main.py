"""サーバーの入口（画面とのやり取り）。起動: uv run python -m app.main

参加者の専用URL: /p/{合言葉}
規則3：ここから画面へ返すのは、flow.view() と taskops の返す値だけ。メモリは入らない。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .audio import NO_STORE_HEADERS
from .config import BASE_DIR, load_config
from .entry import issue_next
from .flow import Flow
from .services import Services
from .session import now_s
from .taskops import TaskOps
from .texts import IMAGE_TYPES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# 試しのときだけ、別の設定ファイルで動かせる（例：作業用の場所の割り付け表と状態で、本物の記録に触れずに試す）
CFG = load_config(Path(os.environ["MEMSWAP_CONFIG"])) if os.environ.get("MEMSWAP_CONFIG") else load_config()
SVC = Services(CFG)
FLOW = Flow(SVC)
OPS = TaskOps(FLOW)
STATIC = BASE_DIR / "static"
MOBILE_UA = re.compile(r"iPhone|iPod|iPad|Android|Windows Phone|Mobile", re.IGNORECASE)


async def _prewarm_all() -> None:
    """起動したときに、ありうるAIへの指示を全部、先に読ませておく（llama-server が読んだ結果を保存する）。
    参加者の画面とは関係なく裏で動く。途中で参加者が来たら、列に並んで順番に処理される。"""
    systems = OPS.all_systems()
    t0 = now_s()
    for i, system in enumerate(systems, 1):
        try:
            timing = await SVC.assistant.prewarm(system)
            logger.info("起動時の先読み %d/%d（%.1f秒、%s）", i, len(systems), timing["gen_s"], timing["backend"])
        except Exception as e:  # 先読みに失敗しても実験は続ける
            logger.warning("起動時の先読みに失敗 %d/%d: %s", i, len(systems), e)
    logger.info("起動時の先読みが終わりました（%d通り、%.0f秒）", len(systems), now_s() - t0)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if CFG.assignment_file.exists():  # 実験2：割り付け表の伏せた番号が、対応表とメモリの置き場所にあるかを先に確かめる
        from .entry import read_table
        blinds = {r["memory_blind"] for r in read_table(CFG.assignment_file) if r.get("memory_blind")}
        if blinds:
            SVC.check_blind(blinds)
    await SVC.start()
    if CFG.llama:  # Ollama だけのときは、読んだ結果を保存できないので行わない
        job = asyncio.create_task(_prewarm_all())
        _BACKGROUND.add(job)
        job.add_done_callback(_BACKGROUND.discard)
    yield
    await SVC.client.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def no_cache(request: Request, call_next):
    """画面と通信の中身をブラウザに保存させない。
    ただし画面の部品（/static の JS・CSS）は、版（?v=）つきで1日覚えさせる（2026-11-18：外からの入口が遅く、
    画面を開くたびに部品を取り直すと数十秒かかったため。中身を変えると版が変わるので、古いものは使われない）。"""
    response = await call_next(request)
    if request.url.path.startswith("/static/") and request.query_params.get("v"):
        response.headers["Cache-Control"] = "public, max-age=86400, immutable"
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers["X-Robots-Tag"] = "noindex"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def _index_html() -> str:
    """画面の骨組み。部品のURLに版（ファイルの更新時刻）をつけ、ブラウザが部品を覚えて使い回せるようにする。"""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for name in ("style.css", "app.js", "task.js", "tutorial.js"):
        f = STATIC / name
        if f.exists():
            html = html.replace(f"/static/{name}\"", f"/static/{name}?v={int(f.stat().st_mtime)}\"")
    return html


def _get(token: str) -> dict[str, Any]:
    st = SVC.store.find(token)
    if st is None:
        raise HTTPException(status_code=404, detail="URLが正しくありません")
    return st


COOKIE = "cafe_token"
COMMUNITY_COOKIE = "cafe_c"


def _community(value: object) -> str:
    """案内のURLの印（?c=）を、英数字だけの短い文字にする（それ以外は空）。どの印を使うかは割り付け表が決める。"""
    v = str(value or "").strip()[:8]
    return v if v.isascii() and v.isalnum() else ""
  # 同じブラウザで開き直したとき、続きから再開するため（2026-11-18）
ENTRY_IS_TEST = bool(CFG.raw.get("entry", {}).get("is_test", False))
BREAK_TIMEOUT_S = float(CFG.raw["experiment"].get("break_timeout_s", 600))  # 休憩（課題2の前）で枠を持てる秒数
READY_TIMEOUT_S = float(CFG.raw["experiment"].get("ready_timeout_s", 180))  # 順番が来てから「始める」を待つ秒数  # 動作確認の人は分析から外す印
# 募集の締切（月曜 11/30 0時で募集を止め、実験1の実験フェーズを終える）。
# この時刻を過ぎたら、共通の入口では新しい人を受け付けない。すでに割り振った人は、最後まで続けられる
_RECRUIT_UNTIL = CFG.raw.get("entry", {}).get("recruit_until")
RECRUIT_UNTIL = datetime.fromisoformat(_RECRUIT_UNTIL).timestamp() if _RECRUIT_UNTIL else None
CLOSED_HTML = "<h1>受け付けは終わりました</h1><p>ご協力ありがとうございました。</p>"


def recruiting_closed() -> bool:
    return RECRUIT_UNTIL is not None and now_s() >= RECRUIT_UNTIL


def _simple_page(body_html: str) -> HTMLResponse:
    return HTMLResponse(f"<!doctype html><meta charset='utf-8'><title>カフェの選曲</title><meta name='viewport' "
                        f"content='width=device-width,initial-scale=1'><link rel='stylesheet' "
                        f"href='/static/style.css'><main class='page narrow'>{body_html}</main>")


# リンクの下見をする仕組み（LINE・Slack・SNS など）。これらが開いても割り振らない（2026-11-18）
PREVIEW_BOTS = re.compile(r"bot|crawl|spider|preview|facebookexternalhit|slack|discord|line/|linespider|whatsapp|"
                          r"telegram|skype|twitter|embedly|curl|wget|python|httpx|go-http|headless", re.IGNORECASE)


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """全員が同じURLから入る入口。参加者はIDを入力しない。

    **同意してから IDを割り振る。** 開いたときは説明と同意の画面だけを出し（まだ何も記録しない）、
    「同意して始める」を押したとき（POST /start）に初めて、割り付け表の次の行を割り振る。
    同じブラウザで前に始めていれば、その人の画面へ戻す。リンクの下見をする仕組みとスマホには、同意の画面も出さない。
    """
    token = request.cookies.get(COOKIE)
    if token and SVC.store.find(token):
        return RedirectResponse(f"/p/{token}", status_code=303)
    ua = request.headers.get("user-agent", "")
    if not ua.startswith("Mozilla/") or PREVIEW_BOTS.search(ua):
        return _simple_page("<h1>カフェの選曲</h1><p>パソコンのブラウザで開いてください。</p>")
    if MOBILE_UA.search(ua) or request.query_params.get("mobile"):
        return _simple_page(SVC.texts.page("スマホ"))
    resp = HTMLResponse(_index_html(), headers={"Cache-Control": "no-store"})
    c = _community(request.query_params.get("c"))
    if c:  # 案内のURLの印（?c=）を覚えておく（画面が送り損ねたときの控え。2026-12-01 実験2）
        resp.set_cookie(COMMUNITY_COOKIE, c, max_age=60 * 60 * 24 * 2, httponly=True, samesite="lax")
    return resp


@app.get("/entry/consent")
async def entry_consent() -> JSONResponse:
    """割り振る前の、説明と同意の画面の中身（だれにでも同じ。記録はしない）。"""
    if recruiting_closed():  # 締切のあとは、説明と同意を出さずに「受け付けは終わりました」を出す
        return JSONResponse({"screen": "closed", "html": CLOSED_HTML}, headers={"Cache-Control": "no-store"})
    return JSONResponse({"screen": "consent", "html": SVC.texts.page("説明と同意")}, headers={"Cache-Control": "no-store"})


def _log_declined_before_assignment(shown_s: float | None) -> None:
    """割り振る前に「同意しない」を選んだ人の数だけを残す（IDも端末の情報も残さない）。"""
    path = CFG.raw_log_dir / f"同意しなかった人_{SVC.run_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": now_s(), "event": "consent", "agree": False, "shown_s": shown_s,
                            "is_test": ENTRY_IS_TEST}, ensure_ascii=False) + "\n")
    logger.info("同意しない（割り振りなし）")


@app.post("/start")
async def start(request: Request, body: dict = Body(default={})) -> JSONResponse:
    """同意の画面でボタンを押したとき。同意なら割り付け表の次の行を割り振り、その人の画面のURLを返す。

    同意しないときは、割り振らずに「参加しない」の文を返す（数だけを別のファイルに残す）。
    """
    token = request.cookies.get(COOKIE)
    if token and SVC.store.find(token):  # 二度押しや、戻るボタンで来たとき
        return JSONResponse({"ok": True, "url": f"/p/{token}"})
    if recruiting_closed():  # 締切の前に同意の画面を開き、締切のあとで押した人も、ここで止める
        logger.info("締切のあとなので受け付けなかった")
        return JSONResponse({"ok": False, "screen": "closed", "html": CLOSED_HTML})
    ua = request.headers.get("user-agent", "")
    if MOBILE_UA.search(ua):  # スマホでは割り振らない
        return JSONResponse({"ok": False, "html": SVC.texts.page("スマホ")})
    try:
        shown_s = round(float(body.get("shown_s")), 1)
    except (TypeError, ValueError):
        shown_s = None
    if not body.get("agree"):
        _log_declined_before_assignment(shown_s)
        return JSONResponse({"ok": False, "screen": "declined", "html": SVC.texts.page("同意しない")})
    if not CFG.assignment_file.exists():
        logger.error("割り付け表がありません: %s", CFG.assignment_file)
        return JSONResponse({"ok": False, "html": "<h1>いまは受け付けていません</h1><p>研究者にお知らせください。</p>"})
    community = _community(body.get("c")) or _community(request.cookies.get(COMMUNITY_COOKIE))
    st = await issue_next(CFG.state_dir, CFG.assignment_file, ENTRY_IS_TEST, community or None, CFG.experiment_name)
    if st is None:
        return JSONResponse({"ok": False, "html": CLOSED_HTML})
    SVC.store.reload()
    st = SVC.store.find(st["token"])
    async with SVC.store.lock(st["participant_id"]):
        st["consented"] = True  # 同意の画面はもう見たので、受け付けたら同意の次の画面から始める
        st["ua_logged"] = True
        FLOW.log(st, "opened", user_agent=ua[:200])
        FLOW.log(st, "consent", agree=True, before_assignment=True, shown_s=shown_s,
                 **({"community_mark": community} if community else {}))
        SVC.store.save(st)
    logger.info("同意して受け付けた: %s", st["participant_id"])
    resp = JSONResponse({"ok": True, "url": f"/p/{st['token']}"})
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    resp.set_cookie(COOKIE, st["token"], max_age=60 * 60 * 24 * 2, httponly=True, samesite="lax", secure=secure)
    return resp


@app.get("/p/{token}", response_class=HTMLResponse)
async def page(token: str, request: Request):
    st = _get(token)
    # 端末の名乗りでスマホと分かるとき、または画面の側でスマホと判定して ?mobile=1 で来たとき
    if MOBILE_UA.search(request.headers.get("user-agent", "")) or request.query_params.get("mobile"):
        async with SVC.store.lock(st["participant_id"]):
            FLOW.log(st, "mobile_blocked", user_agent=request.headers.get("user-agent", "")[:200])
        return HTMLResponse(f"<!doctype html><meta charset='utf-8'><title>カフェの選曲</title><meta name='viewport' "
                            f"content='width=device-width,initial-scale=1'><link rel='stylesheet' "
                            f"href='/static/style.css'><main class='page narrow'>{SVC.texts.page('スマホ')}</main>")
    return HTMLResponse(_index_html(), headers={"Cache-Control": "no-store"})


@app.get("/api/{token}/state")
async def state(token: str, request: Request) -> JSONResponse:
    st = _get(token)
    async with SVC.store.lock(st["participant_id"]):
        now = now_s()
        st["last_seen"] = now
        if (st.get("admitted") and st.get("screen") == "ready"
                and now - float(st.get("screen_entered_at") or now) > READY_TIMEOUT_S):
            # 順番が来たのに3分「始める」を押さなかった：枠を次の人に譲り、待機に戻す
            SVC.store.give_way(st)
            FLOW.log(st, "ready_timeout", waited_on_ready_s=round(now - float(st.get("screen_entered_at") or now), 1))
        if (st.get("admitted") and st.get("screen") == "task2_intro"
                and now - max(float(st.get("screen_entered_at") or now), float(st.get("break_since") or 0)) > BREAK_TIMEOUT_S):
            # 休憩が10分を超えた：画面と進み具合はそのまま、枠を外す。待っている人がいなければ、下ですぐ枠に戻る。
            # 待っている人がいれば先に入れ、この人は順番待ちに回る（誰か1人が入れば列の先頭に戻る。0-13 の1と同じ決まり）。
            # 順番が来たら「順番が来ました」の画面から、休憩の画面へ戻る
            SVC.store.give_way(st)
            st["resume_screen"] = "task2_intro"
            st["resume_waited"] = False
            FLOW.log(st, "break_timeout", break_s=round(now - float(st.get("screen_entered_at") or now), 1))
        if not st.get("admitted"):
            if not st.get("ua_logged"):
                st["ua_logged"] = True
                FLOW.log(st, "opened", user_agent=request.headers.get("user-agent", "")[:200])
            if SVC.store.try_admit(st, now) and st.get("resume_screen") and not st.get("resume_waited"):
                # 休憩で枠を外したが、待っている人がいなかった：画面は変えずに、そのまま枠に戻す（休憩の10分を数え直す）
                st.pop("resume_screen", None)
                st.pop("resume_waited", None)
                st["break_since"] = now
                FLOW.log(st, "break_readmitted")
            elif st.get("admitted"):
                FLOW.log(st, "admitted", waited_s=round(now - st.get("waiting_since", now), 3))
                # 待機画面を見た人には「順番が来ました」（Figma の W-2）を出し、「始める」を押してから同意へ進む
                # 共通のURLから同意して入った人（consented）は、同意の次の画面から始める（2026-11-18 同意してから割り振る）
                first = FLOW.next_screen("consent") if st.get("consented") else "consent"
                if st.get("resume_screen"):  # 休憩のあと順番待ちをした人：「順番が来ました」の画面から、休憩の画面へ戻る
                    FLOW.enter(st, "ready", reason="admitted")
                else:
                    FLOW.enter(st, "ready" if st.get("wait_logged") else first, reason="admitted")
            else:
                if st.get("resume_screen"):
                    st["resume_waited"] = True  # 順番待ちの画面を見せた
                est = FLOW.wait_estimate(st, now)
                if not st.get("wait_logged"):
                    st["wait_logged"] = True
                    FLOW.log(st, "waiting", active=SVC.store.active_count(now), **est)
                SVC.store.save(st)
                return JSONResponse({"screen": "waiting", "html": SVC.texts.page("待機"),
                                     "position": SVC.store.waiting_position(st, now), **est})
        FLOW.tick(st)
        SVC.store.save(st)
        return JSONResponse(FLOW.view(st))


_BACKGROUND: set[asyncio.Task] = set()


async def _prewarm(st: dict) -> None:
    """課題を始めたときに、AIへの指示を先に読ませておく（最初の返事を速くするため。両方の条件で同じ）。"""
    if st.get("screen") == "practice" and FLOW.tutorial_on:
        return  # 使い方の練習ではAIを呼ばない
    system = OPS.system_for(st)
    if not system:
        return
    try:
        timing = await SVC.assistant.prewarm(system)
        async with SVC.store.lock(st["participant_id"]):
            FLOW.log(st, "ai_prewarm", **timing)
    except Exception as e:  # 先読みに失敗しても実験は続ける
        logger.warning("先読みに失敗: %s", e)


@app.post("/api/{token}/advance")
async def advance(token: str, body: dict = Body(...)) -> JSONResponse:
    st = _get(token)
    async with SVC.store.lock(st["participant_id"]):
        FLOW.tick(st)
        before = st.get("screen")
        if st.get("resume_screen") and not st.get("admitted"):
            # 休憩で枠を外した直後（画面が順番待ちに変わる前）に「始める」を押した：枠の外では進ませない（2026-11-20）
            return JSONResponse({"ok": False, "errors": {"_": "ただいま混み合っています。このままお待ちください"}})
        res = FLOW.advance(st, str(body.get("screen", "")), body)
        SVC.store.save(st)
    if before != st.get("screen") and st.get("screen") in ("practice", "task1", "task2"):
        job = asyncio.create_task(_prewarm(st))
        _BACKGROUND.add(job)
        job.add_done_callback(_BACKGROUND.discard)
    return JSONResponse(res)


@app.post("/api/{token}/chat")
async def chat(token: str, body: dict = Body(...)):
    """AIに話しかける。返事ができるまでのあいだ、進み具合を1行ずつ送る（JSON Lines）。

    送るのは進み具合（waiting / searching / writing / rewriting）と、点検ずみの途中の文（partial）、
    最後に点検ずみの答えの文とカードだけ。点検していない文は送らない（規則4）。
    途中の文は、AIが1行書き終えるたびに「それまでの全部」を送る（空文字は「消す」）。
    """
    st = _get(token)
    pid = st["participant_id"]
    if st.get("screen") == "practice" and FLOW.tutorial_on:
        return await _scripted_chat(st, str(body.get("text", "")))
    async with SVC.store.lock(pid):
        FLOW.tick(st)
        job = OPS.begin_chat(st, str(body.get("text", "")))
        SVC.store.save(st)
    if job is None:
        return JSONResponse({"ok": False, "error": "いまは送れません"}, status_code=409)

    # 2026-12-01（実験1で見つかった不具合を直した）：AIの返事を作って記録し、返事待ちの印を外すまでを、画面との通信とは
    # 別の仕事にする。前は通信が切れると途中で止まり、印が付いたまま何も送れなくなった。いまは通信が切れても最後まで作って記録する
    # （画面を開き直せば、その返事が会話に出る）
    queue: asyncio.Queue = asyncio.Queue()

    async def on_stage(name: str) -> None:
        await queue.put({"stage": name})

    async def on_text(text: str) -> None:
        await queue.put({"partial": text})

    async def work() -> None:
        final: dict
        try:
            res = await OPS.run_chat(job, on_stage=on_stage, on_text=on_text)
        except BaseException as e:  # どんな失敗でも（止められたときも）「返事待ち」を解いて記録する
            if not isinstance(e, Exception):
                logger.warning("AIの返事の途中で止められた")
            else:
                logger.exception("AIの返事で予期しない失敗")
            async with SVC.store.lock(pid):
                OPS.abort_chat(st, job, f"{type(e).__name__}: {e}")
                SVC.store.save(st)
            await queue.put({"final": {"ok": True, "text": SVC.prompts.fixed.error, "cards": []}})
            if not isinstance(e, Exception):
                raise
            return
        async with SVC.store.lock(pid):
            out = OPS.finish_chat(st, job, res)
            SVC.store.save(st)
        await queue.put({"final": out})
        if SVC.audio.kbps > 0:  # 軽くした音を使うときは、5曲を先に変換しておく（押してから変換を待たないように）
            for sid in res.cards:
                conv = asyncio.create_task(SVC.audio.get(sid))
                _BACKGROUND.add(conv)
                conv.add_done_callback(_BACKGROUND.discard)

    if SVC.client.queue_length > 0 or SVC.client.busy:
        queue.put_nowait({"stage": "waiting"})
    worker = asyncio.create_task(work())
    _BACKGROUND.add(worker)
    worker.add_done_callback(_BACKGROUND.discard)

    async def lines():
        while True:
            item = await queue.get()
            if "final" in item:
                yield json.dumps(item["final"], ensure_ascii=False) + "\n"
                return
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


async def _scripted_chat(st: dict, text: str):
    """使い方の練習で送ったとき：本物のAIを呼ばず、台本の返事と5曲を、少し待ってから返す（Figma の TU-2c → TU-3）。"""
    pid = st["participant_id"]
    async with SVC.store.lock(pid):
        job = OPS.begin_scripted(st, text)
        SVC.store.save(st)
    if job is None:
        return JSONResponse({"ok": False, "error": "いまは送れません"}, status_code=409)

    async def work() -> dict:
        # 通信が切れても、決まった返事を記録して返事待ちの印を外す（2026-12-01。課題の /chat と同じ直し）
        await asyncio.sleep(float(SVC.texts.tutorial.get("wait_seconds", 2)))
        async with SVC.store.lock(pid):
            out = OPS.finish_scripted(st, job)
            SVC.store.save(st)
        return out

    worker = asyncio.create_task(work())
    _BACKGROUND.add(worker)
    worker.add_done_callback(_BACKGROUND.discard)

    async def lines():
        yield json.dumps({"stage": "searching"}, ensure_ascii=False) + "\n"
        out = await asyncio.shield(worker)
        yield json.dumps(out, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


@app.get("/api/{token}/image")
async def cafe_image(token: str):
    """いまの課題（練習・課題1・課題2）のカフェの絵。ほかの画面やほかのカフェの絵は出さない。"""
    st = _get(token)
    screen = st.get("screen")
    if screen not in ("practice", "task1", "task2"):
        raise HTTPException(status_code=404, detail="絵はありません")
    cafe = SVC.texts.cafes[st["tasks"][screen]["cafe"]]
    if cafe.image is None:
        raise HTTPException(status_code=404, detail="絵はまだありません")
    # 絵は課題の中で何度も表示する（拡大・縮小など）ので、その人のブラウザに1時間覚えさせる（2026-11-18）
    return FileResponse(cafe.image, media_type=IMAGE_TYPES[cafe.image.suffix.lower()],
                        headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/{token}/pick")
async def pick(token: str, body: dict = Body(...)) -> JSONResponse:
    st = _get(token)
    async with SVC.store.lock(st["participant_id"]):
        FLOW.tick(st)
        res = OPS.pick(st, str(body.get("song_id", "")), str(body.get("action", "")), str(body.get("how", ""))[:10])
        SVC.store.save(st)
        return JSONResponse(res)


@app.get("/api/{token}/audio/{song_id}")
async def audio_url(token: str, song_id: str) -> JSONResponse:
    st = _get(token)
    return JSONResponse(OPS.audio_url(st, song_id))


@app.get("/api/{token}/play/{song_id}")
async def play(token: str, song_id: str):
    """試聴の音を、合言葉つきのURLから直接流す（2026-11-18）。

    前は「署名つきのURLをもらう → そのURLで音を取る」の2往復だった。外からの入口は1往復に数秒〜20秒かかることがあるので、
    1往復にした。流してよい曲の決まり（いまの課題で画面に出た曲だけ）と、ブラウザに保存させないことは前と同じ。
    """
    st = _get(token)
    if not OPS.can_play(st, song_id):
        raise HTTPException(status_code=403, detail="再生できません")
    path, media = await SVC.audio.get(song_id)
    return FileResponse(path, media_type=media, headers=NO_STORE_HEADERS)


@app.post("/api/{token}/copy")
async def copy_song(token: str, body: dict = Body(...)) -> JSONResponse:
    """曲名と歌手名をコピーしたことを記録する（2026-11-18〜）。"""
    st = _get(token)
    async with SVC.store.lock(st["participant_id"]):
        res = OPS.copy(st, body)
        SVC.store.save(st)
    return JSONResponse(res)


@app.post("/api/{token}/listen")
async def listen(token: str, body: dict = Body(...)) -> JSONResponse:
    st = _get(token)
    async with SVC.store.lock(st["participant_id"]):
        return JSONResponse(OPS.listen(st, body))


@app.post("/api/{token}/withdraw")
async def withdraw(token: str) -> JSONResponse:
    st = _get(token)
    async with SVC.store.lock(st["participant_id"]):
        res = OPS.withdraw(st)
        SVC.store.save(st)
        return JSONResponse(res)


@app.get("/audio/{song_id}")
async def audio(song_id: str, p: str = "", e: int = 0, s: str = ""):
    """試聴の音。一覧にある曲だけ、署名と期限が正しいときだけ流す。ブラウザに保存させない。"""
    if SVC.catalog.get(song_id) is None or not SVC.signer.verify(song_id, p, e, s):
        raise HTTPException(status_code=403, detail="再生できません")
    return FileResponse(SVC.signer.path(song_id), media_type="audio/mpeg", headers=NO_STORE_HEADERS)


def run() -> None:
    uvicorn.run(app, host=CFG.host, port=CFG.port, log_level="warning", proxy_headers=True)


if __name__ == "__main__":
    run()
