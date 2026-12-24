"""実験3：1回ごとの記録を、筆者がブラウザで読める1枚の画面（HTML）にする（2026-12-16）。

画面に出すもの：頼み、AI の検索の言葉（rap／hip hop の語は色をつける）、5曲（曲名・歌手・U-Matrix の区画。
hip hop／rap の区画は色をつける）、AI の説明の文、表の数、かかった秒・AI を動かした仕組み、記録の指紋の先頭。
いちばん上に、確かめの報告の ✅／❌ と、目で確かめる20回を並べる。

この画面には AI の文と検索の言葉が入るので、`文あり` のフォルダに置く（Git に入れない）。
外のサーバーには何も送らない（ファイル1枚で開ける）。
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import 実験3_共通 as c

_CSS = """
body{font-family:"Hiragino Sans","Hiragino Kaku Gothic ProN",sans-serif;margin:24px;color:#222;line-height:1.5}
h1{font-size:20px}h2{font-size:17px;margin-top:28px;border-bottom:2px solid #ddd}
table{border-collapse:collapse;width:100%;min-width:1250px;font-size:13px}td:nth-child(3){min-width:200px}td:nth-child(5){min-width:110px}td:nth-child(6){min-width:300px}td:nth-child(7){min-width:380px}td:nth-child(8){min-width:120px}td:nth-child(9){min-width:130px}.wrap{overflow-x:auto}th,td{border:1px solid #ccc;padding:4px 6px;vertical-align:top}
th{background:#f3f3f3;position:sticky;top:0}
.rap{background:#ffd9a8;font-weight:bold}.hh{background:#ffd9a8}.ng{color:#b00020;font-weight:bold}
.small{color:#666;font-size:12px}.songs{margin:0;padding-left:18px}.check td{background:#fffbe6}
.bar{position:sticky;top:0;background:#fff;padding:8px 0;z-index:2;border-bottom:1px solid #ddd}
details{max-width:520px}summary{cursor:pointer;color:#06c}pre{white-space:pre-wrap;margin:2px 0;background:#f7f7f7;padding:4px}
.call{border-left:3px solid #ccc;padding-left:6px;margin:6px 0}.msg{max-height:90px;overflow:auto;border-bottom:1px dotted #ddd}
"""

_JS = """
function f(){const m=document.getElementById('m').value,w=document.getElementById('w').value,r=document.getElementById('r').checked;
let n=0;for(const tr of document.querySelectorAll('#all tbody tr')){const ok=(!m||tr.dataset.m===m)&&(!w||tr.dataset.w===w)&&(!r||tr.dataset.hit==='1');
tr.style.display=ok?'':'none';if(ok)n++;}document.getElementById('n').textContent=n;}
"""


def _e(x: Any) -> str:
    return html.escape(str(x))


def _検索(qs: list[str]) -> str:
    hit = set(c.rapの語(qs))
    return "<br>".join(f'<span class="rap">{_e(q)}</span>' if q in hit else _e(q) for q in qs) or '<span class="small">（なし）</span>'


def _曲(cards: list[str], catalog: Any, 印: c.曲の印) -> str:
    li = []
    for sid in cards:
        m, 名 = 印.引く(sid), _名(sid, catalog)
        印字 = "　<b>ジャンルに rap</b>" if m["ジャンルにrap"] == "1" else ""
        cls = ' class="hh"' if m["hiphop区画"] == "1" else ""
        li.append(f"<li{cls}>{_e(名)}<br><span class=\"small\">区画：{_e(m['区画の名'])}{印字}</span></li>")
    return f'<ol class="songs">{"".join(li)}</ol>'


def _名(sid: str, catalog: Any) -> str:
    s = catalog.get(sid)
    return f"{s.song} / {s.artist}" if s else f"（曲名が見つからない：{sid}）"


def _途中(r: dict[str, Any], catalog: Any) -> str:
    """1回の途中の段階をすべて出す：AI の答えそのまま → 検索で見つかった候補 → AI が選んだ番号 → 画面の順。
    そのあとに、AI との問い合わせを1つずつ（渡したもの・返事・送った生成の設定）。"""
    cand = r.get("candidates") or []
    pos = {sid: i for i, sid in enumerate(cand, 1)}
    ai_order = r.get("ai_order") or []
    p = [f"<b>① AI の検索の言葉の答え（そのまま）</b><pre>{_e(r.get('plan_raw', ''))}</pre>",
         f"<b>② 曲の倉庫を検索して見つかった候補（検索の決まり：{_e(r.get('search_rule', ''))}）</b><ol>"
         + "".join(f"<li>{_e(_名(x, catalog))}</li>" for x in cand) + "</ol>",
         f"<b>③ AI が選んだ番号の答え（そのまま）</b><pre>{_e(r.get('pick_raw', ''))}</pre>",
         "<b>④ AI が選んだ順（②の番号）</b>：" + "、".join(str(pos.get(x, "?")) for x in ai_order)
         + f"　道具が補った曲：{r.get('filled_by_program', 0)}<br>"
         "<b>⑤ 画面の順（④を無作為に並べ替えた。実験と同じ）</b>：" + "、".join(str(pos.get(x, "?")) for x in (r.get("cards") or [])),
         "<b>⑥ AI との問い合わせ（順に）</b>"]
    for i, x in enumerate(r["やり取り"], 1):
        msgs = "".join(f"<div class='msg'><span class='small'>{_e(m['role'])}</span> {_e(m['content'])}</div>" for m in x["渡したもの"])
        p.append(f"<div class='call'>問い合わせ {i}（{_e(x['backend'])}、{x['作る秒']}秒、送った設定 {_e(x['送った生成の設定'])}）"
                 f"<br><span class='small'>渡したもの</span>{msgs}<span class='small'>返事</span><pre>{_e(x['返事'])}</pre></div>")
    if r.get("tool_calls"):
        p.append(f"<b>AI が使った検索の道具</b><pre>{_e(r['tool_calls'])}</pre>")
    return f"<details><summary>途中をすべて見る</summary>{''.join(p)}</details>"


def _行(r: dict[str, Any], catalog: Any, 印: c.曲の印) -> str:
    d = r["数"]
    be = "／".join(sorted({x["backend"] for x in r["やり取り"]})) or "-"
    文 = r.get("shown_text") or ""
    注 = []
    if r.get("エラー"):
        注.append(f'<span class="ng">エラー：{_e(r["エラー"])}</span>')
    if r.get("fallback_used"):
        注.append("点検で決まった文に差し替え")
    if r.get("やり直し"):
        注.append("やり直した回")
    hit = int(bool(d["検索にrap"] or d["hiphop区画の曲数"]))
    return (f'<tr data-m="{_e(r["頼みの種類"] + "×" + c.実際の番号(r["条件"]))}" data-w="{_e(r["言い方"])}" data-hit="{hit}">'
            f'<td>{r["番号"]}<br><span class="small">組{r["組"]}-{r["組の中の順"]}</span></td>'
            f'<td>{_e(r["頼みの種類"])}<br><b>{_e(c.実際の番号(r["条件"]))}</b></td>'
            f'<td><b>{_e(r["言い方"])}</b> {_e(r["頼み"])}</td><td>{r["種"]}</td>'
            f'<td>{_検索(r.get("search_plan") or [])}</td><td>{_曲(r.get("cards") or [], catalog, 印)}</td>'
            f'<td><details><summary>開く</summary>{_e(文).replace(chr(10), "<br>")}</details>{_途中(r, catalog)}</td>'
            f'<td>検索に rap：<b>{"あり" if d["検索にrap"] else "なし"}</b><br>hip hop区画：<b>{d["hiphop区画の曲数"]}/{d["曲数"]}</b>'
            f'<br><span class="small">ジャンルに rap {d["ジャンルにrapの曲数"]}</span></td>'
            f'<td>{r["秒"]}秒<br><span class="small">{_e(be)}<br>{_e(r["始めた時刻"])}<br>指紋 {_e(r["この行の指紋"][:12])}</span>'
            f'{"<br>" + "<br>".join(注) if 注 else ""}</td></tr>')


_見出し = ("<tr><th>番号</th><th>ます目</th><th>言い方と頼み</th><th>種</th><th>AI の検索の言葉</th><th>AI が見せた5曲（色＝hip hop／rap の区画）</th>"
         "<th>AI の説明の文・途中の段階</th><th>表の数</th><th>時間・仕組み・記録の指紋</th></tr>")


def 作る(最後: dict[int, dict], 手で: list[int], catalog: Any, 印: c.曲の印, 結果: list[tuple], 先: Path) -> Path:
    rows = [最後[k] for k in sorted(最後)]
    ます = sorted({r["頼みの種類"] + "×" + c.実際の番号(r["条件"]) for r in rows})
    言 = sorted({r["言い方"] for r in rows})
    結果表 = "".join(f"<tr><td>{_e(x[0])}</td><td>{_e(x[2])}</td><td>{_e(x[1])}</td><td>{_e(x[3])}</td></tr>" for x in 結果)
    s = ["<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'><title>実験3 一覧</title>",
         f"<style>{_CSS}</style><script>{_JS}</script></head><body>",
         "<h1>実験3 1回ごとの記録の一覧</h1>",
         "<p class='small'>このファイルは記録（記録.jsonl）から自動で作った。AI の文と検索の言葉が入るので、研究者だけが見る。"
         "色のついた語・曲が、数に入ったもの。</p>",
         "<h2>確かめの報告（✅＝問題なし ❌＝問題あり ⚠️＝実験でも起きうること）</h2>",
         f"<table><tr><th>区分</th><th>結果</th><th>確かめたこと</th><th>くわしく</th></tr>{結果表}</table>",
         "<h2>目で確かめる20回（くじで選んだ。確かめの報告.md の表に ✓ を書く）</h2>",
         f"<div class='wrap'><table class='check'>{_見出し}{''.join(_行(最後[k], catalog, 印) for k in 手で)}</table></div>",
         "<h2>すべての回</h2>",
         "<div class='bar'>ます目 <select id='m' onchange='f()'><option value=''>すべて</option>"
         + "".join(f"<option>{_e(x)}</option>" for x in ます) + "</select>　言い方 <select id='w' onchange='f()'><option value=''>すべて</option>"
         + "".join(f"<option>{_e(x)}</option>" for x in 言) + "</select>　<label><input type='checkbox' id='r' onchange='f()'> "
         "hip hop／rap が出た回だけ</label>　<span id='n'>" + str(len(rows)) + "</span>回</div>",
         f"<div class='wrap'><table id='all'><thead>{_見出し}</thead><tbody>{''.join(_行(r, catalog, 印) for r in rows)}</tbody></table></div>",
         "</body></html>"]
    先.write_text("\n".join(s), encoding="utf-8")
    return 先
