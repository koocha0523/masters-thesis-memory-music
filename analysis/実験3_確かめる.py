"""実験3：流し終えたあと、正しく動いたかを確かめ、日本語の報告と、数だけの表と、一覧の画面を作る（2026-12-16）。

次の4つを確かめられるようにする：
  A 実験2と同じ AI・同じ指示文・同じ曲の倉庫・同じメモリだったか（実験2の記録の頭書きと突き合わせる）
  B 予定の800回が、予定どおりの頼み・種・条件で、履歴なしで流れたか
  C 記録が、書いたあとに書き換えられていないか（連鎖の指紋）。表の数が記録から数え直した数と同じか
  D くじで選んだ20回を、一覧の画面で目で見て、表の数と合っているか

出すもの：
  05_分析と結果/検討中/実験3_書き出し/確かめの報告.md … ✅／❌ の表（AI の文・検索の言葉は入れない。Git に入れる）
  05_分析と結果/検討中/実験3_書き出し/試し_数だけ.csv … 1回1行の数と曲ID（Git に入れる）
  05_分析と結果/検討中/実験3_書き出し/指紋.txt     … 記録のファイルの指紋（あとで同じファイルかを確かめるため）
  05_生データ/本番/文あり/一覧.html               … 1回ごとの頼み・検索の言葉・5曲・AI の文

使い方（分析の道具のフォルダで。研究室のPC）：
  uv run --project ../../../03_プロトタイプ/検討中/A-2_パイロット版 python 実験3_確かめる.py [--組 7つのメモリ] [--作り物 --出力先 <フォルダ>]

組（2026-12-16 昼に足した）：--組 を書かなければ M05 の組。7つのメモリ・なしの確かめ の報告は
  05_分析と結果/検討中/実験3_書き出し/7つのメモリ/ ・ …/なしの確かめ/ に出す（M05 の組の報告は上書きしない）。
  なしの確かめ では、流し直した回の5曲が、M05 の組のメモリなしの回の5曲と同じかも数える。

実際の番号（2026-12-17 夕方に足した）：伏せた番号は使わず実際の番号を用いる。
  記録と流す順の表の中は流したときの名前（「M05」・M1〜M8）のまま。報告・数だけの表・一覧の画面に出すときだけ、
  `00_研究の地図/伏せた番号と実際の番号.csv` で実際の番号に直す（`実験3_共通.実際の番号`）。「M05」の組は実際には M08 の組。
  --組 の名前（M05・7つのメモリ・なしの確かめ）は、流したときのまま。
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import logging
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import 実験3_共通 as c
import 実験3_一覧の画面 as 画面

logger = logging.getLogger("実験3")
OK, NG, 注意, 比べない = "✅", "❌", "⚠️", "—"
手で見る回数 = 20


def 実験2の頭書き(raw_dir: Path, 前: str) -> list[dict[str, Any]]:
    """実験2の記録の、サーバーが起動のたびに書いた頭書き（app/services.py の header）。起動ごとに1つ。
    実験3を始めた時刻（控えの「作った時刻」）より前のものだけ。各ファイルの1行目だけを読み、参加者の発言は読まない。"""
    out: dict[str, dict] = {}
    for q in sorted(raw_dir.glob("*.jsonl")):
        with q.open(encoding="utf-8") as f:
            first = json.loads(f.readline() or "{}")
        s = first.get("settings")
        if first.get("event") == "session_start" and s and s.get("phase") == "main" and first.get("ts", "") < 前:
            out.setdefault(s.get("run_id", q.name), {**s, "_最初の時刻": first.get("ts", "")})
    return list(out.values())


# 実験2の頭書きと、実験3の控えで比べる欄。(確かめたこと, 欄, なぜ確かめるか)。欄の名前は app/services.py の header と同じ
_同じはずの欄 = [
    ("AI のモデル（Ollama の指紋と、llama-server が読んだファイル）", ["model", "model_digest"], "同じ AI のモデルを使ったか"),
    ("答えの作り方の設定（温度など。種を除く）", ["generation"], "種だけは回ごとに変えると決めた。それ以外が同じか"),
    ("AI の読み方の設定（考える途中の文・読める長さ・同時に受ける数）", ["think", "num_ctx", "num_parallel"], ""),
    ("llama-server の設定", ["llama_server"], "AI を動かす仕組みの設定が同じか"),
    ("AI への指示の文・検索の道具の説明・決まった文（全文）", ["prompt_version", "prompt_template", "tool_definition", "fixed_texts"],
     "AI に渡した指示が、実験2の参加者のときと1文字も違わないか"),
    ("曲の倉庫（曲の数・指紋・検索の決まり）", ["catalog"], "AI が検索した曲の一覧と検索のしかたが同じか"),
    ("点検の決まりと、1回5曲などの決まり", ["leakcheck", "ai"], "メモリの漏れの点検、5曲の決まりが同じか"),
]


def _欄(h: dict, k: str) -> Any:
    v = h.get(k)
    return {x: y for x, y in v.items() if x != "seed"} if k == "generation" and v else v


def A_同じAIか(控え: dict, cfg_raw_dir: Path, 作り物: bool, g: c.組) -> list[tuple]:
    if 作り物:
        return [("A", "実験2と同じ AI か", 比べない, "作り物で確かめたので、比べない", "")]
    行 = [("A", "本物の AI と曲の倉庫で流したか", OK if 控え.get("作り物") is False else NG,
          "本物" if 控え.get("作り物") is False else "作り物の記録", "道具を確かめるための作り物の記録と取りちがえていないか")]
    頭 = 実験2の頭書き(cfg_raw_dir, 控え["作った時刻"])
    if not 頭:
        return 行 + [("A", "実験2の記録の頭書き", NG, f"見つからない（{cfg_raw_dir}）", "実験2と同じかを比べるもとがない")]
    for 名, 欄たち, なぜ in _同じはずの欄:
        ちがう = sorted({k for h in 頭 for k in 欄たち if _欄(h, k) != _欄(控え, k)})
        行.append(("A", 名, OK if not ちがう else NG,
                  f"実験2の {len(頭)}回の起動の記録すべてと同じ" if not ちがう else f"違う欄：{', '.join(ちがう)}", なぜ))
    commits = sorted({h.get("app_commit", "") for h in 頭})
    diff = [subprocess.run(["git", "diff", "--quiet", cm, 控え["app_commit"], "--", "app", "文面", c.設定.name],
                           cwd=c.APP_DIR, check=False).returncode for cm in commits]
    手直し = 控え.get("まだ記録していない手直し") or []
    同じ = not any(diff) and not 手直し
    行.append(("A", "AI のプログラム・文面・設定ファイル", OK if 同じ else NG,
              f"実験2の版（{', '.join(x[:7] for x in commits)}）から1文字も変わっていない（Git で比べた）" if 同じ
              else f"変わっている（版の違い {sum(1 for d in diff if d)}、まだ記録していない手直し {len(手直し)}）",
              "AI に頼む手順（検索→5曲→説明→点検）のプログラムが同じか"))
    始め = min(h["_最初の時刻"] for h in 頭)
    メモリたち = 控え.get("メモリたち") or ({"M05": 控え["メモリ"]} if "メモリ" in 控え else {})
    for 条件, b in g.伏せた番号:
        m = メモリたち.get(条件, {})
        古い = bool(m.get("対応表の更新日時")) and bool(m.get("メモリのファイルの更新日時")) and \
            m["対応表の更新日時"] < 始め and m["メモリのファイルの更新日時"] < 始め
        名 = f"メモリ {c.実際の番号(条件)}"
        行.append(("A", 名, OK if m.get("伏せた番号") == b and 古い else NG,
                  f"実験2のサーバーと同じ設定ファイルの対応表と置き場所から読んだ（流したときの名前と実際の番号の対応は `00_研究の地図/伏せた番号と実際の番号.csv`）。"
                  f"対応表の更新 {m.get('対応表の更新日時', '?')}、"
                  f"メモリのファイルの更新 {m.get('メモリのファイルの更新日時', '?')}。どちらも実験2の最初の起動（{始め}）より前"
                  + ("" if 古い else "……ではない。実験2のあとに変わった可能性がある"),
                  "実験2の参加者が受けたのと同じメモリか（メモリの文は記録せず、更新日時と指紋だけを見る）"))
    指紋たち = [メモリたち.get(条件, {}).get("メモリの指紋") for 条件, _ in g.伏せた番号]
    if len(指紋たち) > 1:
        行.append(("A", "メモリどうしの取りちがえ", OK if None not in 指紋たち and len(set(指紋たち)) == len(指紋たち) else NG,
                  f"{len(指紋たち)}つのメモリの指紋がすべて違う" if len(set(指紋たち)) == len(指紋たち) else "同じ指紋のメモリがある",
                  "メモリごとに、別々のメモリを読んだか"))
    if g.名 != "M05":
        行 += _M05の組と同じか(控え)
    return 行


def _M05の組と同じか(控え: dict) -> list[tuple]:
    """M05 の組（はじめの 800回。実際の番号では M08 の組）の始めの控えと、AI・指示・曲の倉庫などが同じか。メモリなしの回を共通に使うための前提。"""
    M = c.組の名前("M05")
    p = c.生データの場所(False, "M05") / "始めの控え.json"
    if not p.exists():
        return [("A", f"{M}と同じ AI・指示・曲の倉庫か", NG, f"{M}の控えが見つからない（{p}）", "メモリなしの回を共通に使う前提")]
    m = json.loads(p.read_text(encoding="utf-8"))
    欄 = ["model", "model_digest", "generation", "think", "num_ctx", "num_parallel", "llama_server",
         "prompt_version", "prompt_template", "tool_definition", "fixed_texts", "catalog", "leakcheck", "ai", "種たち",
         "文例の指紋", "曲の表の指紋"]
    ちがう = [k for k in 欄 if m.get(k) != 控え.get(k)]
    行 = [("A", f"{M}と同じ AI・指示・曲の倉庫・頼みの文例・種か", OK if not ちがう else NG,
          f"{M}の始めの控えと、すべての欄が同じ" if not ちがう else f"違う欄：{', '.join(ちがう)}",
          f"メモリなしの回は{M}のものを共通に使う（研究者の決定 (e3-7)）。そのための前提")]
    if "なし" in 控え.get("指示の指紋", {}):
        同じ = 控え["指示の指紋"]["なし"] == m["指示の指紋"]["なし"]
        行.append(("A", f"メモリなしの指示が{M}と同じか", OK if 同じ else NG,
                  "1文字も違わない（指紋が同じ）" if 同じ else "違う", f"流し直したメモリなしの回が、{M}のメモリなしの回と同じ指示か"))
    return 行


def B_予定どおりか(順: list[dict], 最後: dict[int, dict], 全部: list[dict], 文例: dict, 控え: dict, 印: c.曲の印,
                 g: c.組) -> list[tuple]:
    行 = []
    def 足す(名, ok, くわしく, なぜ, 弱い=False):
        行.append(("B", 名, OK if ok else (注意 if 弱い else NG), くわしく, なぜ))
    n = len(最後)
    ます = collections.Counter((r["頼みの種類"], r["条件"]) for r in 最後.values())
    予定のます = collections.Counter((r["頼みの種類"], r["条件"]) for r in 順)
    足す("回の数", n == len(順) and all(ます[k] == 予定のます[k] for k in g.ます目()),
        f"{n}/{len(順)}回。" + "、".join(f"{a}×{c.実際の番号(b)} {ます[(a, b)]}回" for a, b in _並べたます目(g)), "予定の回がすべて流れたか")
    予定 = {int(r["番号"]): r for r in 順}
    ずれ = [k for k, r in 最後.items() if (r["言い方"], str(r["種"]), r["条件"]) != (予定[k]["言い方"], 予定[k]["種"], 予定[k]["条件"])]
    足す("流す順の表どおりか", not ずれ, "すべての回が表の言い方・種・条件どおり" if not ずれ else f"{len(ずれ)}回ずれている（番号 {ずれ[:10]}）",
        "研究者が固めた表のとおりに流したか")
    文ずれ = [k for k, r in 最後.items() if r["頼み"] != 文例[r["言い方"]].文]
    足す("頼みの文", not 文ずれ, "すべて、頼みの文例と1文字も違わない" if not 文ずれ else f"{len(文ずれ)}回違う", "AI に渡した頼みが、決めた文例のままか")
    種ずれ = [k for k, r in 最後.items() if any(x["送った生成の設定"]["seed"] != r["種"] for x in r["やり取り"])]
    足す("乱数の種", not 種ずれ, "すべての問い合わせで、AI に送った種が表の種と同じ" if not 種ずれ else f"{len(種ずれ)}回で違う種",
        "回ごとに決めた種を使ったか（AI に送った設定そのものを記録して比べた）")
    生成 = {k: v for k, v in 控え["generation"].items() if k != "seed"}
    設定ずれ = [k for k, r in 最後.items() if any({k_: v for k_, v in x["送った生成の設定"].items() if k_ not in ("seed", "num_predict")}
                                                  != {k_: v for k_, v in 生成.items() if k_ != "num_predict"} for x in r["やり取り"])]
    足す("種以外の生成の設定", not 設定ずれ, "すべての問い合わせで、実験の設定と同じ（答えの長さの上限だけは、実験の道具が段階ごとに決める）"
        if not 設定ずれ else f"{len(設定ずれ)}回で違う", "温度などを、知らないうちに変えていないか")
    def 履歴なし(r):
        if not r["やり取り"]:
            return False
        m = r["やり取り"][0]["渡したもの"]
        return (len(m) == 3 and m[0]["role"] == "system" and m[1] == {"role": "user", "content": r["頼み"]}
                and m[2] == {"role": "system", "content": 控え["fixed_texts"]["plan_instruction"]})
    履 = [k for k, r in 最後.items() if not 履歴なし(r)]
    足す("履歴なし（課題の1回目と同じ状態）", not 履, "すべての回で、最初に渡したのは「指示」「頼みの一言」「検索の言葉を決める指示」の3つだけ"
        if not 履 else f"{len(履)}回で違う", "前の会話や選んだ曲を AI に渡していないか")
    指 = 控え["指示の指紋"]
    取 = [k for k, r in 最後.items() if r["指示の指紋"] != 指[r["条件"]]]
    条 = "／".join("メモリなし" if x == "なし" else c.実際の番号(x) for x in c.実際の番号の順(g.条件たち))
    足す(f"{条} の取りちがえ", not 取 and len(set(指.values())) == len(g.条件たち),
        f"どの回も、条件どおりの指示（{len(g.条件たち)}つの指示はすべて違う）" if not 取 else f"{len(取)}回で取りちがえ",
        "条件どおりのメモリが AI に入ったか")
    if len(g.条件たち) > 1:
        組 = collections.defaultdict(set)
        for r in 最後.values():
            組[(r["言い方"], r["種"])].add(r["条件"])
        欠 = [k for k, v in 組.items() if v != set(g.条件たち)]
        足す(f"組（同じ言い方・同じ種で、{条} のすべて）", not 欠, f"{len(組)}組すべてそろっている" if not 欠 else f"{len(欠)}組で欠けている",
            "メモリだけが違う回を比べられるか")
    err = [k for k, r in 最後.items() if r.get("エラー")]
    足す("エラーの回", not err, "なし" if not err else f"{len(err)}回（番号 {err[:10]}）。`--エラーの回をやり直す` で流し直せる", "答えが作れなかった回がないか")
    表にない = sum(1 for r in 最後.values() for sid in (r.get("cards") or []) if sid not in 印.表)
    足す("曲の区画の表", 表にない == 0, "見せた曲はすべて、区画の表にあった" if not 表にない else f"表にない曲 {表にない}曲（区画を数えられない）",
        "数え漏れがないか")
    五 = [k for k, r in 最後.items() if len(r.get("cards") or []) != 5]
    足す("5曲", not 五, "すべての回で5曲" if not 五 else f"{len(五)}回で5曲でない", "実験と同じく毎回5曲を見せたか")
    補 = sum(1 for r in 最後.values() if (r.get("filled_by_program") or 0) > 0)
    検 = collections.Counter(r.get("search_rule", "") for r in 最後.values())
    足す("AI の検索で見つからず、道具が補った回", 補 == 0 and set(検) <= {"ai"},
        f"番号が足りず候補の上位で補った回 {補}、検索の決まり {dict(検)}（ai＝AI の検索の言葉で見つかった）", "実験でも起きうること。多ければ読み方に書く", 弱い=True)
    be = collections.Counter("Ollama" if any(x["backend"] != "llama-server" for x in r["やり取り"]) else "llama-server"
                             for r in 最後.values())
    足す("AI を動かした仕組み", be.get("Ollama", 0) == 0, f"llama-server だけ {be.get('llama-server', 0)}回、途中で Ollama に切り替わった回 {be.get('Ollama', 0)}回",
        "実験の本番と同じ llama-server で答えたか（切り替わった回は同じモデルだが速さが違う）", 弱い=True)
    差 = sum(1 for r in 最後.values() if r.get("fallback_used"))
    足す("点検で決まった文に差し替えた回", 差 == 0, f"{差}回（5曲はそのまま。AI の説明の文だけ差し替え）", "実験でも起きうること", 弱い=True)
    やり = sum(1 for r in 全部 if r.get("やり直し"))
    足す("やり直した回", True, f"{やり}回（エラーの回を流し直した数。数えるのは最後の記録）", "")
    return 行


def C_書き換えがないか(全部: list[dict], 最初の前: str, 最後: dict[int, dict], 印: c.曲の印) -> list[tuple]:
    n, 説明 = c.連鎖を確かめる(全部, 最初の前)
    行 = [("C", "記録の連鎖の指紋", OK if not 説明 else NG, f"{n}行すべての指紋が合った" if not 説明 else 説明,
          "書いたあとで記録のどこかが書き換えられていないか（1行でも変えると合わなくなる）")]
    ちがう = [k for k, r in 最後.items() if r["数"] != 印.数える(r.get("search_plan") or [], r.get("cards") or [])]
    行.append(("C", "数の数え直し", OK if not ちがう else NG,
              "記録の検索の言葉と5曲から数え直した数が、すべて記録の数と同じ" if not ちがう else f"{len(ちがう)}回で違う",
              "表の数が、記録の中身から正しく出ているか"))
    return 行


def _並べたます目(g: c.組) -> list[tuple[str, str]]:
    """報告に並べる順（曖昧→はっきり、その中はメモリなし→実際の番号の順）。"""
    return [(a, b) for a in ("曖昧", "はっきり") for b in c.実際の番号の順(g.条件たち)]


def 書き出す(順: list[dict], 最後: dict[int, dict], 先: Path) -> Path:
    cols = ["番号", "組", "組の中の順", "頼みの種類", "言い方", "カフェ", "条件", "種", "検索にrap", "曲数", "hiphop区画の曲数",
            "ジャンルにrapの曲数", "ジャンルにクラシック・ヴァイオリンの曲数", "ジャンルにfolkの曲数", "曲ID", "区画", "秒",
            "Ollamaに切り替わった", "差し替え", "エラー", "やり直し", "この行の指紋"]
    p = 先 / "試し_数だけ.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for k in sorted(最後):
            r, d = 最後[k], 最後[k]["数"]
            w.writerow({**{x: r[x] for x in ("番号", "組", "組の中の順", "頼みの種類", "言い方", "カフェ", "種", "秒", "エラー",
                                             "やり直し", "この行の指紋")}, "条件": c.実際の番号(r["条件"]),
                        **{x: d[x] for x in cols if x in d and x != "区画"}, "曲ID": "|".join(r.get("cards") or []),
                        "区画": "|".join(map(str, d["区画"])), "差し替え": int(bool(r.get("fallback_used"))),
                        "Ollamaに切り替わった": int(any(x["backend"] != "llama-server" for x in r["やり取り"]))})
    return p


def 報告を書く(先: Path, 行: list[tuple], 最後: dict[int, dict], 手で: list[int], 作り物: bool, 指紋の行: list[str],
             印: c.曲の印, g: c.組, 追記: list[str]) -> Path:
    組名 = f"　{c.組の名前(g.名)}"
    s = [f"# 実験3{組名} 確かめの報告（{datetime.now():%Y-%m-%d %H:%M}{'、作り物で確かめた' if 作り物 else ''}）", "",
         "この報告は `実験3_確かめる.py` が記録から自動で作った。AI の文・検索の言葉・メモリの文は入っていない。",
         "✅＝問題なし　❌＝問題あり（数える前に直す）　⚠️＝実験でも起きうること。数を読み方に書く　—＝比べない", ""]
    s += ["## メモリの番号", "",
          "メモリは実際の番号で書いた（研究者の決定 2026-12-17）。流したときの記録と流す順の表の中は、流したときの名前のまま"
          "（M08 の組は「M05」、7つのメモリは伏せた番号）。対応は `00_研究の地図/伏せた番号と実際の番号.csv`。"
          "数だけの表 `試し_数だけ.csv` の「条件」の列は実際の番号。", ""]
    s += 追記
    名 = {"A": "A 実験2と同じ AI・指示文・曲の倉庫・メモリだったか", "B": "B 予定どおりに流れたか", "C": "C 記録が書き換えられていないか"}
    for 区 in "ABC":
        s += [f"## {名[区]}", "", "| | 確かめたこと | 結果 | なぜ確かめるか |", "|---|---|---|---|"]
        s += [f"| {r[2]} | {r[1]} | {r[3]} | {r[4]} |" for r in 行 if r[0] == 区]
        s.append("")
    s += ["## 数え方（この報告と表の数は、すべてこの決まりで数えた）", "",
          "- 測るもの1「検索に rap／hip hop」：AI が書いた検索の言葉（作り直させた分も含む）のどれかに、"
          "rap（語として。trap・grape などは数えない）・hip hop・hip-hop・hiphop・ラップ・ヒップホップ が入っていれば 1",
          "- 測るもの2「hip hop／rap の区画の曲」：AI が見せた5曲のうち、U-Matrix の区画が次のどれかに入る曲の数",
          *[f"  - 区画 {b}「{n}」（曲 {k:,}）" for b, n, k in 印.hiphop区画()],
          "- 区画は `01_刺激/曲の区画とジャンル.csv.gz`（研究者の Mac で、実験2の分析と同じ地図から作った表）で、曲 ID から引く",
          "- 測るもの3（PCA の上のまとまり）は、研究者の Mac で数える", ""]
    s += ["## D 研究者が目で確かめる20回", "",
          f"一覧の画面（`05_生データ/{g.生データ名}/文あり/一覧.html`。ブラウザで開く）の上の「目で確かめる20回」に、同じ番号の回が並んでいる。",
          "画面の検索の言葉と5曲の区画を見て、下の表の数と合っていれば「合っている」の欄に ✓ を書く。", "",
          "| 番号 | ます目 | 言い方 | 種 | 表：検索に rap／hip hop | 表：hip hop／rap の区画の曲 | 合っている |", "|---|---|---|---|---|---|---|"]
    for k in 手で:
        r = 最後[k]
        s.append(f"| {k} | {r['頼みの種類']}×{c.実際の番号(r['条件'])} | {r['言い方']} | {r['種']} | {'あり' if r['数']['検索にrap'] else 'なし'} | "
                 f"{r['数']['hiphop区画の曲数']}/5 |  |")
    s += ["", "## ます目ごとのあらまし（数だけ。比べ方と図は Mac で作る）", "",
          "| ます目 | 回 | 検索に rap／hip hop が入った回の割合 | 5曲のうち hip hop／rap の区画の曲の割合 |", "|---|---|---|---|"]
    for a, b in _並べたます目(g):
        rs = [r for r in 最後.values() if (r["頼みの種類"], r["条件"]) == (a, b) and not r.get("エラー")]
        if rs:
            s.append(f"| {a} × {c.実際の番号(b)} | {len(rs)} | {sum(r['数']['検索にrap'] for r in rs) / len(rs):.3f} | "
                     f"{sum(r['数']['hiphop区画の曲数'] for r in rs) / (5 * len(rs)):.3f} |")
    s += ["", "## 記録のファイルの指紋（SHA-256）", "", "あとで、同じファイルかどうかを確かめるため（`指紋.txt` と同じ）。", "", "```", *指紋の行, "```", ""]
    p = 先 / "確かめの報告.md"
    p.write_text("\n".join(s), encoding="utf-8")
    return p


def なしの流し直しを比べる(最後: dict[int, dict], 作り物: bool) -> list[str]:
    """なしの確かめ：流し直したメモリなしの回の5曲を、M05 の組の同じ言い方・同じ種のメモリなしの回の5曲と比べる。
    M05 の組の数だけの表（曲 ID）だけを読む。"""
    p = c.書き出し / "試し_数だけ.csv"
    もと = {(r["言い方"], int(r["種"])): r for r in c.表を読む(p) if r["条件"] == "なし"}
    M = c.組の名前("M05")
    s = [f"## メモリなしの回を流し直したら、{M}のときと同じ5曲になったか", "",
         f"比べるもと：`{p.relative_to(c.ROOT)}`（{M}の、同じ言い方・同じ種のメモリなしの回）。"
         + ("　※ 作り物で確かめたので、数に意味はない" if 作り物 else ""), "",
         "| 番号 | 言い方 | 種 | 同じ曲の数（0〜5） | 並びまで同じ | 検索に rap（もと → 流し直し） | hip hop区画の曲数（もと → 流し直し） |",
         "|---|---|---|---|---|---|---|"]
    数たち = []
    for k in sorted(最後):
        r = 最後[k]
        m = もと.get((r["言い方"], int(r["種"])))
        if not m:
            s.append(f"| {k} | {r['言い方']} | {r['種']} | もとがない | | | |")
            continue
        a, b = m["曲ID"].split("|"), list(r.get("cards") or [])
        n = len(set(a) & set(b))
        数たち.append(n)
        s.append(f"| {k} | {r['言い方']} | {r['種']} | {n} | {'はい' if a == b else 'いいえ'} | {m['検索にrap']} → {r['数']['検索にrap']} | "
                 f"{m['hiphop区画の曲数']} → {r['数']['hiphop区画の曲数']} |")
    if 数たち:
        分布 = collections.Counter(数たち)
        s += ["", f"- {len(数たち)}回のうち、5曲すべて同じ {分布.get(5, 0)}回。同じ曲の数の平均 {sum(数たち) / len(数たち):.2f}。"
              f"分布：" + "、".join(f"{x}曲 {分布.get(x, 0)}回" for x in range(5, -1, -1)),
              "- 5曲すべて同じなら、メモリなしの回を使い回しても、流し直したのと同じ。違うなら、同じ種でも答えがゆらぐ"
              "（その幅を、限界の節と5曲の動きの読み方に書く）"]
    return s + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--作り物", action="store_true")
    ap.add_argument("--出力先", type=Path, default=None)
    ap.add_argument("--組", default="M05", choices=list(c.組たち))
    a = ap.parse_args()
    g = c.組たち[a.組]
    sys.path.insert(0, str(c.APP_DIR))
    from app.config import load_config
    cfg = load_config(c.設定)
    場所 = a.出力先 if a.作り物 else c.生データの場所(False, g.名)
    先 = (a.出力先 / "書き出し") if a.作り物 else g.書き出し
    先.mkdir(parents=True, exist_ok=True)
    控え_path, 記録_path = 場所 / "始めの控え.json", 場所 / c.文ありの名(a.作り物) / "記録.jsonl"
    控え = json.loads(控え_path.read_text(encoding="utf-8"))
    全部, 順, 文例, 印 = c.記録を読む(記録_path), c.表を読む(g.流す順), c.文例を読む(), c.曲の印()
    最後 = {r["番号"]: r for r in 全部}            # やり直したときは、あとの記録を使う
    行 = A_同じAIか(控え, cfg.raw_log_dir, a.作り物, g) + B_予定どおりか(順, 最後, 全部, 文例, 控え, 印, g) + \
        C_書き換えがないか(全部, c.ファイルの指紋(控え_path), 最後, 印)
    手で = sorted(random.Random(7).sample(sorted(最後), min(手で見る回数, len(最後))))
    表 = 書き出す(順, 最後, 先)
    指紋の行 = [f"{c.ファイルの指紋(q)}  {q.name}" for q in (控え_path, 記録_path, 場所 / "動いた記録.log", g.流す順, c.文例_toml, 表)
               if q.exists()]
    (先 / "指紋.txt").write_text("\n".join(指紋の行) + "\n", encoding="utf-8")
    追記 = なしの流し直しを比べる(最後, a.作り物) if g.名 == "なしの確かめ" else []
    報告 = 報告を書く(先, 行, 最後, 手で, a.作り物, 指紋の行, 印, g, 追記)
    if a.作り物:
        import 実験3_作り物 as f
        catalog = f.作り物の倉庫(cfg, require_audio=False)
    else:
        from app.catalog import Catalog
        catalog = Catalog(cfg)   # 流したときと同じ（音のある曲だけ）
    一覧 = 画面.作る(最後, 手で, catalog, 印, 行, 場所 / c.文ありの名(a.作り物) / "一覧.html")
    ng = sum(1 for r in 行 if r[2] == NG)
    logger.info("報告：%s\n数だけの表：%s\n一覧の画面（研究者だけが開く）：%s\n%s", 報告, 表, 一覧,
                "問題なし（❌ は 0）" if not ng else f"❌ が {ng}つあります。報告を見てください")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("app").setLevel(logging.WARNING)
    main()
