"""言葉を数える道具（分析案 2026-11-25 の C2）。文を表示せず、数だけを出す。

読むもの：書き出しの `文あり/発言_文.csv`・`文あり/AIの答え_文.csv`（この道具だけが読む）と、数の表。
出すもの：数と割合だけ。言葉そのもの・文・曲名は、画面にもファイルにも出さない。
止まったときは、エラーの種類と行の番号だけを出す（過程_共通.safe_errors）。

言葉の切り分け：日本語は janome（文を単語に切る道具。純粋な Python で動く。分析案 9-4 の fugashi は、研究室のPCの
  Python 3.15 では組み立てられなかったので代わりに使う）。名詞・動詞・形容詞の元の形だけを使う。英語は空白などで切って小文字にする。
  よく出るだけで意味の薄い言葉（STOP）は数えない。
ジャンル名の辞書：カフェの曲の一覧の genres に出てくる名前（英語）と、下の JA（日本語・カタカナの言い方 → 英語の名前）。
  文の中に出てきたジャンルを、長い名前から順に探し（"dream pop" を "pop" と二重に数えない）、異なるジャンルの数を数える。
対比の言葉：分析案 9-4 の CONTRAST。

  C2  発言：文字数、ジャンルの数。AIの検索の言葉：検索の数、言葉の数、ジャンルの数、言葉の種類の数
  G2  ターン k のAIの検索の言葉を、(1) その回までの参加者の発言にある、(2) 発言になく、前の回までのAIの検索にある（AIのくり返し）、
      (3) どちらにもなく、AIに知らせた「いま選んでいる曲」の曲名・歌手名にある、(4) どこにもない（AIが足した）、に分けた割合。
      すべての言葉で数えたものと、ジャンルの名前だけで数えたものの2つ（日本語の発言と英語の検索の言葉は、ジャンル以外は
      つながらないので、すべての言葉の (4) は多めに出る。ジャンルだけのほうが言語の違いに強い）
  G3  課題1と課題2の最初の発言：ジャンルの数、対比の言葉の数、取り込み（その発言の言葉のうち、前の課題でAIが使った言葉
      （答えの文と検索の言葉）にあったものの割合）。課題1の取り込みは練習の課題のAIの言葉と比べる（基準）

使い方（分析の道具のフォルダで）:
    uv run --with janome python 言葉を数える.py --表 <書き出し> --名前 <名前> --出力 <フォルダ>
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import 過程_共通 as c

JA = {"ジャズ": "jazz", "ボサノバ": "bossa nova", "ボサノヴァ": "bossa nova", "ボサ": "bossa nova", "クラシック": "classical",
      "ロック": "rock", "ポップス": "pop", "ポップ": "pop", "ヒップホップ": "hip hop", "ソウル": "soul", "ファンク": "funk",
      "ブルース": "blues", "フォーク": "folk", "カントリー": "country", "レゲエ": "reggae", "ラテン": "latin", "サンバ": "samba",
      "エレクトロニカ": "electronica", "エレクトロニック": "electronic", "エレクトロ": "electro", "アンビエント": "ambient",
      "ローファイ": "lo-fi", "ロウファイ": "lo-fi", "lofi": "lo-fi", "チルアウト": "chillout", "チル": "chillout", "ハウス": "house",
      "テクノ": "techno", "アールアンドビー": "rhythm and blues", "r&b": "rhythm and blues", "rnb": "rhythm and blues",
      "インディー": "indie", "インディ": "indie", "シティポップ": "city pop", "シティ・ポップ": "city pop", "j-pop": "j-pop",
      "jpop": "j-pop", "ジェイポップ": "j-pop", "ラウンジ": "lounge", "ネオソウル": "neo soul", "ゴスペル": "gospel", "メタル": "metal",
      "パンク": "punk", "ディスコ": "disco", "シンガーソングライター": "singer-songwriter", "ドリームポップ": "dream pop",
      "シューゲイザー": "shoegaze", "オルタナ": "alternative", "オルタナティブ": "alternative", "ニューエイジ": "new age",
      "イージーリスニング": "easy listening", "スウィング": "swing", "スイング": "swing", "ビバップ": "bebop", "フュージョン": "fusion",
      "ラップ": "rap", "ケルト": "celtic", "アイリッシュ": "celtic", "シャンソン": "chanson", "ワールド": "world", "kpop": "k-pop",
      "k-pop": "k-pop", "ケーポップ": "k-pop", "トリップホップ": "trip hop", "ダウンテンポ": "downtempo", "サウンドトラック": "soundtrack",
      "サントラ": "soundtrack", "スムースジャズ": "smooth jazz", "スムーズジャズ": "smooth jazz", "アシッドジャズ": "acid jazz",
      "ビッグバンド": "big band", "ブルーグラス": "bluegrass", "モータウン": "motown", "ドローン": "drone", "ミニマル": "minimal",
      "ボーカルジャズ": "vocal jazz", "ジャズピアノ": "jazz piano", "チルホップ": "chillhop", "ディープハウス": "deep house"}
CONTRAST = ["違う", "違っ", "ちがう", "ちがっ", "今度は", "さっき", "先ほど", "前の", "前より", "前回", "もっと", "より", "逆に", "反対",
            "変えて", "別の"]
STOP = {"曲", "音楽", "カフェ", "店", "お店", "提案", "選ぶ", "合う", "流す", "探す", "お願い", "する", "ある", "いる", "なる",
        "思う", "くださる", "下さる", "欲しい", "ほしい", "こと", "もの", "よう", "の", "ん", "さん", "いい", "良い", "よい",
        "the", "a", "an", "and", "of", "for", "with", "in", "to", "music", "song", "songs", "cafe", "café", "playlist", "bgm"}
WORD_POS = ("名詞", "動詞", "形容詞")


class Words:
    def __init__(self, genres: list[str]) -> None:
        from janome.tokenizer import Tokenizer
        self.tok = Tokenizer()
        names = {g.lower(): g.lower() for g in genres if g} | {k.lower(): v for k, v in JA.items()}
        self.names = sorted(names.items(), key=lambda kv: -len(kv[0]))
        self.cache: dict[str, set[str]] = {}

    def genres(self, text: str) -> set[str]:
        """文の中のジャンル（英語の名前にそろえる）。長い名前から探し、見つけた所は消してから次を探す。"""
        t = str(text or "").lower()
        found = set()
        for k, v in self.names:
            pat = re.escape(k)
            if re.fullmatch(r"[a-z0-9 &\-]+", k):
                pat = rf"(?<![a-z]){pat}(?![a-z])"
            if re.search(pat, t):
                found.add(v)
                t = re.sub(pat, " ", t)
        return found

    def words(self, text: str) -> set[str]:
        """内容の言葉（日本語は元の形、英語は小文字）。ジャンルの名前は英語の名前にそろえて入れる。"""
        t = str(text or "")
        if t in self.cache:
            return self.cache[t]
        g = self.genres(t)
        out = set(g)
        for w in self.tok.tokenize(t):
            pos = w.part_of_speech.split(",")[0]
            base = (w.base_form if w.base_form != "*" else w.surface).lower()
            if re.fullmatch(r"[a-z][a-z0-9'\-]*", base):
                if base not in STOP:
                    out.add(base)
            elif pos in WORD_POS and base not in STOP and len(base) > 1:
                out.add(JA.get(base, base))
        self.cache[t] = out
        return out


def split_q(q) -> list[str]:
    return [x for x in re.split(r"[｜|]", str(q)) if x.strip()] if isinstance(q, str) else []


def g2_rows(D: c.Data, U: pd.DataFrame, A: pd.DataFrame, W: Words, names: dict[str, str]) -> pd.DataFrame:
    rows = []
    for (pid, task), a in A[A.task.isin(["task1", "task2"])].groupby(["participant_id", "task"]):
        a = a.sort_values("turn")
        u = U[(U.participant_id == pid) & (U.task == task)].sort_values("turn")
        T = D.T[(D.T.participant_id == pid) & (D.T.task == task)].set_index("turn")
        prev_q: set[str] = set()
        prev_qg: set[str] = set()
        for k, r in enumerate(a.itertuples()):
            said = set().union(*[W.words(x) for x in u[u.turn <= r.turn].text]) if len(u) else set()
            said_g = set().union(*[W.genres(x) for x in u[u.turn <= r.turn].text]) if len(u) else set()
            ts = T.ts.get(r.turn) if r.turn in T.index else None
            picks = D.picked_at(pid, task, ts) if ts is not None and pd.notna(ts) else []
            note = set().union(*[W.words(names.get(s, "")) for s in picks]) if picks else set()
            note_g = set().union(*[W.genres(names.get(s, "")) for s in picks]) if picks else set()
            qs = split_q(r.queries)
            qw = set().union(*[W.words(q) for q in qs]) if qs else set()
            qg = set().union(*[W.genres(q) for q in qs]) if qs else set()
            row = dict(participant_id=pid, task=task, k=min(k + 1, 6), 検索の数=len(qs), 言葉の数=len(qw), ジャンルの数=len(qg))
            for tag, words, s, p, n in (("", qw, said, prev_q, note), ("ジャンル_", qg, said_g, prev_qg, note_g)):
                if not words:
                    continue
                c1 = words & s
                c2 = (words - s) & p
                c3 = (words - s - p) & n
                c4 = words - s - p - n
                for i, part in enumerate((c1, c2, c3, c4), 1):
                    row[f"{tag}({i})"] = len(part) / len(words)
            prev_q |= qw
            prev_qg |= qg
            rows.append(row)
    return pd.DataFrame(rows)


def g3_rows(U: pd.DataFrame, A: pd.DataFrame, W: Words) -> pd.DataFrame:
    rows = []
    before = {"task1": "practice", "task2": "task1"}
    for (pid, task), u in U[U.task.isin(["task1", "task2"])].groupby(["participant_id", "task"]):
        first = u.sort_values("turn").iloc[0].text
        ws = W.words(first)
        a = A[(A.participant_id == pid) & (A.task == before[task])]
        ai_words = set()
        for r in a.itertuples():
            ai_words |= W.words(r.text)
            for q in split_q(r.queries):
                ai_words |= W.words(q)
        t = str(first or "")
        rows.append(dict(participant_id=pid, task=task, 文字数=len(t), ジャンルの数=len(W.genres(t)),
                         ジャズ=int("jazz" in W.genres(t)), 対比の言葉の数=sum(t.count(x) for x in CONTRAST),
                         言葉の数=len(ws), 取り込み=len(ws & ai_words) / len(ws) if ws else np.nan))
    return pd.DataFrame(rows)


@c.safe_errors
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--表", type=Path, required=True)
    ap.add_argument("--地図", type=Path, default=c.HERE / "データ/地図_音.npz")
    ap.add_argument("--名前", required=True)
    ap.add_argument("--出力", type=Path, required=True)
    a = ap.parse_args()
    D = c.load(a.表, a.地図)
    keep = set(D.P.participant_id)
    U = c.read(a.表 / "文あり/発言_文.csv")
    A = c.read(a.表 / "文あり/AIの答え_文.csv")
    U, A = U[U.participant_id.isin(keep)], A[A.participant_id.isin(keep)]
    cat = pd.read_csv(c.HERE / "データ/カフェの曲の一覧.csv", usecols=["genres"]).genres.dropna().str.split("|").explode().unique()
    W = Words(list(cat))
    names = {}
    for t in (D.OPS, D.S):
        if "artist" in t and "song" in t:
            names.update({r.song_id: f"{r.song} {r.artist}" for r in t.itertuples()})
    cond = D.P.set_index("participant_id")[["condition", "memory_id"]]
    # C2
    U2 = U[U.task.isin(["task1", "task2"])].copy()
    U2["k"] = U2.groupby(["participant_id", "task"]).turn.rank(method="first").clip(upper=6).astype(int)
    U2["文字数"] = U2.text.fillna("").str.len()
    U2["ジャンルの数"] = [len(W.genres(x)) for x in U2.text]
    U2 = U2.drop(columns=["text"]).join(cond, on="participant_id")
    G2 = g2_rows(D, U, A, W, names).join(cond, on="participant_id")
    G3 = g3_rows(U, A, W).join(cond, on="participant_id")
    out = a.出力
    (out / "参加者ごと_Gitに入れない").mkdir(parents=True, exist_ok=True)
    for nm, t in (("発言", U2), ("G2", G2), ("G3", G3)):
        t.to_csv(out / "参加者ごと_Gitに入れない" / f"言葉_{nm}_{a.名前}.csv", index=False)
    lab = lambda t: t.assign(condition=t.condition.map(c.LABEL))  # noqa: E731
    c2u = lab(U2).groupby(["task", "condition", "k"])[["文字数", "ジャンルの数"]].mean().reset_index()
    c2a = lab(G2).groupby(["task", "condition", "k"])[["検索の数", "言葉の数", "ジャンルの数"]].mean().reset_index()
    parts = [x for x in ("(1)", "(2)", "(3)", "(4)", "ジャンル_(1)", "ジャンル_(2)", "ジャンル_(3)", "ジャンル_(4)") if x in G2]
    g2t = lab(G2).groupby(["task", "condition"])[parts].mean().reset_index()
    g2k = lab(G2).groupby(["task", "condition", "k"])[[p for p in parts if not p.startswith("ジャンル")]].mean().reset_index()
    pp = G2.groupby(["participant_id", "task", "condition", "memory_id"])[parts].mean().reset_index()
    g2c = pd.DataFrame([c.compare(pp[pp.task == "task2"], p, f"課題2 {p}") for p in parts]
                       + [c.compare(pp[pp.task == "task1"], p, f"課題1 {p}（確かめ）") for p in parts])
    g3t = lab(G3).groupby(["task", "condition"])[["文字数", "ジャンルの数", "ジャズ", "対比の言葉の数", "言葉の数", "取り込み"]].mean().reset_index()
    g3c = pd.DataFrame([c.compare(G3[G3.task == "task2"], k, f"課題2の最初の発言 {k}") for k in
                        ("ジャンルの数", "ジャズ", "対比の言葉の数", "取り込み")])
    pair = []
    for k in ("ジャンルの数", "ジャズ", "対比の言葉の数", "取り込み", "文字数"):
        w = G3.pivot_table(index="participant_id", columns="task", values=k).dropna()
        if len(w) > 1:
            t = stats.ttest_rel(w.task2, w.task1)
            pair.append({"指標": k, "人数": len(w), "課題1": w.task1.mean(), "課題2": w.task2.mean(), "差（2−1）": (w.task2 - w.task1).mean(),
                         "p（対応のある t）": t.pvalue})
    L = [f"# 言葉を数える（{a.名前}）", "", "**途中の約50人（アーリー版）。募集は続いている。論文の最終の結果ではない。**", "",
         f"- 使った人：{len(keep)}人。発言 {len(U2)}件、AIの答え {int(A.task.isin(['task1', 'task2']).sum())}件（課題1・2）。文は表示していない。",
         f"- ジャンル名の辞書：曲の一覧の {len(cat)}個 ＋ 日本語の言い方 {len(JA)}個（道具の中の JA）。対比の言葉：{'、'.join(CONTRAST)}", "",
         "## C2 発言（条件×課題×回の平均。6＝6回目以降）", "", c.md(c2u, 3), "",
         "## C2 AIの検索の言葉", "", c.md(c2a, 3), "",
         "## G2 AIの検索の言葉は、どこから来たか（割合の平均）", "",
         "(1) その回までの参加者の発言にある、(2) 発言になく、前の回までのAIの検索にある（くり返し）、(3) どちらにもなく、"
         "知らせた「いま選んでいる曲」の曲名・歌手名にある、(4) どこにもない（AIが足した）。「ジャンル_」はジャンルの名前だけで数えたもの。", "",
         c.md(g2t, 3), "", "### 回ごと（すべての言葉）", "", c.md(g2k, 3), "",
         "### 条件の比べ（1人ずつ平均してから。主：メモリごとにまとめた Welch）", "", c.md(g2c), "",
         "## G3 課題の最初の発言", "", c.md(g3t, 3), "",
         "### 課題1 → 課題2（同じ人で比べる。両方の条件をまとめる）", "", c.md(pd.DataFrame(pair)), "",
         "### 課題2の最初の発言の条件の比べ（最初の発言はメモリのAIの答えより前なので、差はないはず）", "", c.md(g3c), "",
         "取り込み：課題1は練習の課題のAIの言葉、課題2は課題1のAIの言葉と比べた割合。", ""]
    (out / f"言葉を数える_{a.名前}.md").write_text("\n".join(L), encoding="utf-8")
    print(f"終わりました：{out / f'言葉を数える_{a.名前}.md'}（発言 {len(U2)}件）")


if __name__ == "__main__":
    main()
