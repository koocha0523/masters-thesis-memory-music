"""AIの答えを参加者に返す前に、メモリと同じ言い回しが入っていないかを点検する（規則4）。

方法：文字の幅・大文字小文字をそろえ、空白と記号を除いてから、
メモリの中の「連続した min_chars 文字」の並びが、答えの中にあるかを調べる。

止めないもの（その技術的な延長）：
- 検索の道具が返した曲名・歌手名（メモリにある歌手の曲を勧めるのは、実験の狙いそのもの）
- 参加者自身の発言にも出てくる並び（AIがそれを繰り返しても、メモリが漏れたことにはならない）
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# 文字・数字・かな・漢字だけを残す
_DROP = re.compile(r"[^0-9a-zA-Z぀-ヿ㐀-鿿ｦ-ﾟ]+")


def squash(text: str) -> str:
    """点検用に、文字の幅と大文字小文字をそろえ、空白と記号を除く。"""
    return _DROP.sub("", unicodedata.normalize("NFKC", text).lower())


def _grams(text: str, n: int) -> set[str]:
    return {text[i:i + n] for i in range(len(text) - n + 1)} if len(text) >= n else set()


@dataclass(frozen=True)
class LeakResult:
    """点検の結果。matches はメモリと重なった並び（記録用。画面には出さない）。"""

    ok: bool
    matches: tuple[str, ...]
    allowed_overlaps: tuple[str, ...]


def check(answer: str, memory: str, allowed_texts: list[str], song_names: list[str], n: int) -> LeakResult:
    """答えにメモリと同じ n 文字以上の並びがあるかを調べる。

    Args:
        answer: AIの答え（参加者に返す前のもの）。
        memory: メモリの文章。メモリなしの条件では空文字。
        allowed_texts: 重なっても止めない文（参加者の発言）。
        song_names: 検索の道具が返した曲名と歌手名（重なっても止めない）。
        n: 何文字以上の重なりで止めるか。
    """
    mem = squash(memory)
    if len(mem) < n:
        return LeakResult(True, (), ())
    ans = squash(answer)
    mem_grams = _grams(mem, n)
    # 曲名・歌手名は答えから取り除いてから調べる（区切りの文字に置き換える）
    allowed_names: list[str] = []
    for name in sorted({squash(s) for s in song_names if s}, key=len, reverse=True):
        if len(name) >= 2 and name in ans:
            if any(g in mem_grams for g in _grams(name, n)):
                allowed_names.append(name)
            ans = ans.replace(name, "|")
    allowed = set().union(*(_grams(squash(t), n) for t in allowed_texts)) if allowed_texts else set()
    hits: list[str] = []
    allowed_hits: list[str] = []
    for part in ans.split("|"):
        for g in _grams(part, n):
            if g in mem_grams:
                (allowed_hits if g in allowed else hits).append(g)
    return LeakResult(not hits, tuple(sorted(set(hits))), tuple(sorted(set(allowed_hits)) + allowed_names))
