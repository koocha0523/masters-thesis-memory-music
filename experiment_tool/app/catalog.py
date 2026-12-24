"""曲の一覧（Music4All のうちカフェ向けの曲）と、その検索。

参加者の検索と、AIの検索の道具は、どちらもこのファイルの search() を使う（同じ方法で検索する）。
Music4All のフォルダは読むだけで、書き換えない。
"""

from __future__ import annotations

import csv
import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .config import Config

logger = logging.getLogger(__name__)

csv.field_size_limit(10_000_000)


@dataclass(frozen=True)
class Song:
    """一覧の1曲。"""

    id: str
    artist: str
    song: str
    album: str
    genres: tuple[str, ...]
    tags: tuple[str, ...]
    lang: str
    year: str
    popularity: float

    def card(self, n_tags: int = 5) -> dict:
        """画面とAIに渡す形（曲のID、歌手名、曲名、主なタグ）。"""
        return {
            "id": self.id,
            "artist": self.artist,
            "song": self.song,
            "tags": list(self.tags[:n_tags]),
        }


def normalize(text: str) -> str:
    """文字の幅と大文字小文字をそろえる。"""
    return unicodedata.normalize("NFKC", text).lower().strip()


def _read_tsv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f, delimiter="\t")}


def _split(value: str) -> tuple[str, ...]:
    return tuple(t.strip().lower() for t in value.split(",") if t.strip())


class Catalog:
    """カフェ向けの曲の一覧。起動時に1回だけ作る。"""

    def __init__(self, cfg: Config, require_audio: bool = True) -> None:
        """require_audio=False は、音のファイルを運ぶ前にAIの速さだけを測るとき専用（実験のサーバーでは使わない）。"""
        self.cfg = cfg
        self.require_audio = require_audio
        self.songs: dict[str, Song] = {}
        self._load()

    def _load(self) -> None:
        d = self.cfg.music4all_dir
        info = _read_tsv(d / "id_information.csv")
        genres = _read_tsv(d / "id_genres.csv")
        tags = _read_tsv(d / "id_tags.csv")
        langs = _read_tsv(d / "id_lang.csv")
        meta = _read_tsv(d / "id_metadata.csv")
        audio_dir = d / "audios"
        missing_audio = 0
        for sid, row in info.items():
            g = _split(genres.get(sid, {}).get("genres", ""))
            t = _split(tags.get(sid, {}).get("tags", ""))
            if not self._is_cafe(g, t):
                continue
            if self.require_audio and not (audio_dir / f"{sid}.mp3").exists():
                missing_audio += 1
                continue
            m = meta.get(sid, {})
            try:
                pop = float(m.get("popularity") or 0.0)
            except ValueError:
                pop = 0.0
            self.songs[sid] = Song(
                id=sid,
                artist=row.get("artist", ""),
                song=row.get("song", ""),
                album=row.get("album_name", ""),
                genres=g,
                tags=t,
                lang=langs.get(sid, {}).get("lang", ""),
                year=str(m.get("release", "")),
                popularity=pop,
            )
        # 検索のたびに文字をそろえ直さないよう、先にそろえておく（全曲を使うときに速くするため）
        self._index = []
        for s in self.songs.values():
            row = (s.id, normalize(s.artist), normalize(s.song), normalize(s.album), ",".join(s.genres), ",".join(s.tags))
            self._index.append(row + ("|".join(row[1:]),))  # 最後は、語が含まれるかを先に速く調べるためのつなげた文字列
        logger.info("一覧の曲: %d曲（音のファイルがなく外した曲: %d）", len(self.songs), missing_audio)

    def _is_cafe(self, genres: tuple[str, ...], tags: tuple[str, ...]) -> bool:
        """設定の include_terms / exclude_terms で、カフェ向けかどうかを決める。

        include_terms が空なら、絞らない（exclude_terms に当たる曲だけ外す。exclude_terms も空なら全曲）。
        """
        joined_g = ",".join(genres)
        if any(x in joined_g for x in self.cfg.exclude_terms):
            return False
        if not self.cfg.include_terms:
            return True
        joined = joined_g + "," + ",".join(tags)
        return any(x in joined for x in self.cfg.include_terms)

    def fingerprint(self) -> str:
        """曲の一覧の中身を表す短い識別子（記録用）。"""
        h = hashlib.sha256("\n".join(sorted(self.songs)).encode()).hexdigest()
        return h[:16]

    def get(self, sid: str) -> Song | None:
        return self.songs.get(sid)

    # ---- 検索 ----

    def _terms(self, query: str) -> list[str]:
        """検索の言葉を、探す語のリストにする。日本語の語は表で英語のタグに置き換える。"""
        q = normalize(query)
        terms: list[str] = []
        for jp, en in sorted(self.cfg.synonyms.items(), key=lambda kv: -len(kv[0])):
            key = normalize(jp)
            if key and key in q:
                terms.append(en)
                q = q.replace(key, " ")
        for tok in re.split(r"[\s,、。・/]+", q):
            tok = tok.strip("\"'「」()（）")
            if tok:
                terms.append(tok)
        # 重ならないようにする（順番は保つ）
        seen: set[str] = set()
        return [t for t in terms if not (t in seen or seen.add(t))]

    @staticmethod
    def _pattern(term: str) -> re.Pattern[str]:
        if term.isascii():
            return re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")
        return re.compile(re.escape(term))

    def popular(self, limit: int, exclude: set[str]) -> list[Song]:
        """人気の順に曲を返す（検索で1曲も見つからなかったときの最後の受け皿。めったに使わない）。"""
        ranked = sorted(self.songs.values(), key=lambda s: (-s.popularity, s.id))
        return [s for s in ranked if s.id not in exclude][:limit]

    def search(self, query: str, limit: int) -> list[Song]:
        """曲名・歌手名・アルバム名・ジャンル・タグを、言葉で検索する。

        当てはまった語の数が多い順、次に点数、次に人気の順に並べる。
        """
        terms = self._terms(query)
        if not terms:
            return []
        pats = [(t, self._pattern(t)) for t in terms]
        scored: list[tuple[int, int, float, str]] = []
        for sid, artist, title, album, g, t, joined in self._index:
            # 語が文字列のどこにも含まれない曲は、細かい照らし合わせを省く（結果は変わらない。速くするため）
            here = [p for term, p in pats if term in joined]
            if not here:
                continue
            hits, score = 0, 0
            for p in here:
                sc = 0
                if p.search(artist):
                    sc += 4
                if p.search(title):
                    sc += 4
                if p.search(g):
                    sc += 3
                if p.search(t):
                    sc += 2
                if p.search(album):
                    sc += 1
                if sc:
                    hits += 1
                    score += sc
            if hits:
                scored.append((hits, score, self.songs[sid].popularity, sid))
        scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        return [self.songs[sid] for *_, sid in scored[:limit]]
