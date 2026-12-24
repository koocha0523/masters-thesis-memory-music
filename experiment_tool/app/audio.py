"""試聴のための、時間で切れるURLを作り、確かめる。

一覧にある曲だけ、参加者ごとに署名したURLで流す。署名の鍵はサーバーを起動するたびに作り直すので、
起動し直すと前のURLは使えなくなる。音のファイルは Music4All のフォルダから読むだけ。
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import secrets
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

NO_STORE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, private",
    "Pragma": "no-cache",
    "Content-Disposition": "inline",
    "X-Content-Type-Options": "nosniff",
}


class AudioSigner:
    """試聴のURLに署名をつける。"""

    def __init__(self, audio_dir: Path, ttl_s: int) -> None:
        self.audio_dir = audio_dir
        self.ttl_s = ttl_s
        self._key = secrets.token_bytes(32)

    def _sig(self, song_id: str, pid: str, exp: int) -> str:
        msg = f"{song_id}|{pid}|{exp}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()[:32]

    def url(self, song_id: str, pid: str) -> str:
        exp = int(time.time()) + self.ttl_s
        return f"/audio/{song_id}?p={pid}&e={exp}&s={self._sig(song_id, pid, exp)}"

    def verify(self, song_id: str, pid: str, exp: int, sig: str) -> bool:
        if exp < time.time():
            return False
        return hmac.compare_digest(self._sig(song_id, pid, exp), sig)

    def path(self, song_id: str) -> Path:
        return self.audio_dir / f"{song_id}.mp3"


class AudioFiles:
    """試聴で流すファイルを決める（2026-11-18）。

    kbps が 0 なら、Music4All の mp3（128kbps）をそのまま流す。kbps を決めると、macOS に入っている afconvert で
    AAC（.m4a）に変換したものを流す（1曲0.3〜0.6秒。ファイルの大きさは64kbpsで約半分）。変換したものは cache_dir に置き、
    2回目からはそれを使う。もとの音のファイルは読むだけで、変えない。
    """

    def __init__(self, audio_dir: Path, cache_dir: Path, kbps: int) -> None:
        self.audio_dir, self.kbps = audio_dir, kbps
        self.cache_dir = cache_dir / f"aac_{kbps}kbps"
        self._locks: dict[str, asyncio.Lock] = {}

    def source(self, song_id: str) -> Path:
        return self.audio_dir / f"{song_id}.mp3"

    async def get(self, song_id: str) -> tuple[Path, str]:
        """流すファイルと、その種類（media type）。変換に失敗したときは、もとの mp3 を返す。"""
        src = self.source(song_id)
        if self.kbps <= 0:
            return src, "audio/mpeg"
        out = self.cache_dir / f"{song_id}.m4a"
        if out.exists():
            return out, "audio/mp4"
        async with self._locks.setdefault(song_id, asyncio.Lock()):
            if not out.exists():
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp.m4a")
                proc = await asyncio.create_subprocess_exec(
                    "/usr/bin/afconvert", "-f", "m4af", "-d", "aac", "-b", str(self.kbps * 1000), str(src), str(tmp),
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
                _, err = await proc.communicate()
                if proc.returncode != 0 or not tmp.exists():
                    logger.error("音の変換に失敗したので、もとの mp3 を流す: %s %s", song_id, err.decode(errors="replace")[:200])
                    tmp.unlink(missing_ok=True)
                    return src, "audio/mpeg"
                tmp.rename(out)
        return out, "audio/mp4"
