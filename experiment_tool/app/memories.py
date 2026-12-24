"""メモリの文章を読み込む（サーバーの中だけで使う。規則3：画面やブラウザには送らない）。

ファイルは memory_dir の中の「メモリのID.txt」。ファイルの先頭に続く「#」の行は説明書きとして読み飛ばす
（架空の人物のファイルの先頭の「# 架空の人物（パイロット専用）」など）。本文の途中の「#」の行は残す。
本実験では memory_dir がメモリの提供者のメモリの置き場所になる。
"""

from __future__ import annotations

import hashlib
import logging
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)


def _nfc(memory_id: str) -> str:
    """IDの文字の形をそろえる（2026-11-18）。Mac のファイル名は日本語の濁点などを分けた形（NFD）になることがあり、
    手で打ったID（NFC）と一致しなかった。英数字だけのID（M01 など）には影響しない。"""
    return unicodedata.normalize("NFC", memory_id)


class MemoryBank:
    """メモリのIDから文章を引く。"""

    def __init__(self, memory_dir: Path) -> None:
        self.dir = memory_dir
        self._texts: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self._texts = {}
        if not self.dir.exists():
            logger.warning("メモリの置き場所がない: %s", self.dir)
            return
        for p in sorted(self.dir.glob("*.txt")):
            lines = p.read_text(encoding="utf-8").splitlines()
            # 先頭に続く「#」の行だけを説明書きとして飛ばす（本文の中の「# 見出し」は消さない。2026-11-16）
            while lines and lines[0].lstrip().startswith("#"):
                lines.pop(0)
            text = "\n".join(lines).strip()
            if text:
                self._texts[_nfc(p.stem)] = text
        # 件数だけを出す（中身は出さない）
        logger.info("メモリ: %d件", len(self._texts))

    def ids(self) -> list[str]:
        return sorted(self._texts)

    def get(self, memory_id: str | None) -> str:
        """メモリの文章。ID がなければ空文字（メモリなし）。"""
        if not memory_id:
            return ""
        memory_id = _nfc(memory_id)
        if memory_id not in self._texts:
            self.reload()
        if memory_id not in self._texts:
            raise KeyError(f"メモリが見つからない: {memory_id}")
        return self._texts[memory_id]

    def n_chars(self, memory_id: str) -> int:
        """メモリの文字数（AIに渡す形の文章。空白と改行は数えない。2026-11-16 決定）。中身は返さない。"""
        return len("".join(self.get(memory_id).split()))

    def digest(self, memory_id: str | None) -> str:
        """メモリの中身を表す短い識別子（記録用。中身は記録しない）。"""
        text = self.get(memory_id)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] if text else ""
