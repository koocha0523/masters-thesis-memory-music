"""参加者に見せる文面（文面/ フォルダ）を読み込み、画面に出す形（HTML）にする。

文面はプログラムと分けてある。筆者は 文面/ のファイルだけを直せばよい（直したらサーバーを起動し直す）。
ここで扱うのは参加者に見せてよい文だけ。メモリはここには来ない。

2026-11-17 カフェは絵だけで見せる形にした（作り直し_カフェを絵で見せる.md の 2-1〜2-3、2-7）。
- 画面に出すのは `文面/カフェの絵/A.png` などの絵だけ。依頼書の文は画面に送らない。
- AIにはカフェの情報を渡さない（2026-11-16 の決定2）。2026-11-17 に AIへの指示から依頼書の欄を外したので、
  依頼書のファイルはもう読まない（1-1〜1-3）。
"""

from __future__ import annotations

import hashlib
import logging
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import markdown

logger = logging.getLogger(__name__)

CONTACT_EMAIL = "(contact e-mail)"  # 筆者の連絡先。大学のメール
CAFE_KEYS = ("A", "B", "C")             # C は練習用
IMAGE_DIR = "カフェの絵"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
PAGES = ("説明と同意", "課題の説明", "課題の画面", "休憩", "待機", "スマホ", "種明かし", "終了", "同意しない", "入口")
OPTIONAL_PAGES = {"課題の画面", "入口"}  # 2026-11-17・18 に足した文面
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def to_html(md_text: str) -> str:
    """Markdown を HTML にする（下書きの印のコメントは除く）。"""
    return markdown.markdown(_COMMENT.sub("", md_text).strip(), extensions=["sane_lists"])


@dataclass(frozen=True)
class Cafe:
    """カフェ。画面に出すのは絵（image）だけ。AIには何も渡さない。"""

    key: str
    name: str              # 記録用の名前（「カフェA」など）。画面には出さない（画面は「カフェ1・2」）
    image: Path | None     # 絵のファイル。まだなければ None（画面には「絵はまだありません」の枠が出る）
    image_id: str          # 記録に残す絵の識別子（ファイル名と中身の指紋）。絵がなければ "none"


def _find_image(texts_dir: Path, key: str) -> Path | None:
    for ext in IMAGE_TYPES:
        p = texts_dir / IMAGE_DIR / f"{key}{ext}"
        if p.exists():
            return p
    return None


class Texts:
    """文面フォルダの中身。起動時に1回読む。"""

    def __init__(self, texts_dir: Path, questions_file: Path | None = None) -> None:
        self.dir = texts_dir
        self.pages: dict[str, str] = {}
        for name in PAGES:
            p = texts_dir / f"{name}.md"
            if not p.exists() and name in OPTIONAL_PAGES:  # 文面の古い写し（事前の試しの道具など）でも読めるように
                logger.warning("文面がありません: %s", p.name)
                self.pages[name] = ""
                continue
            self.pages[name] = p.read_text(encoding="utf-8")
        self.questions = _toml(questions_file or texts_dir / "質問.toml")  # 実験2は 質問_実験2.toml（2026-12-01）
        self.debrief_conditions = _toml(texts_dir / "種明かしの条件.toml")
        tut = texts_dir / "練習の台本.toml"
        self.tutorial = _toml(tut) if tut.exists() else {}
        self.cafes: dict[str, Cafe] = {}
        for key in CAFE_KEYS:
            image = _find_image(texts_dir, key)
            image_id = f"{image.name}:{hashlib.sha256(image.read_bytes()).hexdigest()[:12]}" if image else "none"
            if image is None:
                logger.warning("カフェ%sの絵がありません（%s/%s/%s.png など）。画面には仮の枠が出ます",
                               key, texts_dir.name, IMAGE_DIR, key)
            self.cafes[key] = Cafe(key=key, name=f"カフェ{key}", image=image, image_id=image_id)
        joined = "".join(sorted(self.pages.values())) + repr(self.questions) + repr(self.debrief_conditions)
        joined += repr(self.tutorial) + "".join(c.image_id for c in self.cafes.values())
        self.version = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]

    def page(self, name: str, **values: str) -> str:
        """文面を1つ HTML にして返す。{{名前}} の部分に値を入れる。"""
        text = self.pages[name].replace("{{メール}}", CONTACT_EMAIL)
        for k, v in values.items():
            text = text.replace("{{" + k + "}}", v)
        return to_html(text)

    def survey(self, part: str, cafe1: str, cafe2: str) -> list[dict[str, Any]]:
        """質問の一覧を、画面に出す形にする（課題ごとの質問は課題1・2に分ける）。"""
        out: list[dict[str, Any]] = []
        for q in self.questions[part]:
            q = {k: (v.replace("{{カフェ1}}", cafe1).replace("{{カフェ2}}", cafe2) if isinstance(v, str) else v)
                 for k, v in q.items()}
            if q.get("課題ごと"):
                for n, cafe in ((1, cafe1), (2, cafe2)):
                    out.append({**q, "id": f"{q['id']}_task{n}", "文": f"【課題{n}：{cafe}】{q['文']}"})
            else:
                out.append(q)
        return out

    def debrief(self, condition: str) -> str:
        key = "他人のメモリ" if condition == "other" else "メモリなし"
        return self.page("種明かし", あなたの条件=self.debrief_conditions[key])
