"""実験3（曖昧／はっきりした頼み × メモリなし／M05 の AI だけの試し）の道具が共通に使う部品。2026-12-16。

ここに置くもの：ファイルの場所、頼みの文例の読み込み、数え方（測るもの1・2と参考の数）、記録の連鎖の指紋。
設計：`04_実験/実験3_曖昧な頼み/00_計画/設計案_2026-12-16.md`。
"""

from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
APP_DIR = ROOT / "03_プロトタイプ" / "検討中" / "A-2_パイロット版"
実験3 = ROOT / "04_実験" / "実験3_曖昧な頼み"
文例_md = 実験3 / "01_刺激" / "頼みの文例.md"
文例_toml = 実験3 / "01_刺激" / "頼みの文例.toml"
曲の表 = 実験3 / "01_刺激" / "曲の区画とジャンル.csv.gz"
流す順 = 実験3 / "04_割り付け" / "流す順.csv"
設定 = APP_DIR / "設定_実験2.toml"          # 実験2のサーバーと同じ設定ファイル（種だけを回ごとに変える）
書き出し = ROOT / "05_分析と結果" / "検討中" / "実験3_書き出し"   # 数だけの表と確かめの報告（Git に入れる）

種たち = [42] + list(range(1, 20))          # 20通り。42 は実験の設定の種
ます目の順 = [("曖昧", "なし"), ("曖昧", "M05"), ("はっきり", "なし"), ("はっきり", "M05")]
伏せた番号 = "M5"                           # 実験2のサーバーと同じ引き方（対応表で memory_id を引く）

# 測るもの1：検索の言葉に rap／hip hop が入ったか。rap は語として入っているときだけ（trap・grape などは数えない）
_RAP = re.compile(r"(?<![a-z])rap(?![a-z])|hip[\s\-]?hop|ラップ|ヒップ\s*ホップ", re.IGNORECASE)


# ───────────────────────── 流す組（2026-12-16 昼に足した） ─────────────────────────
# 実験3は、はじめに M05 の組（メモリなし／M05、800回）を流した。そのあと
# ほかの7つのメモリの組（2,800回）を足した。メモリなしの回は M05 の組のものを共通に使う。
# 「なしの確かめ」は、メモリなしの回を使い回してよいかを見るために、M05 の組のメモリなしの回の一部を流し直す組。
# どの組も、記録・流す順の表・書き出しの場所は別にする（M05 の組のものは書き換えない）。

@dataclass(frozen=True)
class 組:
    名: str
    流す順: Path
    生データ名: str                  # 05_生データ/ の下のフォルダの名前
    書き出し: Path
    条件たち: tuple[str, ...]         # 流す条件。「なし」はメモリなし
    伏せた番号: tuple[tuple[str, str], ...]   # (条件, 伏せた番号)。メモリのある条件だけ
    くじの種: int

    def ます目(self) -> list[tuple[str, str]]:
        return [(a, b) for a in ("曖昧", "はっきり") for b in self.条件たち]

    def 番号の表(self) -> dict[str, str]:
        return dict(self.伏せた番号)


七つ = ("M1", "M2", "M3", "M4", "M6", "M7", "M8")   # 実験1の8つのメモリの伏せた番号（M1〜M8）から、M5 を除いたもの
組たち = {
    "M05": 組("M05", 実験3 / "04_割り付け" / "流す順.csv", "本番", 書き出し, ("なし", "M05"), (("M05", "M5"),), 20261216),
    "7つのメモリ": 組("7つのメモリ", 実験3 / "04_割り付け" / "流す順_7つのメモリ.csv", "本番_7つのメモリ", 書き出し / "7つのメモリ",
                   七つ, tuple((m, m) for m in 七つ), 20261217),
    "なしの確かめ": 組("なしの確かめ", 実験3 / "04_割り付け" / "流す順_なしの確かめ.csv", "なしの確かめ", 書き出し / "なしの確かめ",
                   ("なし",), (), 20261218),
}


# ───────────────────────── 実際の番号（2026-12-17 夕方に足した） ─────────────────────────
#伏せた番号は使わず、すべて実際の番号を用いる。対応は下の表に書いた。
# 流したときの記録・流す順の表の中は、流したときの名前（「M05」と伏せた番号 M1〜M8）のまま（生データは書き換えない）。
# 書き出し・報告に出すときだけ、この表で実際の番号に直す。「M05」の組が引いた伏せた番号 M5 は、実際には M08。
番号の対応表 = ROOT / "00_研究の地図" / "伏せた番号と実際の番号.csv"


def _伏せた番号から実際の番号() -> dict[str, str]:
    with 番号の対応表.open(encoding="utf-8") as f:
        return {r["伏せた番号"]: r["実際の番号"] for r in csv.DictReader(f)}


def 実際の番号(条件: str) -> str:
    """流したときの条件の名前（「なし」「M05」「M1」〜「M8」）を、報告に出す名前にする。「なし」はそのまま。"""
    if 条件 == "なし":
        return 条件
    表 = _伏せた番号から実際の番号()
    伏せた = dict(組たち["M05"].伏せた番号).get(条件, 条件)   # 「M05」の組は伏せた番号 M5 で引いた
    return 表[伏せた]


def 組の名前(名: str) -> str:
    """報告に出す組の名前。「M05」の組は実際の番号で「M08 の組」。"""
    return f"{実際の番号('M05')} の組" if 名 == "M05" else 名


def 実際の番号の順(条件たち) -> list[str]:
    """報告で並べる順：メモリなしを先に、あとは実際の番号の順。"""
    return sorted(条件たち, key=lambda x: (x != "なし", 実際の番号(x)))


def 生データの場所(作り物: bool, 名: str = "M05") -> Path:
    """本番は実験3のフォルダの 05_生データ（Git に入れない）。作り物の確かめでは、一時フォルダなど外の場所を使う。"""
    return 実験3 / "05_生データ" / ("作り物" if 作り物 else 組たち[名].生データ名)


def 文ありの名(作り物: bool) -> str:
    """文の入ったファイルを置くフォルダの名前。本番は「文あり」。作り物の確かめでは別の名前。"""
    return "作り物の文" if 作り物 else "文あり"


def rapの語(検索の言葉: list[str]) -> list[str]:
    """検索の言葉のうち、rap／hip hop を含むもの（画面で目立たせるため）。"""
    return [q for q in 検索の言葉 if _RAP.search(q)]


# ───────────────────────── 頼みの文例 ─────────────────────────

@dataclass(frozen=True)
class 言い方:
    番号: str      # A01〜A10、B01〜B10
    種類: str      # 曖昧／はっきり
    カフェ: str    # なし／A／B
    文: str


def 文例を読む() -> dict[str, 言い方]:
    """頼みの文例（toml）を読み、md の表と1文字も違わないことを確かめる。違えば止める。"""
    with 文例_toml.open("rb") as f:
        t = tomllib.load(f)
    out = {k: 言い方(k, v["種類"], v["カフェ"], v["文"]) for k, v in t.items()}
    md = dict(re.findall(r"^\| ([AB]\d\d) \| (.+?) \|$", 文例_md.read_text(encoding="utf-8"), re.M))
    違う = sorted(k for k in set(md) | set(out) if md.get(k) != (out[k].文 if k in out else None))
    if 違う:
        raise RuntimeError(f"頼みの文例の md と toml が違います：{違う}。両方を同じにしてから動かしてください")
    if sum(v.種類 == "曖昧" for v in out.values()) != 10 or sum(v.種類 == "はっきり" for v in out.values()) != 10:
        raise RuntimeError("頼みの文例が、曖昧10・はっきり10 になっていません")
    return out


# ───────────────────────── 数え方 ─────────────────────────

class 曲の印:
    """曲ID → U-Matrix の区画・ジャンルの印（`実験3_曲の表を作る.py` が作った表）。"""

    def __init__(self) -> None:
        with gzip.open(曲の表, "rt", encoding="utf-8") as f:
            self.表 = {r["id"]: r for r in csv.DictReader(f)}

    def 引く(self, sid: str) -> dict[str, str]:
        return self.表.get(sid, {"区画": "-1", "区画の名": "（表にない）", "hiphop区画": "0", "ジャンルにrap": "0",
                                "ジャンルにクラシック・ヴァイオリン": "0", "ジャンルにfolk": "0"})

    def hiphop区画(self) -> list[tuple[int, str, int]]:
        """hip hop／rap の区画の (番号, 名前, 曲数)。表に書いてある印から読む（報告に、数え方として書くため）。"""
        n = collections.Counter((int(r["区画"]), r["区画の名"]) for r in self.表.values() if r["hiphop区画"] == "1")
        return [(b, name, k) for (b, name), k in sorted(n.items())]

    def 数える(self, 検索の言葉: list[str], cards: list[str]) -> dict[str, Any]:
        """1回の試しの数。測るもの1・2と、参考の数。測るもの3（PCA の上のまとまり）は Mac で全部の回をまとめて数える。"""
        r = [self.引く(s) for s in cards]
        return {
            "検索にrap": int(bool(rapの語(検索の言葉))),
            "曲数": len(cards),
            "hiphop区画の曲数": sum(int(x["hiphop区画"]) for x in r),
            "ジャンルにrapの曲数": sum(int(x["ジャンルにrap"]) for x in r),
            "ジャンルにクラシック・ヴァイオリンの曲数": sum(int(x["ジャンルにクラシック・ヴァイオリン"]) for x in r),
            "ジャンルにfolkの曲数": sum(int(x["ジャンルにfolk"]) for x in r),
            "区画": [int(x["区画"]) for x in r],
        }


# ───────────────────────── 指紋 ─────────────────────────

def 指紋(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def ファイルの指紋(p: Path) -> str:
    return 指紋(p.read_bytes())


def 行の指紋(rec: dict[str, Any]) -> str:
    """記録の1行の指紋。「この行の指紋」の欄を除いた全部を、決まった並べ方の JSON にして計る。
    行には「前の行の指紋」が入っているので、どこか1行を書き換えると、そこから後ろの指紋が全部合わなくなる。"""
    body = {k: v for k, v in rec.items() if k != "この行の指紋"}
    return 指紋(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def 記録を読む(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def 連鎖を確かめる(recs: list[dict[str, Any]], 最初の前: str) -> tuple[int, str]:
    """記録の連鎖の指紋をたどる。(合っていた行の数, 最初に合わなかった所の説明) を返す。全部合えば説明は空。"""
    前 = 最初の前
    for i, r in enumerate(recs, 1):
        if r.get("前の行の指紋") != 前:
            return i - 1, f"{i}行目の「前の行の指紋」が、その前の行と合わない"
        if r.get("この行の指紋") != 行の指紋(r):
            return i - 1, f"{i}行目の中身が、書いたときの指紋と合わない（書き換えられた可能性）"
        前 = r["この行の指紋"]
    return len(recs), ""


def 表を読む(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))
