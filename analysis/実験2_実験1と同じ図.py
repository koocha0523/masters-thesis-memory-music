"""実験2の図を、実験1とまったく同じ形式で描く。2026-12-14 作成。

**実験1の図を作った道具を、中身を変えずにそのまま動かす。** 変えるのは次の3つだけ。
  1. 読む表（`手法_共通.表の場所`）を実験2のものに差し替える
  2. 書き出す場所（各道具の `出し先`）を実験2の本分析のフォルダに差し替える
  3. 題に書き込まれた人数（「44人」など）を、実験2の人数に置き換え、図の下に「どのデータか」の1行を足す
だから、地図・矢印・色・合成・統計の出し方は実験1の図と同じになる。

| 図 | 実験1の道具 | 実験2で使う人 |
|---|---|---|
| 1 課題1の人ごとのベクトル | 探索_課題1の人ごとのベクトル | 実験2の13人（課題1は全員メモリなし） |
| 2 課題1 はじめ2回→おわり2回 | 探索_会話を重ねるとどこへ | 実験2で課題1を4回以上話した人 |
| 3 課題1 見せた曲→選んだ8曲 | 探索_見せた曲から選んだ8曲へ | 実験2の13人 |
| 4 課題2の人ごとのベクトル | 探索_課題2の人ごとのベクトル | 実験1のメモリなし26人＋実験2の M05 13人 |
| 5 誘導ベクトル | 探索_課題2_地図の上の誘導ベクトル | 同上 |
| 6 課題2 はじめ2回→おわり2回 | 探索_課題2_会話を重ねるとどこへ | 同上（4回以上話した人） |
| 7 課題2 見せた曲→選んだ8曲 | 探索_課題2_見せた曲から選んだ8曲へ | 同上 |
| 8 一人ずつ、回ごとの軌跡 | 実験1_一人ずつPCAに描く | 実験2の13人（課題1＝メモリなし、課題2＝M05） |

課題2の図の「メモリあり（他人のメモリ）」の段・「M05」は、**すべて実験2の13人**（実験1の M05 の4人は入れない）。
「メモリなし」は、**すべて実験1のメモリなしの26人**（課題1・課題2ともメモリなし）。

結合した表は `書き出し/実験2_図用_実験1メモリなしと結合_<写しの時刻>/` に置く（`.gitignore` の `書き出し/実験2*/` で Git に入らない）。
生データ・発言・AIの文・メモリの文章は読まない。

使い方（分析の道具のフォルダで）:
    uv run python 実験2_実験1と同じ図.py --実験2 ../書き出し/実験2_途中_20261213_1907 \
        --実験1 ../書き出し/本実験 --出力 ../実験2_本分析_2026-12-14以降/実験1と同じ形式の図
"""

from __future__ import annotations

import argparse
import importlib
import logging
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import 手法_共通 as k  # noqa: E402

logger = logging.getLogger(__name__)
表の名 = ["参加者.csv", "見せた曲.csv", "試聴.csv", "選ぶ操作.csv", "最後の曲.csv"]

# (図の番号, 道具, 使う表 "実験2" or "結合", 置き換え {もとの文字: 新しい文字} を作る関数の名前)
図たち = [
    ("1_課題1の人ごとのベクトル", "探索_課題1の人ごとのベクトル", "実験2"),
    ("2_課題1_はじめ2回からおわり2回", "探索_会話を重ねるとどこへ", "実験2"),
    ("3_課題1_見せた曲から選んだ8曲", "探索_見せた曲から選んだ8曲へ", "実験2"),
    ("4_課題2の人ごとのベクトル", "探索_課題2の人ごとのベクトル", "結合"),
    ("5_課題2_誘導ベクトル", "探索_課題2_地図の上の誘導ベクトル", "結合"),
    ("6_課題2_はじめ2回からおわり2回", "探索_課題2_会話を重ねるとどこへ", "結合"),
    ("7_課題2_見せた曲から選んだ8曲", "探索_課題2_見せた曲から選んだ8曲へ", "結合"),
    ("8_一人ずつPCA_回ごとの軌跡", "実験1_一人ずつPCAに描く", "実験2M05"),
]
注 = {
    "実験2": "【実験2】実験2の参加者だけ（課題1は全員メモリなし）。実験1の同じ形式の図と並べて見るためのもの",
    "結合": "【実験2】メモリなし＝実験1のメモリなしの26人（課題1・2ともメモリなし）／"
            "メモリあり・M05＝実験2の13人（課題2のメモリは全員 M05）。実験1の M05 の4人は入れていない",
    "実験2M05": "【実験2】課題1＝メモリなし、課題2＝M05。実験1の同じ図（分析の道具/結果/実験1_一人ずつPCA/）と並べて見るためのもの",
}


def 結合表を作る(e1: Path, e2: Path, 先: Path, 実験1も: bool = True) -> None:
    """実験1のメモリなしの人と、実験2の人（memory_id を M05 にする）の表をつなぐ。実験1も=False なら実験2の人だけ。"""
    先.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_csv(e1 / "参加者.csv", encoding="utf-8-sig", dtype={"memory_id": str})
    p2 = pd.read_csv(e2 / "参加者.csv", encoding="utf-8-sig", dtype={"memory_id": str})
    p1 = p1[p1.condition == "none"] if 実験1も else p1.iloc[0:0]
    p2 = p2.assign(memory_id="M05", condition="other")
    P = pd.concat([p1, p2], ignore_index=True)
    if P.participant_id.duplicated().any():
        raise ValueError("実験1と実験2で参加者の番号が重なっています")
    P.to_csv(先 / "参加者.csv", index=False, encoding="utf-8-sig")
    人 = set(P.participant_id)
    for 名 in 表の名[1:]:
        t = pd.concat([pd.read_csv(e / 名, encoding="utf-8-sig") for e in ((e1, e2) if 実験1も else (e2,))], ignore_index=True)
        t[t.participant_id.isin(人)].to_csv(先 / 名, index=False, encoding="utf-8-sig")
    (先 / "書き出しの記録.md").write_text(
        f"# 結合した表（実験2の図用）\n\n- 実験1：`{e1}` のメモリなしの人\n- 実験2：`{e2}` の全員（memory_id を M05 にした）\n"
        f"- 作った道具：`分析の道具/実験2_実験1と同じ図.py`\n", encoding="utf-8")


def 置き換えを作る(表: Path) -> dict[str, str]:
    """題に書き込まれた実験1の人数を、この表の人数に置き換える。"""
    D = k.参加者の記録(表)
    T = D.ターン()
    一 = T[T.task == "task1"].groupby("participant_id").agg(回数=("turn", "size"), 順=("cafe_order", "first"))
    四 = 一[一.回数 >= 4]
    a, b = int((四.順.str[0] == "A").sum()), int((四.順.str[0] == "B").sum())
    n = len(D.参加者)
    return {"44人": f"{len(四)}人", "カフェA 26人、カフェB 18人": f"カフェA {a}人、カフェB {b}人",
            "54人": f"{n}人", "課題1（全員メモリなし）": "課題1（全員メモリなし）　【実験2の参加者】"}


def 結合の置き換え(表: Path) -> dict[str, str]:
    """実験1用に書き込まれた「1つのメモリは1〜3人」などの注を、実験2の M05 の人数に置き換える。"""
    P = k.参加者の記録(表).参加者
    m = P[P.memory_id == "M05"]
    a, b = int((m.cafe2 == "A").sum()), int((m.cafe2 == "B").sum())
    新 = f"M05 は実験2の{len(m)}人（課題2がカフェA {a}人・カフェB {b}人）"
    return {"⚠ 1つのメモリは1〜3人。弱い根拠です": 新, "1つのメモリは1〜3人。弱い根拠です": 新,
            "⚠ 1つのメモリは2〜5人。弱い根拠です": 新}


def 包む(置換: dict[str, str], 一行: str, 一人ずつ: bool = False):
    """Figure.suptitle と set_title の文字を置き換え、保存の前に注を足し、空のパネルを隠す。"""
    もとの題, もとの保存 = Figure.suptitle, Figure.savefig
    もとの小題 = matplotlib.axes.Axes.set_title

    def 直す(s: str) -> str:
        for a, b in 置換.items():
            s = s.replace(a, b)
        return s

    def 題(self, t, *a, **kw):
        return もとの題(self, 直す(t), *a, **kw)

    def 小題(self, t, *a, **kw):
        return もとの小題(self, 直す(t), *a, **kw)

    def 保存(self, *a, **kw):
        for ax in self.axes:
            for t in ax.texts:     # 拡大図で、矢印が枠の外へはみ出さないように切る
                if getattr(t, "arrow_patch", None) is not None:
                    t.arrow_patch.set_clip_box(ax.bbox)
                    t.arrow_patch.set_clip_on(True)
            if not ax.has_data() and not ax.texts and not ax.images and not ax.collections:
                ax.set_visible(False)
        if 一人ずつ:
            # 一人ずつの図は下に回ごとの文が並ぶので、注は左上に置き、文が切れないよう外枠を広げて保存する
            self.text(0.005, 0.998, 一行, ha="left", va="top", fontsize=9, color="#b00020")
            kw["bbox_inches"] = "tight"
        else:
            self.text(0.5, 0.003, 一行, ha="center", va="bottom", fontsize=11, color="#b00020",
                      bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#e0a0a0"))
        return もとの保存(self, *a, **kw)

    Figure.suptitle, Figure.savefig, matplotlib.axes.Axes.set_title = 題, 保存, 小題
    return lambda: (setattr(Figure, "suptitle", もとの題), setattr(Figure, "savefig", もとの保存),
                    setattr(matplotlib.axes.Axes, "set_title", もとの小題))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--実験2", type=Path, required=True)
    p.add_argument("--実験1", type=Path, default=k.表の場所)
    p.add_argument("--出力", type=Path, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    結合 = a.実験2.parent / f"実験2_図用_実験1メモリなしと結合_{a.実験2.name.split('_')[-2]}_{a.実験2.name.split('_')[-1]}"
    結合表を作る(a.実験1, a.実験2, 結合)
    だけ = Path(str(結合).replace("実験1メモリなしと結合", "M05だけ"))
    結合表を作る(a.実験1, a.実験2, だけ, 実験1も=False)
    表 = {"実験2": a.実験2.resolve(), "結合": 結合.resolve(), "実験2M05": だけ.resolve()}
    for 番, 道具名, 使う in 図たち:
        先 = (a.出力 / 番).resolve()
        if 先.exists():
            shutil.rmtree(先)
        k.表の場所 = 表[使う]
        m = importlib.import_module(道具名)
        m.出し先 = 先
        一行 = 注[使う]
        if hasattr(m, "最小人数") and 使う == "実験2":
            # 実験1では「その回の人数が10人未満の点は描かない」。実験2は13人しかいないので3人まで下げる
            一行 += f"。回ごとの点は{m.最小人数}人以上→3人以上に下げた"
            m.最小人数 = 3
        置 = 置き換えを作る(表[使う]) if 使う == "実験2" else 結合の置き換え(表[使う]) if 使う == "結合" else {}
        戻す = 包む(置, 一行, 一人ずつ=(使う == "実験2M05"))
        try:
            logger.info("■ %s（%s）", 番, 道具名)
            m.main()
        finally:
            戻す()
            plt.close("all")
    logger.info("書き出した: %s", a.出力)


if __name__ == "__main__":
    main()
