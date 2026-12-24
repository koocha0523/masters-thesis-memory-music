"""第5・6章の、メモリごとに色を分けた図（図25〜29・32・34・35・37・38）を、鮮やかさを抑えた8色で描く。

数・描くデータ・図の形・人数の点検は、もとの道具（`図_見直し_第5〜7章.py`・`図_第6章_第5章にそろえる案.py`）のまま。変えるのは8色だけ。
色は、もとの色の名前（M01 青、M08 緑など）を保ったまま、鮮やかさを半分ほどにした。8色のどの2色も見分けられるように、明るさも変えてある。

書き出す先：`06_原稿/図表/見直し_2026-12-24/落ち着いた8色/`（png・pdf）と、その中の `編集できる形/`（Figma に取り込む svg）。

使い方（研究フォルダの一番上で）:
    uv run --no-sync --project 05_分析と結果/検討中/分析の道具 python tools/図_データの図_落ち着いた8色.py
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text

根 = Path(__file__).resolve().parents[1]
先 = 根 / "06_原稿/図表/見直し_2026-12-24/落ち着いた8色"
色 = {"M01": "#305D81", "M03": "#B0894B", "M05": "#97545B", "M08": "#5E8650",
     "M11": "#766FA9", "M12": "#604733", "M13": "#BC788F", "M14": "#3F9DAF"}


def 読む(名: str, 場所: Path) -> Any:
    仕様 = importlib.util.spec_from_file_location(名, 場所)
    assert 仕様 is not None and 仕様.loader is not None
    m = importlib.util.module_from_spec(仕様)
    仕様.loader.exec_module(m)
    return m


六 = 読む("六章", 根 / "tools/図_第6章_第5章にそろえる案.py")
整 = 読む("整える", 根 / "06_原稿/図表/見直し_2026-12-23/全章_関係から描き直し/編集できる形/作り方/SVGを整える.py")
見, 過, 前 = 六.見, 六.過, 六.前
元の保存 = Figure.savefig


def 保存と編集用(self: Figure, p: Any, *a: Any, **k: Any) -> None:
    """もとの保存に加えて、字を字のまま残した svg も書き出す。白いふちは Figma で付け直すので、名前に太さを残す。"""
    p = Path(p)
    if p.suffix == ".png":
        k["dpi"] = 432
    元の保存(self, p, *a, **k)
    if p.suffix != ".pdf":
        return
    戻す = []
    for t in self.findobj(Text):
        縁 = t.get_path_effects()
        if 縁 and t.get_text().strip():
            太 = max(float(getattr(e, "_gc", {}).get("linewidth", 0)) for e in 縁)
            戻す.append((t, 縁))
            t.set_path_effects([])
            t.set_gid(f"ふち{太:g} {t.get_text().strip()}".replace("\n", " "))
    (先 / "編集できる形").mkdir(exist_ok=True)
    q = 先 / "編集できる形" / p.with_suffix(".svg").name
    with plt.rc_context({"svg.fonttype": "none"}):
        元の保存(self, q, **k)
    整.整える(q, q)
    for t, 縁 in 戻す:
        t.set_path_effects(縁)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    import 実験1_仮説_共通 as C
    assert set(色) == set(C.メモリたち)
    C.メモリ色.update(色)
    前.M08色, 前.M13色 = 色["M08"], 色["M13"]
    見.先 = 先
    Figure.savefig = 保存と編集用                       # type: ignore[method-assign]
    見.描く番号.clear()                                # 読み込んだだけで 34〜38 が入っているので、空にしてから番号を渡す
    見.main([26, 27, 28, 29, 30, 33])                  # もとの道具の番号。書き出したあと、いまの番号に直す
    材料 = 過.実験3の材料()                             # 実験3の色も、ここで同じ8色にそろう
    見.描く番号.update({34, 35, 37, 38})
    六.向きの図(材料)
    六.大きさの図(材料)
    六.検索クエリの図_M13(材料)
    六.検索クエリの図_rap(材料)
    いまの番号 = {26: 25, 27: 26, 28: 27, 29: 28, 30: 29, 33: 32}
    for 前の, 今 in sorted(いまの番号.items()):          # 小さい番号から直すので、重ならない
        for f in [*先.glob(f"図{前の}_*"), *(先 / "編集できる形").glob(f"図{前の}_*")]:
            f.replace(f.with_name(f"図{今}_" + f.name.split("_", 1)[1]))


if __name__ == "__main__":
    main()
