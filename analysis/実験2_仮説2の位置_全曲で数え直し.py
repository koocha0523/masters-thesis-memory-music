"""仮説2の「曲の地図の上の位置の偏り」を、全109,269曲から決めた向きで数え直す（2026-12-22）。

実験2_本分析.py は、予想したジャンルの向きを「カフェの曲の一覧」（21,692曲。AIが選べる曲の範囲ではない）から決めていた。論文は全曲の地図を使うので、向きも全曲から決め直す。
ほかの計算（重心の「課題2 − 課題1」、同じカフェの順のメモリなしの平均を引く、比べ方）は 実験2_本分析.py のまま。

使い方： uv run python 実験2_仮説2の位置_全曲で数え直し.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import 実験2_本分析 as A

出 = Path("../実験2_本分析_2026-12-14以降")


def main() -> None:
    C = A.曲の材料()
    ids = list(C.番)
    全 = C.Y[C.行(ids)].mean(0)
    向, 表 = {}, []
    for n in A.TARGETS:
        曲 = [s for s in ids if s in C.的[n]]
        v = C.Y[C.行(曲)].mean(0) - 全
        向[n] = v / np.linalg.norm(v)
        表.append({"ジャンル": n, "全曲の中の数": len(曲), "第1軸": 向[n][0], "第2軸": 向[n][1]})
    pd.DataFrame(表).to_csv(出 / "予想の向き_全曲.csv", index=False, encoding="utf-8-sig")
    W = pd.read_csv(出 / "参加者ごと_Gitに入れない/一人ずつ_変化.csv")
    rng = np.random.default_rng(A.種)
    比 = []
    for n in A.TARGETS:
        for 層, 名 in (("見せた", "提示した曲"), ("最後", "最後の8曲")):
            V = A.向き(W, 向, 層).rename(columns={f"{n}の向き": "x"})
            比 += A.比べる(V, "x", f"仮説2 曲の地図の上の{n}の向き・{名}", rng)
    pd.DataFrame(比).to_csv(出 / "比べ_仮説2の位置_全曲.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
