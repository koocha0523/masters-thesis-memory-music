"""実験1の分析で使う **4つの地図の座標** を1か所にそろえて保存する。

「10万曲全ての地図を PCA、コレスポンデンス、数値＋ジャンルのSOM、ジャンルのみのSOM で出せた。
　これらをそれぞれ使って、実験1の分析をしたい」への下ごしらえ。

**地図そのものは作り直さない。** すでに決まっている作り方をそのまま使い、
**曲ごとの2次元の座標だけ**を取り出して `データ/地図4つ/` に置く。
あとの分析（`実験1_4つの地図で分析.py`）は、この4つのファイルだけを読む。

| 名前 | 材料 | 作り方 | もとの出どころ |
|---|---|---|---|
| PCA | 4つの数値 | すでに保存ずみの `結果/手法_PCA/地図_4数値PCA.npz` をそのまま | `01_PCA.md` |
| コレスポンデンス分析 | 853ジャンル | `手法_コレスポンデンス分析.分析()` を呼び、自明な軸を落として第1・2軸 | `03_コレスポンデンス分析.md` |
| 数値＋ジャンルのSOM | 両方（1対1） | `手法_SOM_作り直し.学習(w1=0.5, w2=0.5, ジャッカード)` のますの位置 | `09_SOMを作り直す.md` 第9部 |
| ジャンルだけのSOM | 853ジャンル | `手法_SOM_作り直し.学習(w1=0, w2=1, ジャッカード)` のますの位置 | `09_SOMを作り直す.md` |

**SOM の2つは座標が225通りしかない**（ますの中心）。同じますに入った曲は**距離0**になる。
これは分析のときに必ず断る必要がある。各曲の「ます番号」も一緒に保存する。

読むのは `データ/全曲の数値と分類.csv` と `結果/手法_PCA/地図_4数値PCA.npz` だけ。
生データ・参加者の発言・AIの文・メモリの文章は読まない。

使い方:
    uv run python 実験1_地図をそろえる.py          # 無いものだけ作る
    uv run python 実験1_地図をそろえる.py --作り直す  # 全部作り直す
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import 手法_共通 as k

置き場 = k.HERE / "データ/地図4つ"

地図の名 = ["PCA", "コレスポンデンス分析", "数値とジャンルのSOM", "ジャンルだけのSOM"]

説明 = {
    "PCA": "4つの数値（tempo・valence・energy・danceability）の主成分分析。第1軸＝明るい・踊れる、第2軸＝速い・激しい",
    "コレスポンデンス分析": "853ジャンルの0/1表のコレスポンデンス分析（数量化III類）。自明な軸を落とした第1・2軸",
    "数値とジャンルのSOM": "4つの数値と853ジャンルを1対1で混ぜた自己組織化マップ（15×15＝225ます、六角）。座標はますの中心",
    "ジャンルだけのSOM": "853ジャンルだけの自己組織化マップ（15×15＝225ます、六角）。座標はますの中心",
}


def _pca(材料) -> dict:
    d = np.load(k.HERE / "結果/手法_PCA/地図_4数値PCA.npz", allow_pickle=True)
    ids = list(d["ids"])
    if ids != list(材料["ids"]):
        raise RuntimeError("PCA の曲の並びが 材料を作る() と合いません")
    return {"Y": (d["vectors"] @ d["軸"]).astype(float), "ます": None}


def _コレスポンデンス(材料) -> dict:
    import 手法_コレスポンデンス分析 as C

    G = 材料["G"]
    数, _ = C.塊を数える(G)
    R = C.分析(G)
    落とす = 数 - 1                      # つながっていない塊が作る自明な軸
    Y = R["曲"][:, 落とす:落とす + 2]
    慣 = R["慣性"][落とす:]
    print(f"    塊 {数}個 → 自明な軸 {落とす}本を落とす。"
          f"第1軸 {100*慣[0]/慣.sum():.3f}% 第2軸 {100*慣[1]/慣.sum():.3f}%")
    return {"Y": np.asarray(Y, float), "ます": None}


def _som(材料, w1: float, w2: float) -> dict:
    import 手法_SOM_作り直し as S

    g = S.学習(材料["Z"], 材料["G"], w1, w2, S.距離_ジャッカード)
    数 = np.bincount(g.割当, minlength=S.辺 * S.辺)
    print(f"    {S.辺}×{S.辺}＝{S.辺**2}ます中 {int((数>0).sum())}ますに曲が入った"
          f"（いちばん多います {int(数.max()):,}曲）")
    return {"Y": g.位置[g.割当].astype(float), "ます": g.割当.astype(np.int32),
            "ますの位置": g.位置.astype(float)}


作り方 = {
    "PCA": lambda m: _pca(m),
    "コレスポンデンス分析": lambda m: _コレスポンデンス(m),
    "数値とジャンルのSOM": lambda m: _som(m, 0.5, 0.5),
    "ジャンルだけのSOM": lambda m: _som(m, 0.0, 1.0),
}


def 箱(名: str):
    return 置き場 / f"{名}.npz"


def 読む(名: str) -> dict:
    """保存した地図を読む。{'ids', 'Y', 'ます', 'ますの位置', '説明'}。"""
    d = np.load(箱(名), allow_pickle=True)
    出 = {"ids": list(d["ids"]), "Y": d["Y"], "説明": str(d["説明"])}
    出["ます"] = d["ます"] if "ます" in d.files and d["ます"].ndim else None
    出["ますの位置"] = d["ますの位置"] if "ますの位置" in d.files else None
    return 出


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--作り直す", action="store_true")
    a = ap.parse_args()
    置き場.mkdir(parents=True, exist_ok=True)
    材料 = k.材料を作る()
    ids = np.array(材料["ids"], dtype=object)
    print(f"曲 {len(ids):,}")
    for 名 in 地図の名:
        if 箱(名).exists() and not a.作り直す:
            d = 読む(名)
            print(f"  {名:22s} すでにある（{d['Y'].shape[0]:,}曲）")
            continue
        始 = time.time()
        print(f"  {名:22s} 作ります…")
        r = 作り方[名](材料)
        中身 = {"ids": ids, "Y": r["Y"], "説明": 説明[名]}
        if r.get("ます") is not None:
            中身["ます"] = r["ます"]
            中身["ますの位置"] = r["ますの位置"]
        np.savez_compressed(箱(名), **中身)
        print(f"    {time.time()-始:.1f}秒  {箱(名).name}")
    print(f"\n置き場: {置き場}")


if __name__ == "__main__":
    main()
