"""主成分分析の検算：本研究の計算（手法_PCA.py）と、出来合いの道具 scikit-learn の答えを比べる。

本研究の地図は、NumPy で「共分散行列 → 固有値と固有ベクトル」を順に計算して作った（手法_PCA.py）。
自分で書いた計算に間違いがないかを、主成分分析をまるごと行う出来合いの道具 scikit-learn に
同じ材料（標準化した全109,269曲の4つの数値）を入れて、同じ答えが出るかで確かめる。
電卓の答えを、別の電卓でもう一度確かめるのと同じこと。

使い方（このフォルダで）:
    uv run python 主成分分析の検算.py

2026-12-22 の結果：寄与率はどちらも 39.59%・31.59%。固有ベクトルの差は最大 7.8×10⁻¹⁶（計算機の丸めの大きさ）。
"""

import numpy as np
from sklearn.decomposition import PCA

import 手法_共通 as k

曲 = k.全曲()
Z, 平均, 標準偏差 = k.標準化(曲)  # 全109,269曲 × 4つの数値（標準化）

# 本研究の地図の軸（手法_PCA.py が作ったもの）
本研究の軸 = np.load("データ/地図_4数値PCA.npz", allow_pickle=True)["軸"]

# 出来合いの道具の答え
p = PCA(n_components=4).fit(Z)
道具の軸 = p.components_[:2].T.copy()
# 向き（プラスとマイナス）は数学的には決まらないので、本研究と同じ決まりでそろえる
if 道具の軸[k.数値の列.index("valence"), 0] < 0:
    道具の軸[:, 0] *= -1
if 道具の軸[k.数値の列.index("tempo"), 1] < 0:
    道具の軸[:, 1] *= -1

print("数値の並び:", k.数値の列)
print("scikit-learn の寄与率（%）:", np.round(p.explained_variance_ratio_[:2] * 100, 2))
print("本研究の固有ベクトル（列＝第1軸・第2軸）:\n", np.round(本研究の軸, 3))
print("scikit-learn の固有ベクトル:\n", np.round(道具の軸, 3))
print("いちばん大きい差:", np.abs(本研究の軸 - 道具の軸).max())
