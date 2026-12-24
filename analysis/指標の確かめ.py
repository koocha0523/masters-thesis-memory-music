"""指標.py の式を、手で計算できる小さな例で確かめる。

例：2次元の地図に、次の4曲を置く。
  曲a = (1, 0)   曲b = (0, 1)   曲c = (1, 0)   曲d = (0.6, 0.8)

手計算：
  広がり({a, b})   = 1 − cos(a, b) = 1 − 0 = 1.0
  広がり({a, c})   = 1 − 1 = 0.0
  広がり({a, b, d}) = 平均( 1−0, 1−0.6, 1−0.8 ) = (1 + 0.4 + 0.2) / 3 = 0.5333…
  重心({a, b})     = (0.5, 0.5)
  移動({a} → {b})  = ‖(0,1) − (1,0)‖ = √2 = 1.4142…
  向きへの移動({a} → {b}, 向き (0,1)) = ((0,1)−(1,0))・(0,1) = 1.0
  ねらいの語の割合（3曲中、語 jazz を持つ曲が2曲） = 2/3

使い方:
    uv run python 指標の確かめ.py     （すべて合えば「すべて合」と出る）
"""

from __future__ import annotations

import math

import numpy as np

import 指標 as m

a, b, c, d = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([0.6, 0.8])
checks = [
    ("広がり{a,b}", m.spread(np.stack([a, b])), 1.0),
    ("広がり{a,c}", m.spread(np.stack([a, c])), 0.0),
    ("広がり{a,b,d}", m.spread(np.stack([a, b, d])), (1 + 0.4 + 0.2) / 3),
    ("重心{a,b} の1つ目", m.centroid(np.stack([a, b]))[0], 0.5),
    ("移動{a}→{b}", m.shift(a[None], b[None]), math.sqrt(2)),
    ("向きへの移動", m.projection(a[None], b[None], np.array([0.0, 1.0])), 1.0),
    ("ねらいの語の割合", m.share([{"jazz"}, {"folk"}, {"jazz", "piano"}], {"jazz"}), 2 / 3),
]
ok = True
for name, got, want in checks:
    good = abs(got - want) < 1e-9
    ok &= good
    print(f"{'合' if good else '否'}  {name}: 計算 {got:.6f} / 手計算 {want:.6f}")

# 並べ替え検定：差がはっきりある例では p が小さく、差がない例では大きくなることを確かめる
rng = np.random.default_rng(0)
far = m.permutation_p(rng.normal(0, 1, 30), rng.normal(3, 1, 30), lambda x, y: abs(y.mean() - x.mean()), n=500)
same = m.permutation_p(rng.normal(0, 1, 30), rng.normal(0, 1, 30), lambda x, y: abs(y.mean() - x.mean()), n=500)
good = far[2] < 0.01 and same[2] > 0.05
ok &= good
print(f"{'合' if good else '否'}  並べ替え検定：差がある例 p={far[2]:.3f}（小さいはず）、差がない例 p={same[2]:.3f}（大きいはず）")
# 中身の効果（自分のメモリの向き − ほかのメモリの向き）。3人・3メモリの手で計算できる例
#   P（参加者×メモリの向きへの寄り）= [[3,1,1],[0,2,0],[1,1,4]]、受けたメモリ = [0,1,2]
#   自分の向き = (3+2+4)/3 = 3.0、ほかの向き = ((1+1)/2 + (0+0)/2 + (1+1)/2)/3 = 2/3
#   入れ替え6通りのうち、平均が 3.0 以上なのは実際の対応だけ → 片側 1/6、両側 p = 2/6
P = np.array([[3.0, 1, 1], [0, 2, 0], [1, 1, 4]])
own, oth, p, n_perm = m.own_direction_test(P, np.array([0, 1, 2]))
good = abs(own - 3.0) < 1e-9 and abs(oth - 2 / 3) < 1e-9 and abs(p - 2 / 6) < 1e-9 and n_perm == 6
ok &= good
print(f"{'合' if good else '否'}  中身の効果：自分 {own:.3f}（3.000）、ほか {oth:.3f}（0.667）、p {p:.3f}（0.333）、入れ替え {n_perm}通り（6）")
# 全員がどのメモリの向きにも同じだけ寄る（メモリがあること自体の効果だけ）なら、差は0で p=1
P0 = np.full((6, 3), 2.0)
own0, oth0, p0, _ = m.own_direction_test(P0, np.array([0, 0, 1, 1, 2, 2]))
good = abs(own0 - oth0) < 1e-9 and p0 == 1.0
ok &= good
print(f"{'合' if good else '否'}  共通の動きだけのとき：自分 − ほか = {own0 - oth0:.3f}（0）、p {p0:.3f}（1）")
# まとまりを入れた比べ：メモリごとの平均にまとめてから比べる（他人のメモリ 4人・2メモリ → 2つの値）
pc, kc = m.cluster_welch_p(np.array([0.0, 1, 2, 3]), np.array([5.0, 7, 6, 8]), np.array(["M1", "M1", "M2", "M2"]))
good = kc == 2 and 0 < pc < 1
ok &= good
print(f"{'合' if good else '否'}  まとまりを入れた比べ：メモリ {kc}個（2）に まとめた、p {pc:.3f}")
# Welch の t 検定の途中の数（2026-11-24 追加）。上の例でメモリごとの平均は M1=6、M2=7
#   メモリなし：平均 1.5、分散 1.6667、4人 → 1.6667/4 = 0.41667
#   メモリの平均：平均 6.5、分散 0.5、2つ → 0.5/2 = 0.25
#   差 = 5、se = √(0.41667+0.25) = 0.81650、t = 5/0.81650 = 6.1237
#   df = 0.66667² / (0.25²/1 + 0.41667²/3) = 0.44444/0.12037 = 3.6923
w = m.welch(np.array([0.0, 1, 2, 3]), m.memory_means(np.array([5.0, 7, 6, 8]), np.array(["M1", "M1", "M2", "M2"])))
good = abs(w["差"] - 5) < 1e-9 and abs(w["t"] - 6.1237) < 1e-4 and abs(w["df"] - 3.6923) < 1e-4 and abs(w["p"] - pc) < 1e-12 \
    and w["下限"] < 5 < w["上限"]
ok &= good
print(f"{'合' if good else '否'}  Welch の途中の数：差 {w['差']:.4f}（5）、t {w['t']:.4f}（6.1237）、df {w['df']:.4f}（3.6923）、"
      f"p は上と同じ、95% 信頼区間 {w['下限']:.3f}〜{w['上限']:.3f}")
# Holm 法：p = 0.01, 0.04 → 0.01×2 = 0.02、0.04×1 = 0.04 ／ p = 0.03, 0.02 → 0.02×2 = 0.04、0.03×1 = 0.03 だが前より小さくしない → 0.04
h1, h2 = m.holm([0.01, 0.04]), m.holm([0.03, 0.02])
good = np.allclose(h1, [0.02, 0.04]) and np.allclose(h2, [0.04, 0.04])
ok &= good
print(f"{'合' if good else '否'}  Holm 法：{[round(x, 3) for x in h1]}（0.02, 0.04）、{[round(x, 3) for x in h2]}（0.04, 0.04）")
print("すべて合" if ok else "否があります")
