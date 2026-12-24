"""ジャンル名で置き換える数のうち、第5章の直しで足りなかったもの（2026-12-22）。数え方は ジャンル名で置き換える数.py と同じ。"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy import stats
import 手法_共通 as k, importlib.util
spec = importlib.util.spec_from_file_location("Z", "ジャンル名で置き換える数.py"); Z = importlib.util.module_from_spec(spec); spec.loader.exec_module(Z)
import 実験1_仮説_結論の図 as R
一覧 = pd.read_csv("データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id")
J = {s: Z.語(g) for s, g in zip(一覧.id, 一覧.genres)}
d = R.用意()
番 = d["B"]["番号"]; 逆 = {i: s for s, i in 番.items()}
ws = [J.get(逆[i], []) for i in range(len(逆))]
def 割(idx, n): return float(np.mean([Z.含む(n)(ws[i]) for i in idx])) if len(idx) else float("nan")
名 = ["jazz", "folk", "bossa nova", "classical"]
n = d["なし"]
一 = np.concatenate([np.asarray(r.回[0]) for r in n.itertuples()])
全提示 = np.concatenate([np.asarray(x) for r in n.itertuples() for x in r.回])
八 = np.concatenate([np.asarray(r.最後の8曲) for r in n.itertuples()])
L = d["落ち着いた曲"]; 全 = np.arange(len(ws))
print("H-1. 「落ち着いた系」タグの曲との比べ（メモリなし80組。ジャンル名の割合）")
for 札, idx in [("全曲", 全), (f"落ち着いた系タグの曲（{len(L)}曲）", L), ("AIの1ターン目", 一), ("AIが提示した曲すべて", 全提示), ("最後に選んだ8曲", 八)]:
    print(f"  {札}：" + "、".join(f"{x} {割(idx, x):.1%}" for x in 名))
print("H-2. カフェB（メモリなし）の bossa nova")
b = n[n.カフェ == "B"]
print(f"  1ターン目 {割(np.concatenate([np.asarray(r.回[0]) for r in b.itertuples()]), 'bossa nova'):.1%}、会話全体 {割(np.concatenate([np.asarray(x) for r in b.itertuples() for x in r.回]), 'bossa nova'):.1%}")
print("H-3. 実験2（M08 13人＋メモリなし26人）：jazz の割合の、課題1と課題2の相関と、課題1をそろえた比べ")
import 実験2_本分析 as E2
S, _ = E2.人と曲(k.HERE / "../書き出し/本実験", k.HERE / "../書き出し/実験2_途中_20261213_1907")
S = S[S.群.isin(["実験1 メモリなし", "実験2 M08"])]
v = S.assign(j=[np.mean([Z.含む("jazz")(J.get(s, [])) for x in r.回ごと for s in x]) for r in S.itertuples()]).pivot_table(index=["participant_id", "群"], columns="task", values="j").reset_index()
r, p = stats.pearsonr(v.task1, v.task2)
print(f"  相関 r={r:.2f}（p={p:.3f}、{len(v)}人）")
X = np.c_[np.ones(len(v)), (v.群 == "実験2 M08").astype(float), v.task1]
b_, res, *_ = np.linalg.lstsq(X, v.task2.to_numpy(), rcond=None)
dfree = len(v) - 3; s2 = ((v.task2 - X @ b_) ** 2).sum() / dfree
se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]); t = b_[1] / se
print(f"  課題1をそろえた M08 の差（共分散分析）：{b_[1]:+.3f}（p={2 * stats.t.sf(abs(t), dfree):.3f}）")
