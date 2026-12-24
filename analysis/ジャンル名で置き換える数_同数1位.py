import sys; sys.path.insert(0,".")
import numpy as np, pandas as pd
from collections import Counter
import 手法_共通 as k, importlib.util
spec=importlib.util.spec_from_file_location("Z","ジャンル名で置き換える数.py"); Z=importlib.util.module_from_spec(spec); spec.loader.exec_module(Z)
一覧=pd.read_csv("データ/全曲の一覧.csv",usecols=["id","genres"]).drop_duplicates("id")
J={s:Z.語(g) for s,g in zip(一覧.id,一覧.genres)}
import 実験2_本分析 as E2
S,_=E2.人と曲(k.HERE/"../書き出し/本実験",k.HERE/"../書き出し/実験2_途中_20261213_1907")
print("G-1. いちばん多いジャンル名（同数1位も数える。名前そのもの）")
for 課 in ["task2","task1"]:
    for gr in ["実験2 M08","実験1 メモリなし","実験1 M08（参考）"]:
        q=S[(S.task==課)&(S.群==gr)]
        top=Counter(); n_jazz=0
        for r in q.itertuples():
            c=Counter(w for x in r.回ごと for s in x for w in set(J.get(s,[])))
            m=max(c.values()); best=sorted(w for w,v in c.items() if v==m)
            for w in best: top[w]+=1
            n_jazz+= "jazz" in best
        print(f"  {課} {gr}（{len(q)}人）：jazz が1位（同数を含む）{n_jazz}人／1位に入った名：{dict(sorted(top.items(), key=lambda kv:-kv[1])[:6])}")
import 実験1_仮説_共通 as C
d=C.用意(); B=d["B"]
T=k.参加者の記録().ターン()
三=["jazz","folk","bossa nova"]
n=0; tot=0
for (人,課題),t in T.groupby(["participant_id","task"],sort=False):
    t=t.sort_values("turn")
    if not (課題=="task1" or t.iloc[0].condition=="none"): continue
    r=t.iloc[0]
    j=[s for s in r.songs if s in B["番号"]]
    k3=sum(any(Z.含む(x)(J.get(s,[])) for x in 三) for s in j)
    tot+=1; n+= k3>=3
print(f"G-2. 実験1 メモリなし80組：1回目の5曲のうち3曲以上が jazz・folk・bossa nova のどれかを持つ組 {n}/{tot}（{n/tot:.0%}）")
