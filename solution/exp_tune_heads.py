import numpy as np, pandas as pd, itertools
from common import bench
from foodlab import heads as H
from foodlab.scoring import Scorer
from heads_eval import Xof
b=bench(); sc=Scorer(b)
spec=[("qwen","vision_L23"),("qwen","llm_L00_img")]
src=lambda ids,s:[m for m in ids if b.meals.at[m,"source"]==s]
test=src(b.heldout_ids,"n5k")
rows=[]
for train_on,K,Hn in itertools.product(["all","n5k"],[120,200,300],["ridge","linear","mlp"]):
    fit=b.fit_ids if train_on=="all" else src(b.fit_ids,"n5k")
    T=H.Targets(b,fit,k=K); Y,G,M=T.matrices(fit)
    head=H.HEADS[Hn]().fit(Xof(spec,fit),Y,G,M); P,Gp,Mp=head.predict(Xof(spec,test))
    for thr in [0.2,0.25,0.3,0.35,0.4,0.5]:
        r=sc.score({m:H.to_ingredients(T.vocab,P[i],Gp[i],Mp[i],thr) for i,m in enumerate(test)})
        rows.append(dict(train=train_on,K=K,head=Hn,thr=thr,if1=r["ingredient_f1"],gf1=r["group_f1"],wmape=r["weight_wmape"],bias=r["weight_bias_g"]))
    print(rows[-1],flush=True)
df=pd.DataFrame(rows); df.to_csv("runs/tune_heads_n5k.csv",index=False)
print(df.sort_values("if1",ascending=False).head(15).to_string(index=False))
print(df.sort_values("wmape").head(8).to_string(index=False))
