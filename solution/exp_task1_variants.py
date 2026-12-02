"""Variants of the Task-1 part of stack.py, evaluated on heldout."""
import numpy as np, pandas as pd
import stack as S
from common import bench, source_of
from foodlab import heads as H
from foodlab.scoring import Scorer
b=bench(); sc=Scorer(b)
pool,test=list(b.fit_ids),list(b.heldout_ids)
gem=S.load_gemini(pool+test)
Xp,Xt=S.load_X(pool),S.load_X(test)
n5p=[m for m in pool if source_of(m)=="n5k"]; n5t=[m for m in test if source_of(m)=="n5k"]
jt=[m for m in test if source_of(m)=="january"]; jp=[m for m in pool if source_of(m)=="january"]
ix=lambda ids,sub:[ids.index(m) for m in sub]
for hp in ["all","n5k"]:
    P_ids = pool if hp=="all" else n5p
    T=H.Targets(b,P_ids,k=200); Xh=Xp[ix(pool,P_ids)]
    Pp,Gpp,Mpp=S.oof_head(Xh,P_ids,T); h=S.fit_head(Xh,P_ids,T); Pt,Gpt,Mpt=h.predict(Xt[ix(test,n5t)])
    for fuse in [0,1]:
        if fuse:
            Cp=S.mention_matrix(gem,n5p,T.vocab); Ct=S.mention_matrix(gem,n5t,T.vocab)
            Yp,_,_=T.matrices(n5p); sel=ix(P_ids,n5p)
            f=S.Fuser().fit(Pp[sel],Cp,Yp); Pu=f.predict(Pt,Ct)
        else: Pu=Pt
        for thr in [0.3,0.35,0.4,0.45,0.5]:
            r=sc.score({m:H.to_ingredients(T.vocab,Pu[i],Gpt[i],Mpt[i],thr) for i,m in enumerate(n5t)})
            print(dict(head_pool=hp,fuse=fuse,thr=thr,if1=r["ingredient_f1"],gf1=r["group_f1"],wmape=r["weight_wmape"]),flush=True)
# january grams: gemini prompt x scale x blend with head total (head trained on all pool)
T=H.Targets(b,pool,k=200); h=S.fit_head(Xp,pool,T); _,_,Mjt=h.predict(Xt[ix(test,jt)])
_,_,Mjp=S.oof_head(Xp,pool,T)
Mjp=Mjp[ix(pool,jp)]
for p in S.PROMPTS:
    gm_p=np.array([max(sum(gem[p][m][0].values()),1) for m in jp]); y=b.meals.loc[jp,"total_mass_g"].values
    for w in [0,0.25,0.5,0.75]:
        tot_p=np.exp((1-w)*np.log(gm_p)+w*np.log(np.maximum(Mjp,1)))
        s=float(np.median(y/tot_p))
        preds={}
        for i,m in enumerate(jt):
            g=gem[p][m][0] or {"food":1}
            gt=max(sum(g.values()),1); tot=s*np.exp((1-w)*np.log(gt)+w*np.log(max(Mjt[i],1)))
            preds[m]={n:v*tot/gt for n,v in g.items()}
        r=sc.score(preds)
        print(dict(jan_prompt=p,w_head=w,scale=round(s,3),if1=r["ingredient_f1"],gf1=r["group_f1"],wmape=r["weight_wmape"]),flush=True)
