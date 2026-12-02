import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
import stack as S
from common import bench, source_of
b=bench(); pool,test=list(b.fit_ids),list(b.heldout_ids)
S.build(pool,test); d=S.build.debug
Fp,Ft,y=d["Fp"],d["Ft"],d["y_pool"]; yt=b.meals.loc[test,"protein_g"].values
jan=Ft.january.values==1
def rep(name,p):
    e=np.abs(p-yt); print("%-34s all %.2f  n5k %.2f  jan %.2f"%(name,e.mean(),e[~jan].mean(),e[jan].mean()),flush=True)
base=dict(max_iter=400,learning_rate=0.04,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.0,random_state=0)
rep("gbm MAE (current)",HGB(loss="absolute_error",**base).fit(Fp,y).predict(Ft))
rep("gbm squared",HGB(**base).fit(Fp,y).predict(Ft))
rep("gbm MAE 800 it lr .02",HGB(loss="absolute_error",**{**base,"max_iter":800,"learning_rate":0.02}).fit(Fp,y).predict(Ft))
rep("gbm MAE leaves 31",HGB(loss="absolute_error",**{**base,"max_leaf_nodes":31}).fit(Fp,y).predict(Ft))
pca=PCA(32,random_state=0).fit(d["X_pool"])
Pp=pd.DataFrame(pca.transform(d["X_pool"]),columns=["pc%d"%i for i in range(32)]); Pt=pd.DataFrame(pca.transform(d["X_test"]),columns=Pp.columns)
rep("gbm MAE + 32 PCA feats",HGB(loss="absolute_error",**base).fit(pd.concat([Fp,Pp],axis=1),y).predict(pd.concat([Ft,Pt],axis=1)))
# seed-bagging
ps=[HGB(loss="absolute_error",**{**base,"random_state":s}).fit(Fp,y).predict(Ft) for s in range(5)]
rep("gbm MAE bag5 (no subsample, ~same)",np.mean(ps,0))
for c in ["ridge_protein","v1_direct","gepa_direct","final_lookup"]: rep("single: "+c,Ft[c].values)
