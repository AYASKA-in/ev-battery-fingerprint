import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"axes.edgecolor":"#888","pdf.fonttype":42})
B,O,G="#257de0","#f47230","#00b894"
U="/mnt/user-data/uploads/noval/results/oof/"; V="/home/claude/val/"
def pv(df,col): return df.assign(e2=(df[col]-df.y)**2).groupby("car").e2.mean()**.5
# Fig A: per-vehicle R vs rule
sets=[("ds1, later life (seed 1)",U+"Jc_A2_late_s1_ds1_A2b_oof.csv.gz"),("ds2, later life (seed 1)",U+"Jc_A2_late_s1_ds2_A2b_oof.csv.gz"),("ds2$\\to$ds1, cross-manufacturer (seed 0)",U+"Kc_A2b_cross_ds2to1_s0_oof.csv.gz")]
fig,ax=plt.subplots(1,3,figsize=(7.16,2.45))
for a,(t,f) in zip(ax,sets):
    D=pd.read_csv(f); r=pv(D,"pR"); u=pv(D,"pred"); lim=max(r.max(),u.max())*1.05
    a.plot([0,lim],[0,lim],color="#999",lw=0.8,zorder=1)
    a.scatter(r,u,s=14,color=B,edgecolor="white",linewidth=0.5,zorder=2)
    a.set_xlim(0,lim); a.set_ylim(0,lim); a.set_aspect("equal")
    a.set_title(t,fontsize=8); a.set_xlabel("Reference $R$, per-vehicle RMSE (Ah)")
    a.text(0.04,0.95,f"{(u<r).sum()}/{len(r)} vehicles below the diagonal\n(rule more accurate)",transform=a.transAxes,va="top",fontsize=7,color="#333")
ax[0].set_ylabel("Rule, per-vehicle RMSE (Ah)")
fig.tight_layout(); fig.savefig("/home/claude/paper/figs/fig_pervehicle.pdf"); fig.savefig("/home/claude/paper/figs/fig_pervehicle.png",dpi=200)
# Fig B: learning curve + per-vehicle ECDF
fig,ax=plt.subplots(1,2,figsize=(7.16,2.5))
for d,c in ((1,B),(2,O)):
    C=json.load(open(V+f"V_curve_ds{d}.json")); fr=["0.25","0.5","0.75","1.0"]
    m=[np.mean([x["test"][0] for x in C[k]]) for k in fr]; s=[np.std([x["test"][0] for x in C[k]],ddof=1) if len(C[k])>1 else 0 for k in fr]
    x=[25,50,75,100]; ax[0].errorbar(x,m,yerr=s,color=c,marker="o",ms=4,lw=2,capsize=2,label=f"ds{d}")
    ax[0].annotate(f"ds{d}",(100,m[-1]),xytext=(4,0),textcoords="offset points",color=c,va="center",fontsize=8)
ax[0].set_xlabel("Training vehicles used (% of fold)"); ax[0].set_ylabel("Test RMSE, unseen vehicles (Ah)"); ax[0].set_xticks([25,50,75,100]); ax[0].set_xlim(18,110)
ax[0].set_title("(a) Learning curve, $R$ (seed 0)",fontsize=8)
for d,c in ((1,B),(2,O)):
    A=pd.read_csv(U+f"E_gbdt_robustval_ds{d}_oof.csv.gz",usecols=["idx","car","y","pred"]).rename(columns={"pred":"nofp"})
    F=pd.read_csv(U+f"E_gbdtctx_robustval_ds{d}_oof.csv.gz",usecols=["idx","pred"]).rename(columns={"pred":"fp"}); M=A.merge(F,on="idx")
    for col,ls,lab in (("nofp","--","no fingerprint"),("fp","-","with fingerprint ($R$)")):
        v=np.sort(pv(M,col).values); ax[1].step(v,np.arange(1,len(v)+1)/len(v),where="post",color=c,ls=ls,lw=2 if ls=="-" else 1.4,label=f"ds{d}, {lab}")
ax[1].set_xlabel("Per-vehicle RMSE (Ah)"); ax[1].set_ylabel("Share of unseen vehicles"); ax[1].legend(fontsize=6.5,frameon=False,loc="lower right")
ax[1].set_title("(b) Per-vehicle error, vehicle-disjoint (seed 0)",fontsize=8)
fig.tight_layout(); fig.savefig("/home/claude/paper/figs/fig_curves.pdf"); fig.savefig("/home/claude/paper/figs/fig_curves.png",dpi=200)
