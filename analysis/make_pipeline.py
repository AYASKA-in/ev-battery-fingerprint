import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.size":6.6,"pdf.fonttype":42,"mathtext.fontset":"dejavusans"})
B,O,G,K="#257de0","#f47230","#00b894","#7a7a7a"
FB,FO,FG,FK="#eaf2fd","#fef0e7","#e3f7f1","#f4f4f4"
fig=plt.figure(figsize=(7.16,4.9)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,68); ax.axis("off")
def box(x,y,w,h,title,body,ec,fc,ts=6.8,bs=5.9,tw="bold"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=0.9",ec=ec,fc=fc,lw=1.0))
    ax.text(x+w/2,y+h-1.3,title,ha="center",va="top",fontsize=ts,weight=tw,color="#1d1d1f")
    if body: ax.text(x+w/2,y+h-1.3-2.6,body,ha="center",va="top",fontsize=bs,color="#333",linespacing=1.32)
def arrow(x1,y1,x2,y2,c="#555",ls="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=7,lw=0.9,color=c,linestyle=ls,shrinkA=0,shrinkB=0))
def stage(x,w,n,t):
    ax.text(x+w/2,66.6,f"{n}  {t}",ha="center",va="top",fontsize=7.4,weight="bold",color="#1d1d1f")
# columns
c1,w1=0.8,16.0; c2,w2=19.8,23.5; c3,w3=46.3,21; c4,w4=69.8,13.6; c5,w5=86.3,13.2
stage(c1,w1,"1","Fleet data"); stage(c2,w2,"2","Label-free features"); stage(c3,w3,"3","Two estimators"); stage(c4,w4,"4","Ageing rule"); stage(c5,w5,"5","Outputs")
# 1 data
box(c1,41,w1,22.5,"Charging snippets","128 time steps × 8 channels\nmean cell V, current, SOC,\nmax/min cell V,\nmax/min cell T, time\n\n+ odometer mileage $m$\n+ vehicle id $i$, charge event",B,FB)
box(c1,26.5,w1,12.5,"Per-vehicle stream","snippets ordered by mileage;\nlabelled and unlabelled\nsnippets both used",B,FB)
box(c1,16.5,w1,8.0,"Capacity labels $y$","train $R$ and $X$\n(training folds only)",K,FK)
# 2 features
box(c2,48,w2,15.5,"Snippet features $\\mathbf{x}$ (20)","Ah throughput, Ah per SOC,\n$\\Delta V$ per Ah, mean/start/end voltage,\ncell spread, temperature, current,\nstart/end SOC, $\\Delta$SOC, duration",B,FB)
box(c2,31,w2,15,"Causal fingerprint $\\mathbf{f}_{i,k}$  (Eq. 5)","median of 8 statistics over the\nvehicle's previous $W=300$ snippets,\nplus history size\n\nno labels · past only · all snippets",B,FB)
box(c2,16.5,w2,12.5,"Anchor and drift  (Eq. 6)","$\\mathbf{a}_{i,k}=\\mathbf{f}_{i,\\min(k,100)}$\n$\\mathbf{d}_{i,k}=\\mathbf{f}_{i,k}-\\mathbf{a}_{i,k}$\n(drift $=0$ before the 100th snippet)",B,FB)
# 3 estimators
box(c3,40,w3,23.5,"Reference estimator $R$","LightGBM on $(\\mathbf{x},\\,m,\\,\\mathbf{f})$\n≤ 2000 trees, 63 leaves, lr 0.03\nearly stopping on 20 % held-out\ntraining vehicles (patience 300)\n\naccurate inside the training range;\ncannot predict below training labels",O,FO)
box(c3,16.5,w3,21.5,"Extrapolating $X$  (Eq. 7)","ridge ($\\alpha=10$) on standardised\n$(\\mathbf{a},\\,\\mathbf{d},\\,m)$ clipped to ±3 s.d.\n+ LightGBM residual $g(\\mathbf{x},\\mathbf{a},\\mathbf{d})$\n\nlinear stage continues the fade\ntrend beyond the training labels",O,FO)
# 4 rule
box(c4,25,w4,38.5,"One-sided rule\n(Eq. 8)","",O,"#fde3d2")
ax.text(c4+w4/2,52.5,"$m \\leq m^{\\ast}$:\n$\\hat{y}=R$",ha="center",va="center",fontsize=7.0,linespacing=1.4)
ax.plot([c4+1.5,c4+w4-1.5],[47.2,47.2],color=O,lw=0.6)
ax.text(c4+w4/2,41.5,"$m > m^{\\ast}$:\n$\\hat{y}=\\min(R,\\,X)$",ha="center",va="center",fontsize=7.0,linespacing=1.4)
ax.text(c4+w4/2,31.2,"$m^{\\ast}$ = 99th percentile\nof training mileage\n\n$X$ may only lower $R$\nno tuned parameters",ha="center",va="center",fontsize=5.9,color="#333",linespacing=1.3)
box(c4,16.5,w4,7.6,"Basis","capacity does not\nrecover with use",K,FK,ts=6.2,bs=5.7)
# 5 outputs
outs=[("Capacity estimate $\\hat{y}$","per snippet (Ah)"),("5,000 km average","causal, per vehicle"),("Interval $\\hat{y}\\pm h$","vehicle-level\nconformal (Eq. 9)"),("Low-capacity flag","below 85 % / 90 %\nof nominal")]
ys=[55,45,33.5,22]; hs=[8.5,8.5,9.5,9.5]
for (t,b),y,h in zip(outs,ys,hs): box(c5,y,w5,h,t,b,G,FG,ts=6.4,bs=5.9)
# arrows
arrow(c1+w1/2,41,c1+w1/2,39.3); arrow(c1+w1+0.3,33,c2-0.3,55.5); arrow(c1+w1+0.3,32.5,c2-0.3,38.5)
arrow(c2+w2/2,31,c2+w2/2,29.3)
arrow(c2+w2+0.3,55.5,c3-0.3,54); arrow(c2+w2+0.3,38.5,c3-0.3,51); arrow(c2+w2+0.3,22.8,c3-0.3,27)
arrow(c2+w2+0.3,54.5,c3-0.3,31,c="#999"); 
ax.text(c2+w2/2,15.0,"$R$ never sees $\\mathbf{a}$ or $\\mathbf{d}$",ha="center",va="center",fontsize=5.8,style="italic",color="#555")
arrow(c3+w3+0.3,52,c4-0.3,52); arrow(c3+w3+0.3,27,c4-0.3,41.5)
for y,h in zip(ys,hs): arrow(c4+w4+0.3,44,c5-0.3,y+h/2)
# bottom bands
def band(y,h,title,items,ec,fc):
    ax.add_patch(FancyBboxPatch((0.8,y),98.7,h,boxstyle="round,pad=0.25,rounding_size=0.9",ec=ec,fc=fc,lw=0.9))
    ax.text(2.0,y+h/2,title,ha="left",va="center",fontsize=6.6,weight="bold",color="#1d1d1f")
    n=len(items); x0=17.5; wd=(98.5-x0)/n
    for j,t in enumerate(items):
        ax.text(x0+wd*j+wd/2,y+h/2,t,ha="center",va="center",fontsize=5.8,color="#333",linespacing=1.25)
        if j: ax.plot([x0+wd*j]*2,[y+0.9,y+h-0.9],color="#cfcfcf",lw=0.6)
band(7.2,6.6,"Evaluation\nprotocol",["unseen vehicles:\nvehicle-disjoint\n5-fold","later life:\ntrain < P60 mileage,\ntest ≥ P60","cross-\nmanufacturer\nds1 ↔ ds2","external fleet:\n20 vehicles,\ncurrent withheld","vehicle-level\nWilcoxon + 2,000\nbootstrap resamples","rule frozen;\nseeds 1–4\nconfirmatory"],K,FK)
band(0.3,6.0,"Controls and\ndeployment",["permuted\nfingerprint\n(leakage control)","monotone, shift\nand combination\nbaselines","published method\non the same\ntest vehicles","streaming service:\n300 × 8 values\n+ anchor per vehicle","replay: zero\ntraining/serving\nskew","9.5 ms median\nper snippet\n(single thread)"],G,FG)
fig.savefig("/home/claude/paper/figs/fig_pipeline.pdf"); fig.savefig("/home/claude/paper/figs/fig_pipeline.png",dpi=220)
