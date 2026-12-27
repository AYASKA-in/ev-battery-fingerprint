import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle
plt.rcParams.update({"font.size":6.4,"pdf.fonttype":42,"mathtext.fontset":"dejavusans"})
B,O,R,G,K="#257de0","#f47230","#c8551b","#00a884","#6b7280"
TXT,SUB="#1f2937","#4b5563"
fig=plt.figure(figsize=(7.16,4.75)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,66); ax.axis("off")

def card(x,y,w,h,title,body,c,bs=5.9,ts=6.5,body_dy=0):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.0",ec=c,fc="white",lw=0.9,zorder=2))
    hh=3.3
    ax.add_patch(FancyBboxPatch((x,y+h-hh),w,hh,boxstyle="round,pad=0,rounding_size=1.0",ec=c,fc=c,lw=0.9,zorder=3))
    ax.add_patch(FancyBboxPatch((x,y+h-hh),w,hh/2,boxstyle="square,pad=0",ec=c,fc=c,lw=0,zorder=3))
    ax.text(x+w/2,y+h-hh/2,title,ha="center",va="center",fontsize=ts,weight="bold",color="white",zorder=4)
    if body: ax.text(x+w/2,y+(h-hh)/2+body_dy,body,ha="center",va="center",fontsize=bs,color=TXT,linespacing=1.38,zorder=4)
def arrow(p,q,c="#9ca3af",rad=0.0,lw=1.0,ls="-"):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=7,lw=lw,color=c,ls=ls,
                 connectionstyle=f"arc3,rad={rad}",shrinkA=0,shrinkB=0,zorder=1))
def header(x,w,n,t,c):
    ax.add_patch(Circle((x+1.6,63.2),1.45,fc=c,ec="none",zorder=3))
    ax.text(x+1.6,63.2,str(n),ha="center",va="center",fontsize=6.6,weight="bold",color="white",zorder=4)
    ax.text(x+3.7,63.2,t,ha="left",va="center",fontsize=7.2,weight="bold",color=TXT)
    ax.plot([x,x+w],[61.0,61.0],color=c,lw=1.4,solid_capstyle="round")

c1,w1=0.8,15.6; c2,w2=19.4,21.6; c3,w3=44.2,20.6; c4,w4=67.8,15.0; c5,w5=86.0,13.3
header(c1,w1,1,"Fleet data",B); header(c2,w2,2,"Label-free features",B); header(c3,w3,3,"Two estimators",O)
header(c4,w4,4,"Ageing rule",R); header(c5,w5,5,"Outputs",G)

# 1
card(c1,40.5,w1,19.0,"Charging snippets","128 steps × 8 channels\ncell V (mean/max/min)\ncurrent · SOC\ncell T (max/min) · time\n+ mileage $m$, vehicle $i$",B)
card(c1,27.5,w1,11.0,"Per-vehicle stream","ordered by mileage;\nlabelled + unlabelled\nsnippets",B)
card(c1,17.5,w1,8.0,"Labels $y$ (Ah)","train $R$ and $X$\n(training folds)",K)
# 2
card(c2,45.5,w2,14.0,"Snippet features  $\\mathbf{x}$","20 statistics: Ah, Ah/SOC,\n$\\Delta V$/Ah, voltages, cell spread,\ntemperature, current, SOC",B)
card(c2,30.5,w2,13.0,"Fingerprint  $\\mathbf{f}_{i,k}$   (Eq. 5)","rolling median of 8 statistics\nover the previous $W=300$ snippets",B,body_dy=1.6)
for j,t in enumerate(["label-free","causal","all snippets"]):
    xx=c2+1.6+j*6.4
    ax.add_patch(FancyBboxPatch((xx,31.6),5.8,2.3,boxstyle="round,pad=0,rounding_size=1.1",fc="#eaf2fd",ec="none",zorder=4))
    ax.text(xx+2.9,32.75,t,ha="center",va="center",fontsize=5.3,color=B,weight="bold",zorder=5)
card(c2,17.5,w2,11.0,"Anchor & drift   (Eq. 6)","$\\mathbf{a}=\\mathbf{f}$ at the 100th snippet\n$\\mathbf{d}=\\mathbf{f}-\\mathbf{a}$",B)
# 3
card(c3,40.5,w3,19.0,"Reference  $R$","LightGBM on $(\\mathbf{x},m,\\mathbf{f})$\n63 leaves · lr 0.03 · ≤2000 trees\nearly stop on held-out vehicles\n\naccurate in range; cannot go\nbelow the lowest training label",O)
card(c3,17.5,w3,19.5,"Extrapolating  $X$   (Eq. 7)","ridge on $(\\mathbf{a},\\mathbf{d},m)$, ±3 s.d. clip\n+ LightGBM residual\n\nlinear stage continues the\nfade trend beyond the labels",O)
ax.text(c3+w3/2,38.7,"$R$ never sees $\\mathbf{a}$, $\\mathbf{d}$",ha="center",va="center",fontsize=5.5,style="italic",color=SUB)
# 4 rule: decision diamond
cx,cy=c4+w4/2,47.5
ax.add_patch(Polygon([[cx,cy+6.2],[cx+6.6,cy],[cx,cy-6.2],[cx-6.6,cy]],closed=True,fc="white",ec=R,lw=1.1,zorder=2))
ax.text(cx,cy,"$m > m^{\\ast}$ ?",ha="center",va="center",fontsize=7.0,weight="bold",color=TXT,zorder=3)
ax.text(cx,57.6,"$m^{\\ast}$ = 99th pct of\ntraining mileage",ha="center",va="center",fontsize=5.5,color=SUB)
def pill(x,y,w,h,t,fc,ec,tc,fs=6.6):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=fc,ec=ec,lw=0.9,zorder=2))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=tc,weight="bold",zorder=3)
pill(c4+0.1,29.2,5.4,4.6,"$\\hat{y}=R$","#fff","#d1d5db",TXT,fs=6.2)
pill(c4+6.2,29.2,8.8,4.6,"$\\hat{y}=\\min(R,X)$","#fde4d6",R,R,fs=6.0)
arrow((cx-0.4,cy-6.2),(c4+2.8,33.9),c="#9ca3af",rad=-0.2); arrow((cx+0.4,cy-6.2),(c4+10.6,33.9),c=R,rad=0.2)
ax.text(c4+3.0,38.0,"no",fontsize=5.8,color=SUB,ha="center"); ax.text(c4+12.0,38.0,"yes",fontsize=5.8,color=R,ha="center",weight="bold")
ax.text(cx,26.0,"$X$ may only lower $R$\nno tuned parameters",ha="center",va="center",fontsize=5.6,color=SUB,linespacing=1.35)
card(c4,17.5,w4,5.8,"Basis","",K,ts=5.9)
ax.text(cx,19.2,"capacity does not recover",ha="center",va="center",fontsize=5.4,color=TXT,zorder=4)
# 5 outputs
outs=[("Estimate $\\hat{y}$","per snippet, Ah"),("5,000 km mean","causal, per vehicle"),("Interval $\\hat{y}\\pm h$","vehicle-level\nconformal (Eq. 9)"),("Low-capacity flag","< 85 % / 90 % nominal")]
ys=[51.5,41.5,31.0,20.5]
for (t,b),y in zip(outs,ys): card(c5,y,w5,8.2,t,b,G,ts=6.1,bs=5.5)
# flows
arrow((c1+w1/2,40.5),(c1+w1/2,38.5),c=B)
arrow((c1+w1,33),(c2,52),c=B,rad=-0.15); arrow((c1+w1,33),(c2,37),c=B)
arrow((c2+w2/2,30.5),(c2+w2/2,28.5),c=B)
arrow((c2+w2,52.5),(c3,52.5),c=B); arrow((c2+w2,37),(c3,46),c=B,rad=0.1); arrow((c2+w2,23),(c3,24.5),c=B)
arrow((c3+w3,50.5),(cx-3.3,cy+3.1),c=O,rad=-0.1); arrow((c3+w3,27),(cx-6.6,cy),c=O,rad=0.35)
for y in ys: arrow((c4+w4+0.1,31.5),(c5,y+3.4),c=G,rad=0.0)
# bottom bands with chips
def band(y,h,title,items,c,fc):
    ax.add_patch(FancyBboxPatch((0.8,y),98.5,h,boxstyle="round,pad=0,rounding_size=1.0",ec="none",fc=fc,zorder=0))
    ax.text(2.2,y+h/2,title,ha="left",va="center",fontsize=6.4,weight="bold",color=c)
    x0=15.8; n=len(items); wd=(99.3-x0-0.8)/n
    for j,t in enumerate(items):
        ax.add_patch(FancyBboxPatch((x0+j*wd+0.4,y+0.9),wd-0.8,h-1.8,boxstyle="round,pad=0,rounding_size=1.0",fc="white",ec="#e5e7eb",lw=0.6,zorder=1))
        ax.text(x0+j*wd+wd/2,y+h/2,t,ha="center",va="center",fontsize=5.5,color=TXT,linespacing=1.3,zorder=2)
band(8.4,7.4,"Evaluation\nprotocol",["unseen vehicles\nvehicle-disjoint 5-fold","later life\ntrain < P60, test ≥ P60","cross-manufacturer\nds1 ↔ ds2","external fleet\n20 vehicles","vehicle-level\nWilcoxon + bootstrap","rule frozen\nseeds 1–4 confirm"],K,"#f3f4f6")
band(0.4,7.4,"Controls &\ndeployment",["permuted fingerprint\n(leakage control)","monotone, shift and\ncombination baselines","published method\nsame test vehicles","streaming state\n300 × 8 + anchor","replay: zero\ntraining/serving skew","9.5 ms median\nper snippet"],G,"#e9f8f3")
fig.savefig("/home/claude/paper/figs/fig_pipeline.pdf"); fig.savefig("/home/claude/paper/figs/fig_pipeline.png",dpi=220)
