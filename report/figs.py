import json,csv,glob,sys,os,re,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/rl-group6/projects/"; R=W+"report_work/"; X=W+"sf_ext/results/"; F="fig/"
B,O,Q,V,RD,Y,M,G="#257de0","#f47230","#00b894","#6a4ce2","#ec4647","#f2a600","#ee7fac","#008a17"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":.6,"axes.axisbelow":True,"axes.edgecolor":"#999","xtick.color":"#555","ytick.color":"#555","legend.frameon":False,"lines.linewidth":1.6,"savefig.dpi":190})
def save(f,n): f.tight_layout(); f.savefig(F+n); plt.close(f)
sys.path.insert(0,R)
src=open(R+"parse_curves.py").read().split("L = ")[0]; exec(src)
L=W+"sf_train/logs/"
def sm(y,k=9):
    y=np.asarray(y,float); return np.convolve(np.pad(y,(k//2,k-1-k//2),mode="edge"),np.ones(k)/k,"valid")
runs=[("main at same budget",L+"train_seed0.log",O,524288),("A1 no smoothness",L+"abl_A1_nosmooth.log",Y,524288),("A2 thrust +30%",L+"abl_A2_offset_t2w130.log",M,524288),("A3 thrust DR",L+"abl_A3_dr_t2w30.log",G,524288),("A4 time in actor",L+"abl_A4_time_actor.log",V,524288),("A5 2048 envs",L+"abl_A5_batch2048.log",RD,131072)]
f,a=plt.subplots(figsize=(7,3.3))
for n,p,c,fr in runs:
    d=np.array(parse(p)); x=d[:,0]*fr/1e9; s=x<=1.6; a.plot(x[s],sm(d[:,1])[s],color=c,label=n,lw=1.4)
a.set(xlabel="training frames (billions)",ylabel="training tracking error (m)",ylim=(0,.45)); a.legend(ncol=2); save(f,"abl.png")
def grid(path):
    d={}
    for r in csv.DictReader(open(path)): d.setdefault(r["traj"],[]).append((float(r["kf_scale"]),float(r["mean_err"]),float(r["crash_rate"])))
    return {k:np.array(sorted(v)) for k,v in d.items()}
def gridfig(series,fn):
    f,ax=plt.subplots(1,3,figsize=(7.2,3.1),sharey=True)
    for a,t in zip(ax,("slow","normal","fast")):
        for n,p,c,m in series:
            g=grid(X+p)[t]; a.plot(g[:,0],g[:,1],color=c,marker=m,ms=4,label=n); k=g[:,2]>.5
            a.scatter(g[k,0],g[k,1],marker="X",s=55,color=c,edgecolor="w",lw=.7,zorder=5)
        a.axvspan(.787,.82,color="#ddd",alpha=.7,lw=0); a.set_title("figure-eight "+t,fontsize=9); a.set_xlabel("thrust coefficient scale kf")
    ax[0].set_ylabel("mean error (m)"); h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc="upper center",ncol=len(l),fontsize=8)
    f.tight_layout(rect=(0,0,1,.92)); f.savefig(F+fn); plt.close(f)
fin="final/robust_"
gridfig([("authors",fin+"deploy.csv",B,"o"),("ours 15k",fin+"ours.csv",O,"s"),("A3 (thrust DR)",fin+"A3_dr.csv",G,"^"),("Version A",fin+"versionA.csv",V,"D")],"gridA.png")
gridfig([("Version A",fin+"versionA.csv",V,"D"),("A-cont (no history)",fin+"versionA_cont.csv",Y,"v"),("B, K=10",fin+"versionB_K10.csv",B,"o"),("B, K=1",fin+"versionB_K1.csv",RD,"s")],"gridB.png")
gridfig([("ours x1.22","thrust_scale/robust_ours_x1.22.csv",O,"s"),("C1 x1.22","versionC/robust_versionC1_x1.22.csv",Q,"o"),("C2 x1.0","versionC/robust_versionC2_x1.0.csv",V,"D")],"gridC.png")
def load(p):
    z=np.load(p,allow_pickle=True); d=z["data"]; c={str(n):i for i,n in enumerate(z["columns"])}; return d,c
AU=R+"author_real/";OU=R+"real2/ours/our/";VA=R+"real2/verA/"
def med(p):
    d,c=load(p); t=d[:,c["track_step"]]>=0; return np.hypot(d[t,c["x"]]-d[t,c["tx"]],d[t,c["y"]]-d[t,c["ty"]]).mean()
cats=["fig8_slow","fig8_normal","fig8_fast","poly","pentagram_slow","zigzag"]
paper=[.016,.028,.051,.032,.024,.052]
bad=("235127","001322")
def m(dir_): return [np.mean([med(p) for p in sorted(glob.glob(dir_+"*_"+k+"_cflib.npz")) if not any(b in p for b in bad)] or [np.nan]) for k in cats]
res={"authors":m(AU),"ours":m(OU),"A":m(VA)}; print(res)
f,a=plt.subplots(figsize=(7.2,3.2)); x=np.arange(6)
for i,(n,v,c) in enumerate((("paper (motion capture)",paper,"#888"),("authors' policy, our drone",res["authors"],B),("our policy",res["ours"],O),("Version A",res["A"],Q))):
    xs=x+(i-1.5)*.2; a.bar(xs,np.nan_to_num(v),.18,color=c,label=n)
    for xx,vv in zip(xs,v): a.text(xx,(0 if np.isnan(vv) else vv)+.003,"n/a" if np.isnan(vv) else f"{vv*100:.0f}" if vv>=.1 else f"{vv*100:.1f}",ha="center",fontsize=6.5,color="#444")
a.set_xticks(x,[k.replace("_"," ") for k in cats]); a.set_ylabel("MED (m); labels in cm"); a.set_ylim(0,.25); a.legend(ncol=4,fontsize=7.5,loc="upper center",bbox_to_anchor=(.5,1.17),columnspacing=1); a.grid(axis="x",visible=False); save(f,"med.png")
# heading drift
f,a=plt.subplots(figsize=(7,3))
for D,n,c in ((AU,"authors' policy",B),(OU,"our policy",O),(VA,"Version A",Q)):
    first=True
    for p in sorted(glob.glob(D+"*.npz")):
        d,k=load(p); t=d[:,k["track_step"]]>=0
        if not t.any(): continue
        w,xx,yy,zz=[d[t,k[q]] for q in("qw","qx","qy","qz")]; yaw=np.degrees(np.unwrap(np.arctan2(2*(w*zz+xx*yy),1-2*(yy**2+zz**2)))); tt=d[t,k["t"]]
        a.plot(tt-tt[0],yaw-yaw[0],color=c,lw=1.1,label=n if first else None); first=False
a.set(xlabel="time since start of tracking (s)",ylabel="heading change (deg)"); a.legend(loc="lower left"); save(f,"yaw.png")
# crash landing tilt for pentagram slow ours vs A
f,ax=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True)
for a,(p,n,c) in zip(ax,((OU+"20261208_190521_pentagram_slow_cflib.npz","our policy: crash while landing",O),(VA+"20261208_181152_pentagram_slow_cflib.npz","Version A: normal landing",Q))):
    d,k=load(p); t=d[:,k["track_step"]]>=0; t0=d[np.where(t)[0][-1],k["t"]]; tt=d[:,k["t"]]-t0; s=(tt>-2)&(tt<2)
    tilt=np.degrees(np.arccos(np.clip(1-2*(d[:,k["qx"]]**2+d[:,k["qy"]]**2),-1,1)))
    a.plot(tt[s],tilt[s],color=c); a.axvline(0,color="#666",ls=":",lw=1); a.set_title(n,fontsize=9); a.set_xlabel("time since tracking ended (s)")
ax[0].set_ylabel("tilt (deg)"); save(f,"landing.png")
# path overlay
f,ax=plt.subplots(2,3,figsize=(7.2,5.2))
P=[(AU,"190103_fig8_normal"),(VA,"173231_fig8_normal"),(OU,"185950_fig8_fast"),(AU,"192946_zigzag"),(OU,"190521_pentagram_slow"),(VA,"181722_pentagram_fast")]
for a,(D,n) in zip(ax.flat,P):
    p=glob.glob(D+"*"+n+"_cflib.npz")[0]; d,k=load(p); t=d[:,k["track_step"]]>=0; nm,c={AU:("authors",B),OU:("ours",O),VA:("Version A",Q)}[D]
    a.plot(d[t,k["x"]],d[t,k["y"]],color=c,lw=.9,label="flown"); a.plot(d[t,k["tx"]],d[t,k["ty"]],"k--",lw=.9,label="reference"); a.set_aspect("equal","datalim"); a.set_title(f"{nm}: {n[7:].replace('_',' ')}, MED {med(p)*100:.1f} cm",fontsize=8); a.tick_params(labelsize=7)
save(f,"paths.png")
# C1 heading
l=open(W+"sf_ext/logs/post_versionC1.log").read(); g={}
for n,y in re.findall(r"kit_si (\w+)_\d\.npz.*?yaw drift\s+([-+]\d+)",l): g.setdefault(n,[]).append(abs(int(y)))
print(g)
