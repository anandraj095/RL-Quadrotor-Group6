import numpy as np, json, sys, os, glob
def eul(d,c):
    w,x,y,z=[d[:,c[k]] for k in ("qw","qx","qy","qz")]
    return np.degrees(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))), np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
rows=[]
for f in sys.argv[1:]:
    z=np.load(f,allow_pickle=True); d=z["data"]; c={str(n):i for i,n in enumerate(z["columns"])}; m=json.loads(str(z["meta"]))
    tr=d[:,c["track_step"]]>=0
    if not tr.any(): continue
    yaw,tilt=eul(d,c); idx=np.where(tr)[0]; i0,i1=idx[0],idx[-1]
    post=np.arange(i1+1,len(d)); 
    wrap=(yaw[i1]+180)%360-180
    mx=tilt[post].max() if len(post) else float('nan')
    yr=np.abs(d[post,c["cmd_yaw_dps"]]).max() if len(post) else float('nan')
    trk_ok = "TRACK" not in m["result"].split("|")[0] or m["result"].startswith("ok")
    t=d[:,c["t"]]; dur=t[i1]-t[i0]
    print(f"{f.split('/')[-2][:6]:6s} {os.path.basename(f)[:34]:34s} trk {dur:4.1f}s yaw drift {yaw[i1]-yaw[i0]:+5.0f} -> heading at handover {wrap:+5.0f} | landing: max tilt {mx:4.0f} max yaw-rate cmd {yr:4.0f} | {m['result'][:45]}")
