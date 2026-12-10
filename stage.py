"""Theatre engine: one fixed seat in the audience; actors walk, gesture, sit, leave.
python stage.py t0 t1 out.mp4 [noaudio] | still cue ... | steps"""
import json,sys,subprocess,wave
from pathlib import Path
import numpy as np,cv2
D=Path(__file__).parent; S=D/"stage/spr"; W,H,FPS=1920,1080,24; UH=505/560
TL=json.load(open(D/"timeline.json",encoding="utf8")); META=json.load(open(S/"meta.json")); SC={s["n"]:s["t"] for s in TL["scenes"]}; SC[8]=TL["body_end"]
LN={e["i"]:e for e in TL["ev"] if e["k"]=="L"}; PS={}
for e in TL["ev"]:
    if e["k"]=="P": PS.setdefault(e["shot"],e)
SH={s["id"]:s for s in TL["shots"]}
KU={"شیلان":"shilan","دایک":"mother","برا":"brother","ئازاد":"azad","مام وەلی":"wali","حەجاج":"hajjaj"}
def T(c):
    if isinstance(c,(int,float)): return float(c)
    if "+" in c: b,o=c.split("+"); g=float(o)
    elif "-" in c: b,o=c.split("-"); g=-float(o)
    else: b,g=c,0.
    if b[0]=="L": return (LN[int(b[1:-1])]["e"] if b[-1]=="e" else LN[int(b[1:])]["s"])+g
    if b[0]=="S": return SC[int(b[1:])]+g
    if b in PS: return PS[b]["s"]+g
    if b[:-1] in PS: return PS[b[:-1]]["e"]+g
    return SH[b]["s"]+g
class Actor:
    def __init__(s,n): s.n=n; s.ev=[]
A={}
def do(who,cue,**k): A.setdefault(who,Actor(who)).ev.append((T(cue),k))
from blocking import block,DOOR,SUN
block(do,SC,T)
for a in A.values(): a.ev.sort(key=lambda e:e[0])
def ss(u): v=np.clip(u,0,1); return v*v*(3-2*v)
def walkpos(u):          # ease in and out, steady middle
    a=.12; u=min(1.,max(0.,u)); v=1/(1-a)
    return v*u*u/(2*a) if u<a else (1-v*(1-u)**2/(2*a) if u>1-a else v*(u-a/2))
def state(a,t):
    s=dict(on=False,x=0.,z=.5,d=1,pose="stand",pp=None,tp=-9,walk=None,dim=1.,gait=None); mv=None
    for te,k in a.ev:
        if te>t: break
        if mv:
            if te<mv[5] and "to" not in k and "at" not in k: pass
            else:
                v=walkpos((te-mv[0])/(mv[5]-mv[0])); s["x"]=mv[1]+(mv[3]-mv[1])*v; s["z"]=mv[2]+(mv[4]-mv[2])*v
                if te>=mv[5] and mv[7]: s["d"]=mv[7]
                mv=None
        if "at" in k: s["x"],s["z"]=k["at"]; s["on"]=True
        if "off" in k: s["on"]=False
        if "d" in k and "to" not in k: s["d"]=k["d"]
        if "dim" in k: s["dim"]=k["dim"]
        if "to" in k:
            x,z=k["to"]; L=abs(x-s["x"])*800+abs(z-s["z"])*330; dur=k.get("t") or max(.8,L/k.get("v",165)); mv=(te,s["x"],s["z"],x,z,te+dur,L,k.get("d"),k.get("gait"))
            if abs(x-s["x"])>.02: s["d"]=1 if x>s["x"] else -1
        if "pose" in k and k["pose"]!=s["pose"]: s["pp"],s["pose"],s["tp"]=s["pose"],k["pose"],te
    if mv:
        u=(t-mv[0])/(mv[5]-mv[0]); v=walkpos(u); s["x"]=mv[1]+(mv[3]-mv[1])*v; s["z"]=mv[2]+(mv[4]-mv[2])*v
        if u<1: s["walk"]=mv[6]*v; s["gait"]=mv[8]
        elif mv[7]: s["d"]=mv[7]
    return s
IM={}
def spr(k):
    if k not in IM:
        p=S/f"{k}.png"
        if not p.exists():
            base=k.rsplit("_",1)[0]+"_stand"
            if k==base or spr(base) is None: IM[k]=None; return None
            print("missing sprite",k); IM[k]=IM[base]; META[k]=META[base]; return IM[k]
        im=cv2.imread(str(p),-1).astype(np.float32); im[...,:3]*=im[...,3:]/255; IM[k]=im
    return IM[k]
EJ=D/"env.json"; ENV=json.load(open(EJ)) if EJ.exists() else []
def talk(who,t):
    for e in TL["ev"]:
        if e["k"]=="L" and KU.get(e["who"])==who and e["s"]-.1<=t<=e["e"]+.1: return e
def amp(t):
    i=int(t*30); return float(min(1,ENV[i]/5000)) if i<len(ENV) else 0.
def envelope():
    w=wave.open(str(D/"out/mix.wav")); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32).reshape(-1,2).mean(1); x=x[:len(x)//1600*1600].reshape(-1,1600)
    json.dump([int(v) for v in np.sqrt((x**2).mean(1))],open(EJ,"w"))
BACK={1:.70,2:.705,3:.795,4:.795,5:.795,6:.745,7:.70,8:.735}; CUR=[2]          # where each painted floor meets its wall
def proj(x,z): k=1-.27*z; return 960+x*830*k,H*(.885-(.885-BACK[CUR[0]])*z),k*UH
WF=[0,1,2,4,5,6]
def blit(fr,c,a,x,y):
    h,w=a.shape; x0,y0=max(0,x),max(0,y); x1,y1=min(W,x+w),min(H,y+h)
    if x1<=x0 or y1<=y0: return
    q=fr[y0:y1,x0:x1]; q*=1-a[y0-y:y1-y,x0-x:x1-x,None]
    if c is not None: q+=c[y0-y:y1-y,x0-x:x1-x]
def put(fr,im,m,fx,fy,k,d,br,tint,t,seed,sp,al=1.,shadow=True,still=False,lean=0.):
    h,w0=im.shape[:2]; Hh=int(h*k)+2; pad=26; Ww=int(w0*k)+pad*2
    yy=np.arange(Hh,dtype=np.float32)/k; up=np.clip(1-yy/h,0,1)                      # 1 at head, 0 at feet
    if still: dx=np.zeros(Hh,np.float32); dy=dx
    else:
        sw=np.sin(t*.63+seed*2.1)*3.2+np.sin(t*1.1+seed)*1.3; hd=np.clip((up-.72)/.16,0,1); hd=hd*hd*(3-2*hd)
        dx=sw*up**1.6+lean*h*up**1.4+hd*(np.sin(t*2.9+seed)*2.6+np.sin(t*5.3+seed)*1.2)*sp
        dy=np.sin(t*1.55+seed)*2.0*np.clip((up-.35)/.5,0,1)+hd*(sp*3.2*abs(np.sin(t*4.1+seed)))
    gx=(np.arange(Ww,dtype=np.float32)-pad)/k; axs=pad+m["ax"]*k
    if d<0: gx=gx[::-1]; axs=Ww-1-axs
    mx=np.float32(gx[None,:]-dx[:,None]); my=np.float32(np.repeat((yy+dy)[:,None],Ww,1))
    s=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    x0,y0=int(round(fx-axs)),int(round(fy-Hh+2))
    if shadow:
        sh=cv2.resize(s[...,3],(Ww,max(4,int(Hh*.16))))[::-1]; sh=cv2.GaussianBlur(cv2.copyMakeBorder(sh,8,8,12,12,cv2.BORDER_CONSTANT,value=0),(0,0),4)/255*.5*al
        blit(fr,None,sh,x0-12,int(fy)-12)
        bw=int(150*k/UH)+20; bl=np.zeros((34,bw),np.float32); cv2.ellipse(bl,(bw//2,17),(int(60*k/UH),8),0,0,360,1,-1,cv2.LINE_AA); blit(fr,None,cv2.GaussianBlur(bl,(0,0),5)*.55*al,int(fx)-bw//2,int(fy)-17)
    blit(fr,s[...,:3]*(np.float32(tint)*br*al),s[...,3]/255*al,x0,y0)
SETN={1:"set_bare",2:"set_topzawa",3:"set_prison",4:"set_prison",5:"set_prison",6:"set_prison_dawn",7:"set_bare",8:"set_door"}
TINT={1:(.80,.93,1.08),2:(.74,.92,1.12),3:(.92,.99,1.04),4:(.90,1.,1.07),5:(.92,1.,1.05),6:(1.10,1.,.90),7:(.84,.95,1.07),8:(.7,.9,1.1)}
def setim(n):
    k="SET"+n
    if k not in IM:
        p=D/"stage/raw"/f"{n}.png"; p=p if p.exists() else D/"stage/raw/set_door.png"; IM[k]=cv2.resize(cv2.imread(str(p)),(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32)
    return IM[k]
DU=np.random.default_rng(2).uniform(0,1,(60,6))
yyg,xxg=np.mgrid[0:H//4,0:W//4].astype(np.float32)*4
DT=T(DOOR); SU=(T(SUN[0]),T(SUN[1])); FOC=[960.,.4]; LAST=[None]
def focus(t):
    e=[e for e in TL["ev"] if e["k"]=="L" and e["s"]-.5<=t]; w_=KU.get(e[-1]["who"]) if e else None
    if w_ in A:
        s=state(A[w_],t)
        if s["on"]: return proj(s["x"],s["z"])[0],1.
    return 960.,.35
def warm(t):             # so every render chunk starts with the same light as the chunk before it
    g=1-np.exp(-2.2/FPS); n=scene(t); n0=max(round((t-12)*FPS),round((SC[n] if n<8 else DT)*FPS)); FOC[:]=[960.,.35]
    for i in range(n0,round(t*FPS)):
        CUR[0]=n; x,s=focus(i/FPS); FOC[0]+=(x-FOC[0])*g; FOC[1]+=(s-FOC[1])*g
def scene(t): return 8 if t>=DT else max([1]+[k for k in range(1,8) if SC[k]<=t])
def level(t,n):
    if n==8: return float(ss((t-DT-1.2)/3)*ss((TL["body_end"]-.3-t)/4.5))
    return float(ss((t-SC[n]-2.6)/1.8)*ss(((DT if n==7 else SC[n+1])-.1-t)/1.3))
import fx as FX
def frame(t):
    n=scene(t); lv=level(t,n); CUR[0]=n
    if lv<=.001: fr=setim(SETN[n])*.035
    else:
        fx,fs=focus(t)
        if LAST[0] is None or abs(t-LAST[0])>.2: FOC[:]=[fx,fs]
        if LAST[0] is None or abs(t-LAST[0])>.2: warm(t)
        fx,fs=focus(t); g=1-np.exp(-2.2/FPS); FOC[0]+=(fx-FOC[0])*g; FOC[1]+=(fs-FOC[1])*g; F=FOC[1]
        sun=float(ss((t-SU[0])/4)*ss((SU[1]-t)/.5)) if n==5 else 0.; soft=float(ss((t-SU[1])/.5)) if n==5 else 0.
        beam=np.exp(-((xxg-FOC[0])/(250+yyg*.12))**2)*np.clip(yyg/H*1.2,0,1); L=np.float32(.66+.12*(1-F)+.50*F*beam+.28*sun-.16*soft)
        fr=setim(SETN[n])*cv2.resize(L,(W,H))[...,None]*(1+.012*np.sin(t*3.1)+.008*np.sin(t*7.7)); fr=fr.astype(np.float32)
        FX.back(fr,t,n,T)
        acts=[(s["z"],a,s) for a,s in ((a,state(a,t)) for a in A.values()) if s["on"]]
        for z,a,s in sorted(acts,key=lambda q:-q[0]):
            x,y,k=proj(s["x"],s["z"]); e=talk(a.n,t); sp=amp(t) if e else 0.; seed=sum(map(ord,a.n))%17; ext=a.n.startswith("ext")
            br=(.80+.12*(1-F)+.29*float(np.exp(-((x-FOC[0])/330)**2))*F+.2*sun-.14*soft)*s["dim"]*(1.06 if e else 1); ti=TINT[n]
            key=f"{a.n}_{s['pose']}"
            if a.n.startswith("prop"):
                if spr(a.n) is not None: put(fr,spr(a.n),META[a.n],x,y,k,s["d"],br,ti,t,seed,0,still=True)
                continue
            bob=0.
            if s["walk"] is not None:
                if not s["gait"] and not ext:
                    h=META.get(f"{a.n}_w0",{"h":500})["h"]*k; key=f"{a.n}_w{WF[int(s['walk']/(h*.86)*6)%6]}"
                    if spr(key) is not None: put(fr,spr(key),META[key],x,y,k,s["d"],br,ti,t,seed,0,still=True)
                    continue
                bob=abs(np.sin(s["walk"]/34))*5
            if spr(key) is None: continue
            q=(t-s["tp"])/.15; lean=.012*np.sin(min(1,q/2)*np.pi) if 0<=q<2 else 0.
            if q<1 and s["pp"]:
                k0=f"{a.n}_{s['pp']}"; v=float(ss(q)); spr(k0)
                put(fr,spr(k0),META[k0],x,y-bob,k,s["d"],br,ti,t,seed,0,al=min(1.,2*(1-v)),lean=lean); put(fr,spr(key),META[key],x,y-bob,k,s["d"],br,ti,t,seed,sp,al=min(1.,2*v),lean=lean,shadow=False)
            else: put(fr,spr(key),META[key],x,y-bob,k,s["d"],br,ti,t,seed,sp,lean=lean)
        FX.draw(fr,t,n,T,A,state,proj,SC)
        hz=np.zeros((H//4,W//4),np.float32)
        for q in DU: cv2.circle(hz,(int(((q[0]*W+t*(6+q[2]*16))%W)*2),int(((q[1]*.8+.02*np.sin(t*.5+q[3]*6))%.85*H)*2)),int((.5+q[4])*8),float(26*(.5+.5*np.sin(t*1.2+q[5]*6))),-1,cv2.LINE_AA,3)
        fr+=cv2.resize(cv2.GaussianBlur(hz,(0,0),.8),(W,H))[...,None]*np.float32([.6,.85,1.])*float(.4+L.mean())
        fr*=lv; fr+=setim(SETN[n])*.035*(1-lv)
    aud(fr,t,lv); LAST[0]=t; return np.clip(fr,0,255).astype(np.uint8)
def aud(fr,t,lv):
    if "AUD" not in IM:
        a=cv2.imread(str(S/"audience.png"),-1); top=np.where((a[...,3]>120).sum(1)>20)[0][0]; a=a[top:]; a=cv2.resize(a,(W+60,int(a.shape[0]*(W+60)/a.shape[1]*.92)),interpolation=cv2.INTER_AREA).astype(np.float32); a[...,:3]*=a[...,3:]/255; IM["AUD"]=a; IM["AG"]=np.mgrid[0:H-int(H*.862),0:W].astype(np.float32)
    y0=int(H*.862); v=H-y0; yy,xx=IM["AG"]; X=xx[0]; dx=2.2*np.sin(t*.31+X/240*1.7); dy=1.6*np.sin(t*.43+X/240*2.3)
    s=cv2.remap(IM["AUD"][:v],np.float32(xx+30+dx[None]*(1-yy/v)),np.float32(yy+dy[None]-2),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    q=fr[y0:]; q*=1-s[...,3:]/255; q+=s[...,:3]*(.05+lv*(.07+.22*np.clip(1-yy/150,0,1)))[...,None]
    FX.front(fr,t,T,lv)
def steps():
    o=[]
    for a in A.values():
        if a.n.startswith(("prop","ext")): continue
        pi=None
        for t in np.arange(0,TL["body_end"],1/24):
            s=state(a,t)
            if s["on"] and s["walk"] is not None:
                i=int(s["walk"]/(META.get(f"{a.n}_w0",{"h":500})["h"]*proj(s["x"],s["z"])[2]*.86)*2)
                if i!=pi: o.append([round(float(t),3),round(s["x"],2),a.n]); pi=i
            else: pi=None
    json.dump(sorted(o),open(D/"steps.json","w")); print(len(o),"footsteps")
def render(t0,t1,out,audio=True):
    cv2.setNumThreads(1)
    p=subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{H}","-r",str(FPS),"-i","-"]+(["-ss",str(t0),"-t",str(t1-t0),"-i","out/mix.wav"] if audio else [])+["-vf",f"setpts=PTS+{t0}/TB,ass=out/stage.ass:fontsdir=fonts,setpts=PTS-{t0}/TB"]+(["-c:a","aac","-b:a","224k"] if audio else [])+["-c:v","libx264","-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",out],stdin=subprocess.PIPE,cwd=D)
    for i in range(round(t0*FPS),round(t1*FPS)):
        t=i/FPS; p.stdin.write((frame(t) if t<TL["body_end"] else np.zeros((H,W,3),np.uint8)).tobytes())
        if i%240==0: print(round(t),flush=True)
    p.stdin.close(); p.wait(); print("done",p.returncode)
if __name__=="__main__":
    if sys.argv[1]=="still":
        o=[cv2.resize(frame(T(c) if not c[0].isdigit() else float(c)),(960,540)) for c in sys.argv[2:]]
        while len(o)%2: o.append(o[-1]*0)
        cv2.imwrite(str(D/"out/_still.jpg"),np.vstack([np.hstack(o[i:i+2]) for i in range(0,len(o),2)]))
    elif sys.argv[1]=="steps": steps()
    elif sys.argv[1]=="env": envelope()
    else: render(float(sys.argv[1]),float(sys.argv[2]),sys.argv[3],len(sys.argv)<5)
