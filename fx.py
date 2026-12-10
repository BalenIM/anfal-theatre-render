import cv2,numpy as np
def ss(u): v=min(1.,max(0.,u)); return v*v*(3-2*v)
def stream(fr,x,y0,y1,t,col,n=26):
    for i in range(n):
        u=((t*2.1+i/n)%1); y=y0+(y1-y0)*u*u; xx=x+np.sin(i*7.3)*2.5; cv2.line(fr,(int(xx),int(y)),(int(xx),int(y+9)),col,2,cv2.LINE_AA)
def draw(fr,t,n,T,A,state,proj,SC):
    H,W=fr.shape[:2]
    for c,d,col in(("s03l",4.2,(40.,80.,130.)),("s05c",4.0,(104.,122.,130.))):          # tea, then water
        a=T(c)
        if a+.4<t<a+d+5:
            s=state(A["hajjaj"],a+1); x,y,k=proj(s["x"],s["z"]); hx=x+s["d"]*k*22; w=ss((t-a-.4)/3)*(1-ss((t-a-d)/5))
            o=fr[int(y)-20:int(y)+22,int(hx)-70:int(hx)+70]; m=np.zeros(o.shape[:2],np.float32); cv2.ellipse(m,(70,20),(max(1,int(52*w)),max(1,int(11*w))),0,0,360,1,-1,cv2.LINE_AA); o*=1-.5*cv2.GaussianBlur(m,(0,0),2)[...,None]
            if t<a+d-.6: stream(fr,hx,y-k*300,y,t,col)
def back(fr,t,n,T):
    H,W=fr.shape[:2]
    if n==1:                                                                              # truck headlights
        w=ss((t-T("s01l"))/3)*(1-.55*ss((t-T("s01m")-.5)/1.5))
        if w>0:
            yy,xx=np.mgrid[0:H//4,0:W//4].astype(np.float32)*4; g=0
            for cx in(1180-120*w,1330-120*w): g=g+np.exp(-((xx-cx)**2+(yy-560)**2)/(2*(34+62*w)**2))
            fr+=cv2.resize(np.float32(g*w*(110+9*np.sin(t*31))),(W,H))[...,None]*np.float32([.45,.8,1.])
LINES=("L110","L111","L112","L113","L114","L115")
from pathlib import Path
_B=[None]
def front(fr,t,T,lv):
    """the knotted belt travels through the hands of the audience; the last stretch has no knots"""
    if t<T("s07p") or t>T("L116e+1.6") or lv<=0: return
    if _B[0] is None:
        b=cv2.imread(str(Path(__file__).parent/"stage/spr/belt.png"),-1).astype(np.float32); b[...,:3]*=b[...,3:]/255; _B[0]=b
    b=_B[0]; H,W=fr.shape[:2]; p=sum(ss((t-T(c))/2.6) for c in LINES)/len(LINES); S=.46; x0=712; L=1150*max(.04,p)
    x=np.arange(x0,int(x0+L),dtype=np.float32); Y=963+15*np.sin(x/124+.4)+6*np.sin(x/51+t*.8)+3*np.sin(t*1.3+x/200)-26*np.exp(-(x-x0)/40)
    dy=np.gradient(Y) if len(x)>2 else Y*0; ds=np.sqrt(1+dy*dy); arc=np.cumsum(ds)/S; end=1150*.80/S
    u=np.where(arc<end,20+np.mod(arc,1940),170+55+50*np.sin((arc-end)/60)); y0=890; hh=130
    yy=np.arange(hh,dtype=np.float32)[:,None]+y0; v=(yy-Y[None])/ds[None]/S+b.shape[0]/2
    def lay(off): return cv2.remap(b,np.float32(np.repeat(u[None],hh,0)),np.float32(v-off),cv2.INTER_AREA if False else cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    q=fr[y0:y0+hh,x0:x0+len(x)]; sh=cv2.GaussianBlur(lay(16)[...,3],(0,0),4)/255*.6; q*=1-sh[...,None]
    s=lay(0); q*=1-s[...,3:]/255; q+=s[...,:3]*np.float32([.72,.80,.88])*(.2+.72*lv)
