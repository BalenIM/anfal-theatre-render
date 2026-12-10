import cv2,numpy as np
def ss(u): v=min(1.,max(0.,u)); return v*v*(3-2*v)
def stream(fr,x,y0,y1,t,col,n=26):
    for i in range(n):
        u=((t*2.1+i/n)%1); y=y0+(y1-y0)*u*u; xx=x+np.sin(i*7.3)*2.5; cv2.line(fr,(int(xx),int(y)),(int(xx),int(y+9)),col,2,cv2.LINE_AA)
def draw(fr,t,n,T,A,state,proj,SC):
    H,W=fr.shape[:2]
    for c,d,col in(("s03l",4.2,(40.,80.,130.)),("s05c",4.0,(128.,132.,126.))):          # tea, then water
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
def front(fr,t,T,lv):
    """the knotted belt travels through the hands of the audience"""
    if t<T("s07p") or t>T("L116e+1.6") or lv<=0: return
    p=sum(ss((t-T(c))/2.6) for c in LINES)/len(LINES)
    X=np.linspace(690,690+1180*max(.03,p),int(220*max(.05,p))+4); Y=962+18*np.sin(X/118+.6)+6*np.sin(X/47+t*.8)+3*np.sin(t*1.3+X/200)
    v=np.linspace(0,1,14); X=np.r_[742-40*np.sin(v*1.5)*.6+(690-742+24)*v,X]; Y=np.r_[690+(Y[0]-690)*v,Y]
    pts=np.stack([X,Y],1); col=np.float32([112,160,196])*(.25+.75*lv); C=lambda f:tuple(float(c*f) for c in col)
    cv2.polylines(fr,[np.int32((pts+[0,5])*8)],False,C(.3),17,cv2.LINE_AA,3); cv2.polylines(fr,[np.int32(pts*8)],False,C(.8),13,cv2.LINE_AA,3); cv2.polylines(fr,[np.int32((pts-[0,3])*8)],False,C(1),4,cv2.LINE_AA,3)
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(pts,axis=0).T))]
    for s in np.arange(30,min(d[-1],270+1180*.82),58):
        x,y=np.interp(s,d,X),np.interp(s,d,Y); cv2.ellipse(fr,(int(x),int(y+2)),(13,14),20,0,360,C(.45),-1,cv2.LINE_AA); cv2.ellipse(fr,(int(x),int(y)),(11,12),20,0,360,C(.92),-1,cv2.LINE_AA); cv2.line(fr,(int(x-7),int(y-6)),(int(x+6),int(y+7)),C(.5),2,cv2.LINE_AA)
