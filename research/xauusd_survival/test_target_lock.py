# target lock: rising market, long from 100.35; month target +1% must be locked, later trade ignored
import import numpy as np,logic_v2 as V
o=np.array([100,101,103,106,110,90,90,90.]);h=o+.1;l=o-.1;d=np.zeros(8,int)
T=np.full((1,3,6),1e18);T[0,0]=(0,5,1,-10.45,5.,100.35);T[0,1]=(6,7,1,-1.,5.,90.35)
S,_,n,_=V.account(h,l,d,d,T,1,.1,.05,.035,.93,1.15,1e7,0,8,.021,1e7,0.,1.007e7,o)
lots=np.floor(.1*7e5/(5*15000)*100)/100
exp=1e7+lots*15000*(106-100.35-.05);assert lots==.93 and n==1 and abs(S[0,1]-exp)<1,(S,exp,n);print('target-lock test ok',S[0,1])
