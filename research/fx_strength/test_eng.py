import numpy as np,eng
P=28
def run(path,Sd,cfg,k=.02,h=None,l=None,H=None,**kw):
    T=len(path);o=np.full((T,P),1.);o[:,0]=path;hh=o.copy();ll=o.copy();cc=o.copy()
    cc[:-1]=o[1:];hh=np.maximum(o,cc);ll=np.minimum(o,cc)
    if h:hh[h[0],0]=h[1]
    if l:ll[l[0],0]=l[1]
    hb=np.full(T,-1);hb[12::12]=np.arange(len(hb[12::12]));nH=T//12+1;S=np.zeros((1,nH,P));S[0,:,0]=Sd if np.isscalar(Sd) else np.resize(Sd,nH);sc=np.abs(S);log=np.zeros((500,8))
    a=dict(cap=.021,ccap=1.,dl=.035,fl=.93);a.update(kw);z=np.zeros(T)
    r=eng.sim(o,hh,ll,cc,hb,z.astype(np.int64),z.astype(np.int64),z.astype(np.int64),z>1,z>1,np.full(P,.0002),np.full(P,.00001),np.zeros((2,P)),np.full(P,-1),S,sc,np.full((nH,P),.01),np.array([cfg],float),0,T,1e7,1e7,k,.0105,a['cap'],a['ccap'],a['dl'],a['fl'],1.15,np.zeros(P,np.int64),np.ones(P,np.int64),np.ones((T,P),bool),log,np.zeros(T));return r,log[:r[5]]
#cfg: stop,trail,step,Nmax,tp,frac,exitmode,beadd,weight,cool
C=[1,0,.5,1,0,0,1,0,1,0]
flat=np.full(60,1.)
r,g=run(flat,1,C);assert len(g)==1 and abs(g[0,4]+.00022)<1e-9 and g[0,0]==12          # round trip on a flat price = spread + 2 slips
r,g=run(flat,-1,C);assert abs(g[0,4]+.00022)<1e-9
p=flat.copy();p[20:]=.98;r,g=run(p,1,C);assert abs(g[0,4]-(1.00021-.01-.00001-1.00021))<1e-9 or g[0,4]<-.0099  # stop (gap inside bar)
assert abs(g[0,5]-1.4e4/(.01*1e5))<.02                                                                    # size = k*(equity-930万)/stop
r,g=run(flat,1,[1,0,.5,1,.5,1,1,0,1,99],h=(20,1.0060));assert abs(g[0,4]-.005)<1e-9,g                    # limit target, no slippage
r,g=run(flat,1,[1,0,.5,1,.5,.5,1,0,1,99],h=(20,1.0060));assert abs(g[0,4]-(.0025-.00011))<2e-5,g        # half taken, half closed flat
r,g=run(flat,1,[1,0,.5,1,.5,1,1,0,1,99],h=(20,1.0060),l=(20,.98));assert g[0,4]<-.0099                   # both touched -> stop first
p=np.linspace(1,1.05,120);r,g=run(p,1,[1,1,.5,4,0,0,1,0,1,0]);assert len(g)==4 and r[3]<=210001          # pyramid up to 4, open risk capped
r,g=run(flat,1,C,cap=.001);assert abs(g[0,5]*.01*1e5-1e4)<1100                                          # cap binds
r,g=run(flat,[1,1,0,0,0],C);assert g[0,1]==36,g                                                          # exit when the signal ends, next open
print('engine tests ok')
