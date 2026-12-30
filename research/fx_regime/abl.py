"""One change at a time, averaged over a family of 12 base settings (not one tuned point). Paired difference by month."""
import itertools,sys;from port import *
J=np.array(['JPY' in p for p in PAIRS])
HS=dict(all=range(24),asia=range(0,9),noNY=range(0,14),NY=range(14,24))
def sig2(M,F,E,X,thr=1.8,cp=.5,disp=9.,rng=9.,hrs='all',size='more'):
    d=-np.sign(X)*(np.abs(X)>thr);d=np.where(F['chan_pos48']*d<-cp,d,0);d=np.where((np.nan_to_num(E['disp72'],nan=9.)<disp)|(disp>=9),d,0);d=np.where((np.nan_to_num(E['range120'],nan=9.)<rng)|(rng>=9),d,0)
    h=(np.asarray(M.HT.hour)+1)%24;d=np.where(np.isin(h,list(HS[hrs]))[:,None],d,0);d=np.nan_to_num(d);d[:24]=0;a=np.abs(X);return d,a,(np.clip(a/2.2,.5,1.6) if size=='more' else np.ones_like(a))
B0=dict(cp=.5,disp=9.,rng=9.,hrs='all',size='more');G0=dict(stop=.75,trail=1.5,step=.5,N=3,hold=72,fri=True,risk=.0063)
def go(M,F,E,X,thr,b,g,only=None):
    cf=[g['stop'],g['trail'],g['step'],g['N'],0,0,0,g['hold'],1.,12];return run(M,[sig2(M,F,E,X,thr,**b)],[cf],k=g['risk']*4.76,rmax=g['risk'],fri=g['fri'],only=only)
FAM=[(t,c,s) for t in(1.4,1.6,1.8,2.0) for c in(.3,.5,.7) for s in(.75,)]
ARMS=[('base',{},{})]+[(f'deeper entry +{x}',{'dcp':x},{}) for x in(.4,.7)]+[(f'market calm disp<{x}',{'disp':x},{}) for x in(1.1,.85,.7)]+[(f'5d range<{x}',{'rng':x},{}) for x in(1.1,.85)]+[(f'entry hours {x}',{'hrs':x},{}) for x in('asia','noNY','NY')]+[('single unit',{},{'N':1}),('hold 120h',{},{'hold':120}),('hold 240h, over weekend',{},{'hold':240,'fri':False}),('over weekend',{},{'fri':False}),('stop 1.25',{},{'stop':1.25,'trail':2.}),('stop 2.0',{},{'stop':2.,'trail':3.}),('no trail',{},{'trail':0.}),('risk .35%',{},{'risk':.0035}),('risk 1.0%',{},{'risk':.01})]
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    C_=None
    def one(a):
        global C_
        if C_ is None:C_=ctx()
        n,b,g=ARMS[a];b=dict(b);dc=b.pop('dcp',0);o=[]
        for only in(None,~J,J):
            R=[];P=[]
            for t,c,s in FAM:m,l=go(*C_,t,{**B0,'cp':c+dc,**b},{**G0,**g},only);R.append(m.ret.to_numpy());x=l[:,4]/C_[0].pip[(l[:,2]%28).astype(int)];P.append((x[x>0].mean() if (x>0).any() else 0,x[x<=0].mean() if (x<=0).any() else 0,(x>0).mean()*100,len(x)/9))
            o.append((np.mean(R,0),np.mean(P,0)))
        return n,o
    with ProcessPoolExecutor(4) as e:Z=list(e.map(one,range(len(ARMS))))
    b=Z[0][1]
    for n,o in Z:
        r,p=o[0];d=r-b[0][0];q=[r[i:i+3].mean()*100 for i in(0,3,6)];print(f'{n:26s} all {100*r.mean():+.2f}% (d {100*d.mean():+.2f}, better {int((d>1e-6).sum())}/9) Q {q[0]:+.1f}/{q[1]:+.1f}/{q[2]:+.1f} | nonJPY {100*o[1][0].mean():+.2f}% pips {o[1][1][0]:+.0f}/{o[1][1][1]:+.0f} | JPY {100*o[2][0].mean():+.2f}% | pips {p[0]:+.0f}/{p[1]:+.0f} win {p[2]:.0f} n {p[3]:.0f}')
