"""Does the trapped-dip-buyer mechanism exist at other candle sizes? prior candle with wick+body, next candle first moves against it -> follow that move"""
from lv import *;import itertools
H1T=M.HT;JP=np.array(['JPY' in x for x in PAIRS]);rows=[];hrs=np.asarray(M.t.asi8//(3600*10**(6 if M.t.unit=='us' else 9)))
def blocks(B):
    if B=='W':return pd.factorize(wkid)[0]
    if B=='sess':s=np.where((LM<480)|(LM>=1260),0,np.where(NM<480,1,2));return np.cumsum(np.r_[0,np.diff(s)!=0])
    return pd.factorize(hrs//B)[0]
@njit(cache=True)
def go(o,h,l,c,at,st,en,z,depth,out):
    n=0
    for b in range(1,len(st)):
        for p in range(c.shape[1]):
            D=z[b-1,p]
            if D==0:continue
            O=o[st[b],p]
            for q in range(st[b],en[b]-1):
                y=l[q,p] if D>0 else h[q,p]
                if D*(y-O)<=-depth*at[q,p]:out[n,0]=q+1;out[n,1]=p;out[n,2]=-D;out[n,3]=b;n+=1;break
    return out[:n]
buf=np.zeros((300000,4))
for B in(2,4,6,8,12,'sess',24,'W'):
    k=blocks(B);s=np.flatnonzero(np.r_[True,np.diff(k)>0]);e=np.append(s[1:],N);H=np.maximum.reduceat(M.h,s);L=np.minimum.reduceat(M.l,s);O=M.o[s];C_=M.c[e-1];r=np.maximum(H-L,1e-9);up=(np.minimum(O,C_)-L)/r;dn=(H-np.maximum(O,C_))/r;b=C_-O;sz=np.nanmedian(r/AT5[s],1);typ=np.nanmedian(sz)
    for nm,z in(('wick+body',np.where((up>.4)&(b>0),1,np.where((dn>.4)&(b<0),-1,0))),('body no wick',np.where((up<.2)&(b>0),1,np.where((dn<.2)&(b<0),-1,0)))):
        for fr_ in(.2,.35,.5):
            x=go(M.o,M.h,M.l,M.c,AT5,s,e,z.astype(np.int64),fr_*typ,buf).copy();q=x[:,0].astype(int);kk=~bad[q];x=x[kk];q=q[kk];p=x[:,1].astype(int);hold=int(np.median(e-s))
            for st_ in(.5,1.):
                stp=st_*typ;y=out(q,p,x[:,2],stp,0.,min(hold,1440));g=~np.isnan(y);R=y[g]/(stp*AT5[q,p][g]);w=wkid[q][g];m=mon[q][g];pp=y[g]/M.pip[p[g]];J_=JP[p[g]];rows.append((B,nm,fr_,st_,len(R)/9,R.mean(),stat(R,w),R[m<=5].mean(),R[m>5].mean(),R[~J_].mean(),(y[g]+(M.sp+2*M.sl)[p[g]]).mean()/0.0001,pp[pp>0].mean(),pp[pp<=0].mean(),100*(pp>0).mean()))
r=pd.DataFrame(rows,columns='candle type dip stop n R t h1 h2 nonJ gross W L win'.split()).drop(columns='gross');pd.set_option('display.width',200);print(r[r.stop==.5].round(2).to_string(index=False))
