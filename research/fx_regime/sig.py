"""Stage 1: every entry idea we own, as (bar, pair, side). part 0-2 = technical methods, part 3 = all earlier books, part 4 = views."""
import sys;from r3 import *
@njit(cache=True)
def gapk(q,p,d,gap):
    last=np.full((28,2),-10**9);k=np.zeros(len(q),np.bool_)
    for i in range(len(q)):
        z=int(d[i]>0)
        if q[i]-last[p[i],z]>=gap:k[i]=True;last[p[i],z]=q[i]
    return k
def clean(q,p,d):
    q,p,d=np.asarray(q,int),np.asarray(p,int),np.asarray(d,int);g=(q>1400)&(q<N-5)&(costA[p]<.12)&(d!=0);g&=~np.isnan(AT5[np.clip(q,0,N-1),p]);q,p,d=q[g],p[g],d[g];o=np.argsort(q,kind='stable');q,p,d=q[o],p[o],d[o];k=gapk(q,p,d,272);return q[k].astype(np.int32),p[k].astype(np.int8),d[k].astype(np.int8)
if __name__=='__main__':
    part=int(sys.argv[1]);O=[]
    if part<3:
        for n,(f,fn,tf) in list(REG.items())[part::3]:
            t=next((x for x in 'bca' if x in tf),'b')
            try:x=clean(*ev(n,t))
            except Exception as e:print('FAILED',n,repr(e)[:80]);continue
            O.append((n,'T:'+f)+x)
    elif part==3:
        import r1,r6,r7
        for b in bigpool()+r1.B+r6.B0+r6.B+r7.B:O.append((b.name,'B')+clean(b.q+b.late,b.p,b.d))
    else:
        V={}
        for n in HY['fundamental']:
            s=np.nan_to_num(vs(n));z=(s-s.mean(1,keepdims=True))/(s.std(1,keepdims=True)+1e-12);F=np.full((ND,8),np.nan);F[np.asarray(c.g)]=z;V[n]=(HY['fundamental'][n].get('frame','?'),pd.DataFrame(F).ffill().fillna(0).to_numpy())
        O=V
    pd.to_pickle(O,f'{S}/sig{part}.pkl');print(part,len(O),'median signals',np.median([len(x[2]) for x in O]) if part<4 else list(O.items())[0][1][0])
