"""Stage 4: the 15 chosen logics as real trades in one account with all lines. Also the same run with the judged month hidden from the choice, and on shifted-market controls."""
import sys,copy;from cand import *;from port7 import abc;from port12 import cut;import pick15 as K;from constitution import enforce_portfolio
MON=lv.mon[D0]
def shrunk(X,I,keep):
    "rank by what the idea, the permission and the way out do everywhere, not by one lucky cell"
    d=np.isin(MON,keep);Y=X[:,d];t=Y.mean(1)/(Y.std(1)+1e-9)*d.sum()**.5
    D=pd.DataFrame(I,columns='n f sg ex u c'.split());D['t']=t;D['b']=D.n+D.sg.astype(str);D['g']=D.u;s=np.zeros(len(D));r=t-t.mean()
    for c_,k in(('b',30),('g',200)):e=pd.Series(r).groupby(D[c_].to_numpy()).agg(['sum','size']);v=(e['sum']/(e['size']+k)).reindex(D[c_]).to_numpy();s+=v;r=r-v
    return s+.15*r
_r=K.rules
def rules2(X,mon,keep):o,sd=_r(X,mon,keep);o['shrunk']=shrunk(X,II,list(keep));return o,sd
K.rules=rules2
def books(sel,shift):
    B=[]
    for i in sel:
        n,f,sg,ex,u,c_=II[i];q,p,d=A[n,f];d=d*sg;g=gates(q,p,d,VW)[:,u];q2,ok,(st,mx,tr,ac)=runsig(q,p,d,ex,shift);g&=ok;B.append(Book(f"{n} | {'順' if sg>0 else '逆'} | {ex} | {VN[u-1] if u else '-'}",q2[g],p[g],d[g],stop=st,mx=mx,trail=tr,act=ac))
    return B
if __name__=='__main__':
    sh=int(sys.argv[1]);hows=sys.argv[2:];X,II=K.load(sh);A={(x[0],x[1]):x[2:] for x in sum([pd.read_pickle(f'{S}/sig{i}.pkl') for i in range(4)],[])};VV=pd.read_pickle(S+'/sig4.pkl');VN=list(VV);VW=[v[1] for v in VV.values()]
    ideas=len({x[:2] for x in II});enforce_portfolio(ideas,len(A),['idea','side','exit','permission','t','worst','steady','shrunk','complement'],True);out={}
    for how in hows:
        sel,sd=K.choose(X,II,MON,range(1,10),how);F=books(sel,sh);H=[]
        for m in range(1,10):
            s2,_=K.choose(X,II,MON,[k for k in range(1,10) if k!=m],how);H+=[cut(b,lv.mon[b.q]==m) for b in books(s2,sh)]
        H=[b for b in H if len(b.q)]
        for nm,Z in(('SEEN',F),('HIDDEN',H)):
            for rk in(.0015,.0025,.004):
                for tg in(0.,.043):out[how,nm,rk,tg]=abc(Z,[rk]*len(Z),[.021]*len(Z),target=tg,tag=f'{sh} {how} {nm} r{rk*100:.2f} tg{tg}')[0]
        out[how,'books']=[b.name for b in F]
    pd.to_pickle(out,f'{S}/a15_{sh}.pkl')
