"""T031 決済をエッジの寿命に合わせる(R36)。入り口・損切り・費用は free.py と同じ。変えるのは持ち高の終わりだけ。
A 元の決済: 「前日の高値」「当日の始値」などが、日が変わると翌日の値に入れ替わる
B 根拠の固定: 日で入れ替わる水準を、入った日の値(当日の高安・平均コストは入った日の最後の値)に固定して、決済と追従を判定する
C B+前提の消失: 入り口の「終値が水準の上(下)」という条件が全部逆になった足で降りる(水準は固定した値)
D B+参加者の退場: 時間帯を条件に入れた仮説は、入った日が終わった後、20本平均の逆側で終えた足で降りる
どの形も時刻だけでは降りない。XAU_TF=60 は4〜9巡目、15 は1〜3巡目。"""
from free import *
import re
DAY='h5 l5 h3 l3 m5 m10 do pc ph pl po ppl pph p2h pvw wo pwh pwl pwc ah al lh ll nh nl dh20 dl20 d20 vvah vval vpoc vp2 vthin nku nkd w5p w5h w5l w2h w2l w3m fp fp1 fa fa2 sha shl vah2 val2 bxm bxl bxh zl1 zh1 zl2 zh2 bgl bgh yuB yuS yoB yoS cm5 pdm mo ep eh el ec eo r50 r10 dH dL dmd vw mdv avt avp ave pv pr1 ps1 dh dl'.split()
K=12
@njit(cache=True)
def siml(o,h,l,c,bar,i0,dy,sig,mode,opx,sd,trl,ex,sgn,dm,nd,no):
    T=[];free=0;n=len(o);D=np.zeros(nd);KK=len(ex)-1
    for q in range(len(sig)):
        b=sig[q]
        if b+1>=len(i0): break
        i=i0[b+1]
        if i<free or i>=n: continue
        st=sd[b]
        if mode==0: j=i;px=o[i]
        else:
            lim=opx[b];j=-1;px=0.
            for k in range(i,min(n-1,i+59)+1):
                if no[k]: continue
                if mode==1 and ((sgn>0 and l[k]+.3<=lim) or (sgn<0 and h[k]>=lim)): j=k;px=min(o[k]+.3,lim)-.3 if sgn>0 else max(o[k],lim);break
                if mode==2 and ((sgn>0 and h[k]+.3>=lim) or (sgn<0 and l[k]<=lim)): j=k;px=max(o[k]+.3,lim)-.3 if sgn>0 else min(o[k],lim);break
            if j<0: continue
        e=px+(.35 if sgn>0 else -.05);R=sgn*(e-st)
        if not (st==st) or (sgn>0 and st>=px) or (sgn<0 and st<=px+.3): continue
        s0=st;why=0;k=j;x=0.;mk=e
        while True:
            if k>=n: k=n-1;x=c[k]+(-.05 if sgn>0 else .35);why=5;break
            if k>j and bar[k]!=bar[k-1]:
                g=bar[k]-1;a=min(KK,dy[g]-dy[b])
                if g>b and ex[a,g]>0: x=o[k]+(-.05 if sgn>0 else .35);why=2 if ex[a,g]==1 else 3;break
                t=trl[a,g]
                if g>b and t==t:
                    if sgn>0 and t>st: st=t
                    if sgn<0 and t+.3<st: st=t+.3
            if sgn>0 and l[k]<=st: x=(min(o[k],st) if k>j else st)-.05;why=1 if st==s0 else 4;break
            if sgn<0 and h[k]+.3>=st: x=(max(o[k]+.3,st) if k>j else st)+.05;why=1 if st==s0 else 4;break
            if k+1<n and dm[k+1]!=dm[k]:
                m=c[k] if sgn>0 else c[k]+.3
                if dm[k]>=0: D[dm[k]]+=sgn*(m-mk)/R
                mk=m
            k+=1
        if dm[k]>=0: D[dm[k]]+=sgn*(x-mk)/R
        T.append((b,j,k,sgn*(x-e),R,why));free=k+1
    return T,D
def split(e):
    """一番外側の & で分ける"""
    d=0;u=[];s=''
    for ch in e:
        d+=(ch in'([')-(ch in')]')
        if ch=='&' and d==0: u.append(s);s=''
        else: s+=ch
    return u+[s]
TIME=re.compile(r'\b(m|ln|ny|cn|jt)\s*(>=|<=|>|<)')
class Life:
    def __init__(s,M):
        s.M=M;d=pd.factorize(pd.DatetimeIndex(M.b.F['day']))[0];s.dy=d.astype(np.int64);last=np.r_[np.flatnonzero(np.diff(d)),len(d)-1];s.G=[M.G]
        for k in range(1,K+1):
            g=dict(M.G);i=last[np.maximum(d-k,0)]
            for v in DAY:
                if v in g and np.shape(g[v])==(M.n,): z=np.asarray(g[v],float)[i].copy();z[d<k]=np.nan;g[v]=z
            s.G.append(g)
    def e(s,x,k): return np.nan_to_num(np.asarray(np.broadcast_to(ev(x,s.G[k]),s.M.n),float))>0
    def uses(s,x): return any(v in DAY for v in re.findall(r'[A-Za-z_]\w*',x))
    def pre(s,x): return [q for q in(re.match(r'^\s*\(c([<>])=?(.+)\)\s*$',z) for z in split(x[4])) if q and (q[1]=='>')==(x[0]=='B') and not re.search(r'[<>|]',q[2])]
    def ex(s,x,form):
        ks=range(K+1);b=np.array([s.e(x[8],k if form!='A' else 0) for k in ks]).astype(np.int8)
        if form=='C' and s.pre(x):
            for k in ks: b[k]|=2*(np.all([(lambda y:(s.M.G['c']<y) if x[0]=='B' else (s.M.G['c']>y))(np.asarray(ev(q[2],s.G[k]),float)) for q in s.pre(x)],0))
        if form=='D' and TIME.search(x[4]):
            z=(s.M.G['c']<s.M.G['e20']) if x[0]=='B' else (s.M.G['c']>s.M.G['e20'])
            for k in range(1,K+1): b[k]|=2*z
        return np.where(b&1,1,np.where(b>0,3,0)).astype(np.int8)
    def one(s,x,form,delay=0):
        M=s.M;en=np.nan_to_num(M.f(x[4]))>0;en=en&~(np.nan_to_num(P(en))>0)&M.ok;sg=np.flatnonzero(en);md,px=(0,M.b.nan) if not x[5] else (1 if x[5][0]=='L' else 2,M.f(x[5][2:]))
        tr=np.array([np.asarray(np.broadcast_to(ev(x[7],s.G[k if form!='A' else 0]),M.n),float) for k in range(K+1)]) if x[7] else np.full((K+1,M.n),np.nan)
        T,D=siml(*M.raw,M.i0+delay,s.dy,sg,md,px,M.f(x[6]),tr,s.ex(x,form),1 if x[0]=='B' else -1,M.dm,len(M.ds),M.no);return np.array(T,float).reshape(-1,6),D
def load():
    if TF==60:
        with contextlib.redirect_stdout(io.StringIO()):
            import hunt;p=hunt.Parts();from logics4 import L4;from logics5 import L5;from logics6 import L6;from logics7 import L7;from logics8 import L8;from logics9 import L9
        return Free((p.b,p.G)),[(i,x) for i,l in zip(range(4,10),(L4,L5,L6,L7,L8,L9)) for x in l]
    return Free(),pool()
if __name__=='__main__':
    t0=time.time();M,H=load();L=Life(M);W=[];Ds={}
    for i,x in H:
        for f in 'ABCD':
            r,d=L.one(x,f)
            if f=='A':
                r0,d0,_=M.one(x);assert len(r)==len(r0) and np.allclose(d,d0),x[2]   # 元の計算と一致
            Ds[f,i,x[0],x[2]]=d;h=r[:,2]-r[:,1];n=len(r)
            W.append(dict(形=f,巡=i,売買=x[0],仮説=x[2],日水準=L.uses(x[8]+' '+x[7]),前提=len(L.pre(x)),時間帯=bool(TIME.search(x[4])),回数=n,計=d.sum(),保有平均分=h.mean() if n else np.nan,長い5pct分=np.percentile(h,95) if n else np.nan,日またぎ=(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]).mean()*100 if n else np.nan,打切=int((r[:,5]==5).sum()),K超=int((L.dy[np.minimum(M.b.A.F['bar'][r[:,2].astype(int)] if hasattr(M.b.A,'F') else M.raw[4][r[:,2].astype(int)],M.n-1)]-L.dy[r[:,0].astype(int)]>K).sum()) if n else 0))
    T=pd.DataFrame(W);T.round(3).to_csv(f'life{TF}_list.csv',index=False);pickle.dump((M.ds,Ds),open(S+f'life{TF}.pkl','wb'))
    print('足',TF,'仮説',len(H),round(time.time()-t0),'秒 元の計算と一致');print(T.groupby(['売買','形']).agg(回数=('回数','sum'),計=('計','sum'),黒字=('計',lambda v:(v>0).sum()),保有平均分=('保有平均分','mean'),長い5pct分=('長い5pct分','mean'),日またぎ=('日またぎ','mean'),打切=('打切','sum'),K超=('K超','sum')).round(1).to_string())
    P_=T.pivot_table(index=['巡','売買','仮説','日水準','前提','時間帯'],columns='形',values='計').reset_index()
    print('日で入れ替わる水準を決済に使う',int(P_.日水準.sum()));
    for a,q in P_[P_.日水準].groupby('売買'): print('B-A 該当だけ',a,len(q),round((q.B-q.A).sum(),1),'良化',int((q.B>q.A+1e-9).sum()),'悪化',int((q.B<q.A-1e-9).sum()))
    for f,c in(('C','前提'),('D','時間帯')):
        for a,q in P_[P_[c]>0].groupby('売買'): print(f,'-B 該当だけ',a,len(q),round((q[f]-q.B).sum(),1),'良化',int((q[f]>q.B+1e-9).sum()),'悪化',int((q[f]<q.B-1e-9).sum()))
    import why
    for sd in 'BS':
        for f in 'ABCD':
            s=why.norm_(pd.Series(sum(v for k,v in Ds.items() if k[0]==f and k[2]==sd),M.ds)).loc['2023-07-01':];b=why.brief(s);y=s.groupby(s.index.year).sum().round(2).to_dict();print(sd,f,'シャープ%.2f'%b['シャープ'],'マイナス月',b['マイナス月'],'隣',b['隣り合う'],why.gate(s)['候補'])
