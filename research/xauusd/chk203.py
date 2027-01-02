"""203巡目の照合(F018・W108): 案2を、case188.py・recent.py・mtf182.py を使わず、ティックの5分足と資料 M22 の式から1本ずつ組み直す。使い方: chk203.py bars / chk203.py same / chk203.py lit(出典どおりの違いを1つずつ)"""
import os,sys,glob,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
W=os.environ['XAU_WORK'].rstrip('/')+'/';BF=W+'chk203_bars.pkl'
def one(f):
    z=np.load(f);p=pd.Series((z['a'].astype(float)+z['b'])/2000,index=z['t'].astype('int64')//300000);g=p.groupby(level=0);return pd.DataFrame(dict(o=g.first(),h=g.max(),l=g.min(),c=g.last()))
def bars():
    F=sorted(f for f in glob.glob(W+'duka/npz/2*.npz') if '.tmp' not in f)
    with ProcessPoolExecutor(3) as P: x=pd.concat(P.map(one,F))
    x=x.groupby(level=0).agg(dict(o='first',h='max',l='min',c='last'));x.to_pickle(BF);print(len(x),pd.to_datetime(x.index[[0,-1]]*300000,unit='ms'))
class Ema:
    def __init__(s,n): s.a=2/(n+1);s.n=n;s.v=None;s.b=[]
    def up(s,x):                                                    # Pine の ta.ema: 最初の n 本の単純平均から始める
        if s.v is None:
            s.b.append(x)
            if len(s.b)==s.n: s.v=sum(s.b)/s.n
        else: s.v+=s.a*(x-s.v)
def run(opt=(),x=None,st=None):
    x=pd.read_pickle(BF) if x is None else x;k=x.index.values;q=pd.to_datetime(k*300000,unit='ms',utc=True).tz_convert('America/New_York');M=(q.hour*60+q.minute).values;DW=q.dayofweek.values;DD=q.strftime('%Y%m%d').values
    o,h,l,c=(x[i].values for i in'ohlc');n=len(k);z=np.load(W+'a203_1.npz');st=st or dict(zip((z['ms']//300000).tolist(),z['st'].tolist()))
    e15,e60,e21=Ema(36),Ema(55),Ema(21);cur15=cur60=None;ag=al=0.;side=0;Q=[];pend=None;ntr=0;last=-99;R=[];P=np.zeros(n,np.int8);skip=0;up1=dn1=None;sec=None;wait=False;key=None
    for i in range(n):
        m=M[i];force=m==1015
        if force: R+=[(q[0],q[3],i,2,q[1],q[2]) for q in Q];Q=[]
        if pend:
            if not st.get(int(k[i]),True) and not force: Q.append(pend+(i,))
            else: skip+=1
            pend=None
        keep=[]                                                     # Q: 持っている建玉(向き,損切り,利確,建てた足)。'two' の時だけ2つまで
        for q in Q:
            pos,sl,tp,ent=q;P[i]+=pos
            if (pos>0 and l[i]<=sl) or (pos<0 and h[i]>=sl): R.append((pos,ent,i,1,sl,tp))
            elif (pos>0 and h[i]>=tp) or (pos<0 and l[i]<=tp): R.append((pos,ent,i,3,sl,tp))
            else: keep.append(q)
        Q=keep
        if not Q and 'gap' in opt: last=-99
        # 上の足: 終わりが分かった時だけ更新
        b15,b60=k[i]//3,k[i]//12
        if cur15 and cur15[0]!=b15 and not cur15[2]: e15.up(cur15[1])
        if cur60 and cur60[0]!=b60 and not cur60[2]: e60.up(cur60[1])
        cur15=[b15,c[i],k[i]%3==2];cur60=[b60,c[i],k[i]%12==11]
        if cur15[2]: e15.up(c[i])
        if cur60[2]: e60.up(c[i])
        e21.up(c[i])
        if i: d=c[i]-c[i-1];g,f=max(d,0),max(-d,0);w=1/14 if i>14 else 1/i;ag+=w*(g-ag);al+=w*(f-al)
        if e15.v is None or e60.v is None or i<60: continue
        rsi=100-100/(1+ag/al) if al>0 else 100.;hw=(c[i] if 'band' in opt else e15.v)*.0035/2;U,D=e15.v+hw,e15.v-hw
        if c[i]>U and c[i-1]>U: side=1
        elif c[i]<D and c[i-1]<D: side=-1
        for a in(210,570,1200):
            if m==a and 'mid' in opt: ntr=0
        nk=(DD[i],sum(m>=a for a in(210,570,1200)))
        if 'mid' not in opt and nk!=key: ntr=0
        key=nk
        if len(Q)>=(2 if 'two' in opt else 1) or side==0 or DW[i]==4 or 1000<=m<=1140 or not D<=o[i]<=U: continue
        # 形(M22 の関数の順)
        C,O,C1,O1,H1,L1=c[i],o[i],c[i-1],o[i-1],h[i-1],l[i-1];body=abs(C-O);lo=.00098*C;hi=.0055*C;pr=lo*.6;eng=pin=0
        if lo<=body<=hi:
            if C>O and O<=C1+.25 and (C1<O1 or 0<C1-O1<=pr) and C>(O1 if C1<O1 else H1): eng=1
            if C<O and O>=C1-.25 and (C1>O1 or 0<O1-C1<=pr) and C<(O1 if C1>O1 else L1): eng=-1
        rg=H1-L1;b1=abs(C1-O1)
        if rg>0 and rg>=.7*lo and b1/rg<=.2 and not('doji' in opt and b1==0):
            uw,lw=H1-max(O1,C1),min(O1,C1)-L1;L_=max(uw,lw)
            if L_/rg>=.7 and (b1==0 or L_/b1>=3) and .7*lo<=body<=hi:
                if lw>uw and min(l[i-11:i-1])>L1 and C>O and C>H1: pin=1
                if lw<=uw and max(h[i-11:i-1])<H1 and C<O and C<L1: pin=-1
        for s in(1,-1):
            if side!=s or s not in(eng,pin) or (Q and Q[0][0]!=s): continue
            if s*(rsi-50)>20 or (pin!=s and s*(C-e21.v)<=0) or s*(C-e60.v)<=0: continue
            v=c[i-19:i+1];mu=v.mean();bw=4*v.std()/mu
            if bw<.002: continue
            y=[c[j]-((h[j-19:j+1].max()+l[j-19:j+1].min())/2+c[j-19:j+1].mean())/2 for j in range(i-19,i+1)];lr=np.polyval(np.polyfit(np.arange(20),y,1),19)
            if s*lr>=0 or ntr>=2 or i-last<(5 if 'gap' in opt else 4): continue
            S=D-.5 if s>0 else U+.5;pend=(s,S,C+3*(C-S));ntr+=not Q;last=i
    T=pd.DataFrame(R,columns=['D','E','X','w','sl','tp']);T['ms']=k[T.E]*300000;T['mx']=k[T.X]*300000;return k,P,T,skip
if __name__=='__main__':
    if sys.argv[1]=='bars': bars();sys.exit()
    z=np.load(W+'a203_1.npz');ref=pd.Series(np.sign(z['w']),index=z['ms']//300000)
    if sys.argv[1]=='same':
        k,P,T,sk=run();T.to_pickle(W+'chk203_tr.pkl');mine=pd.Series(P,index=k).reindex(ref.index)
        f=lambda s:s[s.ne(s.shift())&(s!=0)];lo=pd.Timestamp('2023-01-31').value//300000000000;a,b=mine[mine.index>=lo],ref[ref.index>=lo];A,B=f(a),f(b)
        print('足の無い所',int(mine.isna().sum()),'取引 照合側・元',len(A),len(B),'入りと向きが一致',len(set(zip(A.index,A))&set(zip(B.index,B))),'持ち高の違う足',int((a!=b).sum()),'/',int((b!=0).sum()),'停止で見送り',sk)
        for t in a.index[(a!=b).values][:400:20]: print(pd.to_datetime(t*300000,unit='ms'),a[t],b[t])
