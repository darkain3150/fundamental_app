"""185巡目: 資料の図のエントリー箇所から起こした順張り(A 旗・三角の抜け→線への戻り、B 押し目の二番底・右肩、C ネック抜け→押し、D 旗・三角を抜けた足の更新)。決めごとは ../TICK_RESULTS.md
使い方: jun185.py fig(図と同じ場所で合図が出るか) / count(数と成立割合だけ) / look(先読みの点検) / なし(成績)"""
import sys,numpy as np,pandas as pd
from numba import njit
ARG=[a for a in sys.argv[1:]];sys.argv=sys.argv[:1]
import mtf182 as m,engine
@njit(cache=True)
def shapes(o,h,l,c,A,W):
    """足の表だけを見る(k本目の終値まで)。戻り: (k, 形 0=A 1=B 2=C 3=D 抜けた足, 損切りの安値, 実体の安値, 1つ目の利確, 2つ目の利確, 支えの値段)"""
    n=len(c);out=[];sh=np.zeros(n,np.bool_);sl=np.zeros(n,np.bool_)
    for i in range(2,n-2):                                       # 左右2本の折り返し。使うのは2本後から
        sh[i]=h[i]>=max(h[i-1],h[i-2]) and h[i]>max(h[i+1],h[i+2]);sl[i]=l[i]<=min(l[i-1],l[i-2]) and l[i]<min(l[i+1],l[i+2])
    fk=-1;fp=0;fs=0.;flo=0.;fP=0.;ck=-1;cM=0.;c1=0;c2=0;lastB=-1;usedB=-1;lastb=-1;pa=False;pc=False
    for k in range(140,n):
        a=A[k]
        if not a>0: continue
        # --- A: 一番高い足 p の後、8〜100本の休み。上の線 = p と、その後の戻り高値を全部おさえる線
        p=k-100+int(np.argmax(h[k-100:k+1]))
        if k-p>=8 and p>=40:
            lo=l[p-40:p+1].min();P=h[p]-lo;cl=l[p+1:k+1].min()
            if P>=5*a and h[p]-cl<=.8*P and h[p]-cl>=1.5*a:
                s=-1e18;cnt=0;lq=-1
                for q in range(p+3,k-1):
                    if sh[q]:
                        cnt+=1;lq=q;s=max(s,(h[q]-h[p])/(q-p))
                if cnt>=2 and lq>lastb and s<0 and c[k]>h[p]+s*(k-p) and c[k-1]<=h[p]+s*(k-1-p):
                    fk,fp,fs,flo,fP=k,p,s,cl,P;lastb=k;pa=False;z=k-2
                    while z>p and not sl[z]: z-=1
                    S=l[z:k+1].min();B=min(o[z],c[z])
                    for t in range(z,k+1): B=min(B,min(o[t],c[t]))
                    out.append((k,3,S,B,h[p],cl+P,h[p]+s*(k-p)))
        if fk>=0 and k>fk:
            L=h[fp]+fs*(k-fp)
            pa=pa or c[k]<c[k-1]                                 # 抜けた後に一度押したか
            if k-fk>W or c[k]<L-.5*a: fk=-1
            elif pa and min(l[k],l[k-1])<=L+.5*a and c[k]>o[k] and c[k]>L:
                z=fk                                             # 損切り: 抜ける前の最後の押し安値
                while z>fp and not(sl[z] and z+2<=k): z-=1
                S=l[z:k+1].min();B=min(o[z],c[z])
                for t in range(z,k+1): B=min(B,min(o[t],c[t]))
                H=h[fp]-flo;out.append((k,0,S,B,c[k]+min(H,2*(h[fp]-c[k]) if h[fp]>c[k] else H),flo+fP,L));fk=-1
        # --- B: 一番底 i1 → 戻り高値 M → 二番底(一番底を割らず、半分より下)。最後の折り返しの高値から数える
        q=k-2
        while q>k-60 and not sh[q]: q-=1
        if q>k-60 and q-40>0:
            ph=q-40+int(np.argmax(h[q-40:q]));i1=ph+int(np.argmin(l[ph:q]));M=h[q];l1=l[i1]
            j=q+1+int(np.argmin(l[q+1:k+1]));l2=l[j]
            if h[ph]>M and q-i1>=3 and M-l1>=2*a and l2>=l1 and l2<=l1+.5*(M-l1) and j>=k-2 and k-i1>=8 and c[k]>o[k] and c[k]<M and i1!=usedB:
                out.append((k,1,l1,min(o[i1],c[i1]),M,M+(M-l1),l2));usedB=i1
            if h[ph]>M and q-i1>=3 and M-l1>=2*a and l2>=l1 and l2<=l1+.5*(M-l1) and c[k]>M and c[k-1]<=M and i1!=lastB:
                ck=k;cM=M;c1=i1;c2=j;lastB=i1;pc=False
        # --- C: ネックを終値で抜けた後、ネックへの押し
        if ck>=0 and k>ck:
            pc=pc or c[k]<c[k-1]
            if k-ck>W or c[k]<cM-.5*a: ck=-1
            elif pc and min(l[k],l[k-1])<=cM+.5*a and c[k]>o[k] and c[k]>cM:
                Hc=cM-l[c1];out.append((k,2,l[c2],min(o[c2],c[c2]),cM+Hc,l[k]+(h[ck:k+1].max()-l[c1]),cM));ck=-1
    return out
def table(T,W=12):
    A=(T.h-T.l).rolling(50).mean().shift().values;r=shapes(*(T[x].values.astype(float) for x in'ohlc'),A,W);return pd.DataFrame(r,columns=['k','形','S','B','X1','X2','L']).astype({'k':int,'形':int})
def strong(T):
    """足の確定の強さ: 陽線で、①直前2本の実体より上で確定 ②前の陰線を包む ③下髭が実体の2倍以上で値幅の半分以上、のどれか"""
    o,h,l,c=(T[x] for x in'ohlc');b=c-o;top=np.maximum(o,c);lw=np.minimum(o,c)-l;s1=c>np.maximum(top.shift(1),top.shift(2));s2=(b.shift(1)<0)&(c>=o.shift(1));s3=(lw>=2*b.abs())&(lw>=.5*(h-l));return ((b>0)&(s1|s2|s3)).values
COND=['環境','地合い','線','確定','色']
def signals(d,sg,mid):
    F=m.feat(d,sg);e=F['d'];n=len(e);T,_=m.tf(e,mid);D,_=m.tf(e,1440 if mid==60 else 240);Q=table(T);k5=T.k.values;st=strong(T);N=e.N.values;c=e.c.values;stop=d.st.values.astype(bool);K,a,b=F['L'];O=[]
    u=pd.DatetimeIndex(pd.to_datetime(d.ms.values,unit='ms',utc=True)).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('7h');mn=u.values.astype('datetime64[m]').astype('int64');op=lambda q:pd.Series(e.o.values).groupby(mn//q).transform('first').values;dO,hO=op(1440),op(240)
    ds_=m.swings(D);dd=[m.asof(x[1],x[2],n,z) for x in ds_ for z in(0,1)];env=(dd[0]>dd[1])&(dd[2]>dd[3])&(e.c.values>=dd[2])  # 高値も安値も切り上げ、最後の安値を割っていない
    for r in Q.itertuples(index=False):
        i=k5[r.k]
        if i+1>=n or stop[i] or stop[i+1] or not N[i]>0: continue
        x=c[i];S=r.S-.02*N[i];ds=x-S;d2=r.X2-x;d1=r.X1-x;sup=min(r.L,T.l.values[r.k]) if r.形!=1 else r.L
        if d2<=0: d2=0.
        if not 0<d1<d2: d1=d2/2
        O.append((i,r.形,ds,x-max(r.B,S),d1,d2,int(env[i]),int(F['c3'][i]),int(m.near(i,sup,.05*N[i],K,a,b,17280)>=2),int(st[r.k]),int(x>dO[i] and x>hO[i]),int(.05*N[i]<=ds<=N[i] and d2>=ds)))
    return pd.DataFrame(O,columns=['i','形','ds','db','d1','d2',*COND,'幅']).drop_duplicates('i')
class Part(m.Part):
    def __init__(s,S,mid=60,d=None,g=None):
        s.g=g or (engine.Side(engine.W+S+'.npz') if d is None else None);s.d=m.bars(S) if d is None else d;ms=s.d.ms.values;day=ms//86400000;s.ud=np.unique(s.g.day) if s.g else np.unique(day);s.di=np.minimum(np.searchsorted(s.ud,day),len(s.ud)-1)
        s.kc=s.d['kc'].values if 'kc' in s.d else np.full(len(ms),.0086);s.fs=s.d['fs'].values if 'fs' in s.d else np.zeros(len(ms));s.lo=ms.searchsorted(s.g.ms[0]) if s.g else 0;s.hi=ms.searchsorted(pd.Timestamp(getattr(m,'END','2021-07-01')).value//10**6 if S=='B' else s.g.ms[-1]) if s.g else len(ms)
        s.q15=np.zeros(len(ms),bool);s.q15[m.tf(s.d,mid)[0].k.values]=True;s.sig={}
        for sg in(1,-1): q=signals(s.d,sg,mid);s.sig[sg]=q[(q.i>=s.lo)&(q.i<s.hi)].reset_index(drop=True)
def pick(q,drop=(),kind=None,only=None):
    k=q['幅']==1
    for c in COND:
        if c not in drop and (only is None or c in only): k&=q[c]==1
    return q[k&(q['形'].isin(kind) if kind else True)]
def book(s,side=(1,-1),shift=0,**kw):
    Y=0;P=[];H=[]
    for sg in side: y,p,hd,w=s.go(None,sg,pick(s.sig[sg],**kw),shift);Y=Y+y;k=np.isfinite(p);P.append(p[k]);H.append(hd[k])
    return Y,np.concatenate(P),np.concatenate(H)
def draw(pts,bars):
    """(値段の折れ点, それぞれの本数) から足の並びを作る"""
    c=np.concatenate([np.linspace(a,b,n,endpoint=False) for a,b,n in zip(pts[:-1],pts[1:],bars)]+[[pts[-1]]]);o=np.r_[c[0],c[:-1]];w=.25;return pd.DataFrame(dict(o=o,h=np.maximum(o,c)+w,l=np.minimum(o,c)-w,c=c))
def fig():
    flat=[100,101]*80;f1=[1]*159
    for name,pts,bars,want in(
        ('旗→抜け→線への戻り(M18 14ページ)',[*flat,120,113,117.5,110,115,108,114.2,112.7,118],[*f1,10,7,5,7,5,7,7,2,4],0),
        ('三角→抜け→戻り(M18 18・36ページ)',[*flat,120,110,118,112,116.3,113.3,116.6,115.3,122],[*f1,10,7,7,6,6,5,4,2,4],0),
        ('二番底・右肩(M18 19〜21、M20 7〜8ページ)',[*flat,120,108,113,109.2,112],[*f1,12,12,5,5,3],1),
        ('ネック抜け→押し(M20 16〜18ページ)',[*flat,120,108,113,109.2,115,113.2,118],[*f1,12,12,5,5,6,3,5],2),
        ('一番底を割る(入らない例)',[*flat,120,108,113,105,107],[*f1,12,12,5,8,2],None),
        ('急落の途中の小さい戻り(M19 3ページの縦線。入らない例)',[*flat,120,104,105.5],[*f1,12,16,2],None)):
        T=draw(pts,bars);q=table(T);e=np.r_[0,np.cumsum(bars)];tail=e[-min(len(pts)-160,3)-1];print(name,'| 出た合図(形,足の番号):',[('ABCD'[r.形],r.k) for r in q.itertuples() if r.k>175],'| 最後の3つの折れ点',e[-3:].tolist(),'| 期待',None if want is None else'ABC'[want])
    d=m.bars('B');T,_=m.tf(d,1440);t=pd.to_datetime(d.ms.values[T.s.values],unit='ms');q=table(T);print('実物: 金の日足の旗(図は2019年9月〜2020年1月)',[('ABCD'[r.形],str(t[r.k])[:10],round(T.c[r.k],1)) for r in q.itertuples() if '2019-08'<=str(t[r.k])[:7]<='2020-03'])
if __name__=='__main__':
    if 'fig' in ARG: fig();sys.exit()
    if 'look' in ARG:
        for S in'AB':
            d=m.bars(S);P=Part(S,60,d)
            for cut in np.random.default_rng(1).integers(200000,len(d),2):
                C=Part(S,60,d.iloc[:cut].copy())
                for g in(1,-1): a,b=[x.sig[g][x.sig[g].i<cut-2].reset_index(drop=True) for x in(P,C)];print(S,cut,g,len(a),'食い違い',-1 if len(a)!=len(b) else int((np.abs(a.values.astype(float)-b.values.astype(float))>1e-9).any(axis=1).sum()))
        sys.exit()
    for mid in(60,15):
        S=[Part(x,mid) for x in'AB'];print(f'===== 形を見る足 {mid}分')
        for sg in(1,-1):
            for s,n in zip(S,'前後'): q=s.sig[sg];print('買い' if sg>0 else '売り',n,'形の数 A・B・C・D',[int((q['形']==z).sum()) for z in range(4)],'成立割合',q[COND+['幅']].mean().round(2).to_dict(),'全部そろう',[len(pick(q,kind=[z])) for z in range(4)])
        if 'count' in ARG: continue
        def gain(ys):
            o=[]
            for k in(0,1): z=S[1-k];sd=(z.g.c[z.g.wk].std(),ys[1-k][z.g.wk].std()+1e-12);o.append(round(S[k].g.gain(ys[k],sd),3))
            return o
        f=lambda v,n=4:[round(float(x),n) for x in v]
        def show(t,ctrl=False,**kw):
            r=[book(s,**kw) for s in S];p=[x[1] for x in r];a=np.concatenate(p)
            if min(map(len,p))<2: print(t,'回数',[len(x) for x in p]);return
            z=''
            if ctrl: B=[[book(s,shift=7*w,**kw)[1].mean() for s in S] for w in range(1,25)];v=[x.mean() for x in p];z=('位置',round(np.mean([min(b)<min(v) for b in B])*100),'ずらしの中央',f(np.median(B,0)))
            print(t,'回数',[len(x) for x in p],'1回',f([x.mean() for x in p]),'÷誤差',round(a.mean()/(a.std(ddof=1)/len(a)**.5),2),'勝率',f([(x>0).mean() for x in p],2),'勝ち/負けの平均',[(round(x[x>0].mean(),3),round(x[x<=0].mean(),3)) for x in p],'年率',f([s.g.whole(x[0]) for s,x in zip(S,r)],2),'候補2への差',gain([x[0] for x in r]),'保有(時間)中央・最長',[(round(np.median(x[2])/12,1),round(x[2].max()/12)) for x in r],*z,flush=True)
        show('全部そろう(中心)',ctrl=True);show(' 買い',side=(1,),ctrl=True);show(' 売り',side=(-1,),ctrl=True)
        for z in range(4): show(' 形'+'ABCD'[z],kind=[z],ctrl=True)
        for c0 in COND: show(f' {c0}を外す',drop=(c0,))
        show(' 形だけ(条件なし)',only=())
