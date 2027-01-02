"""182巡目: 上位足の線→中期足の形→下位足の執行を機械の決まりにし、トレンド用とレンジ用を切り替える。決めごとは ../TICK_RESULTS.md。使い方: mtf182.py [up] [look]。up=1段上の足(183巡目)、look=先読みの点検"""
import os,sys,glob,numpy as np,pandas as pd
from numba import njit
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../loop',H];import engine
R=os.environ['XAU_WORK'].rstrip('/')+'/';M=R+'mine/';FIVE=300000;UP='up' in sys.argv
T1,T2,T3,T4,T5=(60,240,240,1440,10080) if UP else (5,15,60,240,1440);K,KL,SPAN=(4.,6**.5,17280*6) if UP else (1.,1.,17280)
def one(a):
    o,y=a;r=lambda s:pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R+o+f'x{y}?{s}.csv'))]).drop_duplicates('timestamp').set_index('timestamp').sort_index();b,a=r('b'),r('a');i=b.index.intersection(a.index);m=(b.loc[i]+a.loc[i])/2
    g=m.groupby(m.index//FIVE);return pd.DataFrame(dict(o=g.open.first(),h=g.high.max(),l=g.low.min(),c=g.close.last()))
def bars(s):
    f=M+f'm5_{s}.pkl'
    if not os.path.exists(f):
        from concurrent.futures import ProcessPoolExecutor
        o,Y=dict(A=('old05/',range(2005,2015)),B=('old/',range(2015,2022)))[s]
        with ProcessPoolExecutor(3) as P: pd.concat(P.map(one,[(o,y) for y in Y])).to_pickle(f)
    d=pd.read_pickle(f);Z=np.load(M+dict(A='past_05.npz',B='past_check.npz')[s]);ms=Z['ms'];d=d.reindex(ms//FIVE);d['ms']=ms;d['N']=np.nan_to_num(Z['N'])/1000;d['st']=Z['st'];j=Z['j'];fin=np.zeros(len(ms));fin[j]=Z['fin']/1000;d['fin']=fin;return d.reset_index(drop=True)
def tf(d,n):
    """n分足。サーバー時刻で区切る。戻り: 足の表(k=その足が終わったと分かる5分足の番号)"""
    u=pd.DatetimeIndex(pd.to_datetime(d.ms.values,unit='ms',utc=True)).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('7h');sv=u.values.astype('datetime64[ms]').astype('int64')//60000;sv0=sv;sv=sv-4*1440*(n==10080);q=sv//n;st=np.flatnonzero(np.r_[True,q[1:]!=q[:-1]]);en=np.r_[st[1:],len(d)]-1
    o,h,l,c=(d[x].values for x in'ohlc');T=pd.DataFrame(dict(o=o[st],h=np.maximum.reduceat(h,st),l=np.minimum.reduceat(l,st),c=c[en],s=st,e=en));full=(sv[en]+5)%n==0;T['k']=np.where(full,en,en+1);return T[T.k<len(d)].reset_index(drop=True),sv0
def swings(T,w=3):
    """左右 w 本の折り返し。戻り: (位置, 確定した5分足, 髭の先, 実体の端) 高・安"""
    h,l=T.h.values,T.l.values;n=len(T);hi=np.zeros(n,bool);lo=np.zeros(n,bool);R_=lambda x,f:np.array(pd.Series(x).rolling(w).agg(f))
    pm,nm=R_(h,'max'),R_(l,'min');i=np.arange(w,n-w);hi[i]=(h[i]>=pm[i-1])&(h[i]>pm[i+w]);lo[i]=(l[i]<=nm[i-1])&(l[i]<nm[i+w]);k=T.k.values;bt=np.maximum(T.o,T.c).values;bb=np.minimum(T.o,T.c).values
    f=lambda m,t,b:tuple(a[np.flatnonzero(m)] for a in(np.arange(n),np.r_[k[w:],np.full(w,10**9)],t,b));return f(hi,h,bt),f(lo,l,bb)
def asof(k,v,n,back=0):
    """5分足 i までに確定した最後(back 個前)の値"""
    p=np.searchsorted(k,np.arange(n),'right')-1-back;return np.where(p>=0,v[np.maximum(p,0)],np.nan)
def feat(d,sg):
    """sg=1 買い。-1 は値段の符号を変えて同じ読み方(出典の決まり)。戻り: 5分足ごとの材料"""
    d=d.copy();
    if sg<0: d[['o','h','l','c']]=-d[['o','l','h','c']].values
    n=len(d);c=d.c.values;N=d.N.values;A=lambda s,v,b=0:asof(s[1],v,n,b)
    F={};M5,sv=tf(d,T1);M15,_=tf(d,T2);H1,_=tf(d,T3);H4,_=tf(d,T4);D1,_=tf(d,T5);s5,s15,sh4,sd=map(swings,(M5,M15,H4,D1))
    # 相場の状態
    h1,h2=A(sh4[0],sh4[0][2]),A(sh4[0],sh4[0][2],1);l1,l2=A(sh4[1],sh4[1][2]),A(sh4[1],sh4[1][2],1);h4c=asof(H4.k.values,H4.c.values,n);F['up']=(h1>h2)&(l1>l2)&(h4c>=l1);F['dn']=(h1<h2)&(l1<l2)&(h4c<=h1);F['rg']=~F['up']&~F['dn']&np.isfinite(l2+h2)
    F['top']=np.fmax(A(sh4[0],sh4[0][3]),A(sh4[0],sh4[0][3],1));F['bot']=np.fmin(A(sh4[1],sh4[1][3]),A(sh4[1],sh4[1][3],1));F['mid']=(F['top']+F['bot'])/2;F['h1']=h1
    # 直前の上げ幅: 最後の高値と、その前の安値
    ph,pl=sh4[0][0],sh4[1][0];q=np.searchsorted(pl,ph)-1;leg=np.where(q>=0,sh4[0][2]-sh4[1][2][np.maximum(q,0)],np.nan);F['leg']=A(sh4[0],leg)
    # 執行
    s=A(s5[0],s5[0][2]);x5=asof(M5.k.values,M5.c.values,n);e5=np.zeros(n,bool);e5[M5.k.values]=True;pc=asof(M5.k.values,M5.c.values,n,1);brk=e5&(x5>s)&(pc<=s);f=lambda T,v:asof(T.k.values,np.asarray(v,float),n);B=(M15.c-M15.o);ok=f(M15,(B>=.3*(M15.h-M15.l))&(B>0))==1;F['trig']=brk&ok
    # 押しの安値: 最後に確定した15分の安値と、その後の安値の低い方
    sl=A(s15[1],s15[1][2]);sb=A(s15[1],s15[1][3]);pos=A(s15[1],M15.s.values[s15[1][0]].astype(float));F['sl'],F['sb'],F['pos']=sl,sb,pos
    # 1 は feat の外(線の数)。2 足の強さ
    o,h,l,c1=(H1[x].values for x in'ohlc');b=c1-o;pb=np.r_[0,b[:-1]];po=np.r_[np.nan,o[:-1]];pcl=np.r_[np.nan,c1[:-1]];low=np.minimum(o,c1)-l;en=(b>0)&(pb<0)&(c1>=po)&(o<=pcl+.02*np.abs(pb));wi=(low>=2*np.abs(b))&(low>=.5*(h-l))&(h>l);av=pd.Series(np.abs(b)).rolling(20).mean().shift().values;rv=(pb<0)&(np.abs(pb)>=1.5*np.r_[np.nan,av[:-1]])&(c1>=po);g=en|wi|rv;g=g|np.r_[False,g[:-1]];F['c2']=f(H1,g)==1
    # 3 地合い
    b4=(H4.c-H4.o).values;a4=pd.Series(np.abs(b4)).rolling(20).mean().shift().values;m6=((H4.h.rolling(6).max()+H4.l.rolling(6).min())/2).values;F['c3']=f(H4,~(b4<=-1.5*a4)&(H4.c.values>m6)&np.isfinite(a4))==1
    # 4 形
    hs=asof(s15[0][1],s15[0][2],len(d));m15c=f(M15,M15.c);hh=np.array(hs);cr=(m15c>hh)&~(np.r_[np.nan,m15c[:-1]]>np.r_[np.nan,hh[:-1]]);last=pd.Series(np.where(cr,np.arange(n),np.nan)).ffill().values;F['c4t']=(np.arange(n)-last<=16*T2//5)&(sl>l1)&(last>=pos)
    a,bb=A(s15[1],s15[1][2],1),sl;i1,i2=A(s15[1],s15[1][0].astype(float)),A(s15[1],s15[1][0].astype(float),1);hmax=np.full(len(s15[1][0]),np.nan);H15=M15.h.values;I=s15[1][0]
    for x in range(1,len(I)): hmax[x]=H15[I[x-1]:I[x]+1].max()
    F['c4r']=(np.abs(a-bb)<=.1*K*N)&(i1-i2>=8)&(A(s15[1],hmax)-np.maximum(a,bb)>=.2*K*N)
    F['c5']=(sv%T4<(60 if UP else 15))&(f(H4,b4>0)==1)
    lv=[np.r_[x[0][z],x[1][z]] for x in(sh4,sd) for z in(1,2,3)];k=np.r_[lv[0],lv[3]].astype(np.int64);o_=np.argsort(k,kind='stable');F['L']=(k[o_],np.r_[lv[1],lv[4]][o_],np.r_[lv[2],lv[5]][o_])
    F['d']=d;return F
@njit(cache=True)
def near(i,px,tol,k,a,b,span):
    c=0;e=np.searchsorted(k,i,'right')-1
    while e>=0 and k[e]>i-span:
        if abs(a[e]-px)<=tol or abs(b[e]-px)<=tol: c+=1
        e-=1
    return c
@njit(cache=True)
def low_since(l,pos,i):
    m=1e18
    for k in range(pos,i+1): m=min(m,l[k])
    return m
@njit(cache=True)
def run(ix,ds,db,d1,d2,o,h,l,c,N,fin,ms,q15,sg,di,y,pnl,held,why,one,kc):
    """ix の次の足の始値で入る。ds,db,d1,d2: 入る値段から損切り・実体の線・半分・全部までの幅。y: 日ごと、pnl: 1回ごと(値幅の倍数)"""
    free=-1;n=len(o)
    for t in range(len(ix)):
        i=ix[t]+1
        if i>=n or (one and i<=free) or ms[i]-ms[i-1]>300000*3: continue
        e=o[i];u=N[ix[t]];z=1/u;q=1.;r=0.;y[di[i]]-=kc[i];r-=kc[i];p=e;S=e-ds[t];B=e-db[t];X1=e+d1[t];X2=e+d2[t];j=i
        while True:
            if j>i: a=fin[j-1]*z*q;y[di[j]]-=a;r-=a
            done=0.;px=0.;w=0
            if l[j]<=S: px=min(S,o[j]);done=q;w=1
            elif h[j]>=X2: px=max(X2,o[j]);done=q;w=3
            elif q==1. and h[j]>=X1: px=max(X1,o[j]);done=.5;w=2
            if done>0:
                g=(px-p)*z*q;y[di[j]]+=g;r+=g;y[di[j]]-=kc[j]*done;r-=kc[j]*done;q-=done;p=px
            if q>0: g=(c[j]-p)*z*q;y[di[j]]+=g;r+=g;p=c[j]
            if q>0 and (j==n-1 or (q15[j] and c[j]<B)):                    # 実体の線を割った終値。次の足の始値で閉じる
                w=4;x=o[j+1] if j<n-1 else c[j];jj=min(j+1,n-1);g=(x-p)*z*q-kc[jj]*q;y[di[jj]]+=g;r+=g;q=0.;j=jj
            if q<=0: break
            j+=1
        pnl[t]=r;held[t]=j-i+1;why[t]=w;free=j
def signals(F,kind):
    d=F['d'];c,N,l=d.c.values,d.N.values,d.l.values;ix=np.flatnonzero(F['trig']&~d.st.values.astype(bool)&(N>0)&np.isfinite(F['sl']+F['h1']+F['leg']+F['top']+F['bot']));k,a,b=F['L'];O=[]
    nx=d.st.values.astype(bool)
    for i in ix:
        if i+1<len(c) and nx[i+1]: continue
        px=min(F['sl'][i],low_since(l,int(F['pos'][i]),i));bd=min(F['sb'][i],c[i]);bd=max(bd,px);S=px-.02*K*N[i];e=c[i]
        if kind=='t': X1=F['h1'][i];X2=px+F['leg'][i]
        else:
            if not(F['bot'][i]<F['top'][i]) or not(px<F['mid'][i]) or not(F['bot'][i]-.5*K*N[i]<e<F['mid'][i]): continue
            X1,X2=F['mid'][i],F['top'][i]
        sc=[near(i,px,(.1*KL)*N[i],k,a,b,SPAN)>=2,F['c2'][i],F['c3'][i],F['c4'+kind][i],F['c5'][i]];ds=e-S;d2=X2-e;X1=X1 if e<X1<X2 else (e+X2)/2
        O.append((i,ds,e-bd,X1-e,d2,*map(int,sc),F['up'][i]*1+F['dn'][i]*2+F['rg'][i]*3,int(.05*K*N[i]<=ds<=.5*K*N[i] and d2>=ds)))
    return pd.DataFrame(O,columns=['i','ds','db','d1','d2','線','強さ','地合い','形','更新','状態','幅'])
COND=['線','強さ','地合い','形','更新']
class Part:
    def __init__(s,S,d=None,g=None):
        s.g=g or (engine.Side(engine.W+S+'.npz') if d is None else None);s.d=bars(S) if d is None else d;ms=s.d.ms.values;day=ms//86400000;s.ud=np.unique(s.g.day) if s.g else np.unique(day);s.di=np.minimum(np.searchsorted(s.ud,day),len(s.ud)-1);s.sig={};s.kc=s.d['kc'].values if 'kc' in s.d else np.full(len(ms),.0086);s.fs=s.d['fs'].values if 'fs' in s.d else np.zeros(len(ms))
        s.lo=ms.searchsorted(s.g.ms[0]) if s.g else 0;s.hi=ms.searchsorted(pd.Timestamp(globals().get('END','2021-07-01')).value//10**6 if S=='B' else s.g.ms[-1]) if s.g else len(ms);nx=np.r_[ms[1:],ms[-1]+FIVE];u=pd.DatetimeIndex(pd.to_datetime(ms,unit='ms',utc=True)).minute;s.q15=np.zeros(len(ms),bool);s.q15[tf(s.d,T2)[0].k.values]=True
        for sg in(1,-1):
            F=feat(s.d,sg)
            for k in'tr': q=signals(F,k);s.sig[k,sg]=q[(q.i>=s.lo)&(q.i<s.hi)].reset_index(drop=True)
            s.F=F if sg>0 else s.F
    def go(s,k,sg,q,shift=0):
        d=s.d;o,h,l,c=(d[x].values for x in'ohlc')
        if sg<0: o,h,l,c=-o,-l,-h,-c
        ix=q.i.values
        if shift:
            t=d.ms.values[ix]+shift*86400000;j=np.searchsorted(d.ms.values,t);ok=(j<s.hi)&(d.ms.values[np.minimum(j,len(d)-1)]==t)&(d.N.values[np.minimum(j,len(d)-1)]>0);ok[ok]&=~d.st.values.astype(bool)[j[ok]];q=q[ok];r=d.N.values[j[ok]]/d.N.values[ix[ok]];ix=j[ok]
        else: r=1.
        y=np.zeros(len(s.ud));p=np.full(len(ix),np.nan);hd=np.zeros(len(ix));w=np.zeros(len(ix),np.int64);run(ix.astype(np.int64),*((q[x].values*r).astype(float) for x in('ds','db','d1','d2')),o,h,l,c,d.N.values,d['fin'].values if sg>0 else s.fs,d.ms.values,s.q15,float(sg),s.di,y,p,hd,w,True,s.kc);return y,p,hd,w
def pick(q,need=3,drop=None,state=None):
    c=[x for x in COND if x!=drop];m=(q[c].sum(axis=1)>=need)&(q['幅']==1)
    if state: m&=q['状態'].isin(state)
    return q[m]
SW=[('t',1,[1]),('t',-1,[1]),('r',1,[3]),('r',-1,[3])]   # 状態は向きごとに数える: 売りの「1」は下降(値段の符号を変えた上昇)
def book(s,parts,need=3,drop=None,shift=0):
    Y=0;P=[]
    for k,sg,st in parts: y,p,hd,w=s.go(k,sg,pick(s.sig[k,sg],need,drop,st),shift);Y=Y+y;P.append(p[np.isfinite(p)])
    return Y,np.concatenate(P)
if __name__=='__main__' and 'look' in sys.argv:
    d=bars('A');P=Part('A',d);rng=np.random.default_rng(0)
    for cut in rng.integers(200000,len(d),3):
        C=Part('A',d.iloc[:cut].copy())
        for k in P.sig: a=P.sig[k];a=a[a.i<cut-2].reset_index(drop=True);b=C.sig[k];b=b[b.i<cut-2].reset_index(drop=True);print(cut,k,len(a),'食い違い',-1 if len(a)!=len(b) else int((np.abs(a.values.astype(float)-b.values.astype(float))>1e-9).any(axis=1).sum()))
elif __name__=='__main__':
    S=[Part(x) for x in'AB'];W=lambda ys:[round(s.g.whole(y),2) for s,y in zip(S,ys)]
    def gain(ys):
        o=[]
        for k in(0,1): z=S[1-k];sd=(z.g.c[z.g.wk].std(),ys[1-k][z.g.wk].std()+1e-12);o.append(round(S[k].g.gain(ys[k],sd),3))
        return o
    nm={'t':'トレンド用','r':'レンジ用'};f3=lambda v:[round(float(x),4) for x in v]
    print('合図の数と、幅の条件で見送った後',{(nm[k],sg):[(len(s.sig[k,sg]),int(s.sig[k,sg]['幅'].sum())) for s in S] for k,sg in S[0].sig});print('条件ごとの成立割合',{(nm[k],sg):[s.sig[k,sg][COND].mean().round(2).tolist() for s in S] for k,sg in S[0].sig})
    print('--- ① 道具×向き×状態(3つ以上)')
    for k in'tr':
        for sg in(1,-1):
            for st,n in((1,'順の流れ'),(2,'逆の流れ'),(3,'レンジ')):
                r=[s.go(k,sg,pick(s.sig[k,sg],3,None,[st])) for s in S];p=[x[1][np.isfinite(x[1])] for x in r];print(nm[k],'買い' if sg>0 else '売り',n,'回数',[len(x) for x in p],'1回の費用後(N)',f3([x.mean() if len(x) else np.nan for x in p]),'費用前',f3([x.mean()+.0172 if len(x) else np.nan for x in p]),'勝率',[round(float((x>0).mean()),2) if len(x) else 0 for x in p],'年率',W([x[0] for x in r]),'保有(時間)中央・最長',[(round(float(np.median(x[2][x[2]>0]))/12,1),round(float(x[2].max())/12)) for x in r if (x[2]>0).any()],flush=True)
    def show(t,parts,need=3,drop=None,ctrl=False):
        r=[book(s,parts,need,drop) for s in S];a=np.concatenate([x[1] for x in r]);v=[x[1].mean() for x in r];te=a.mean()/(a.std(ddof=1)/len(a)**.5);z=''
        if ctrl: B=[[book(s,parts,need,drop,7*w)[1].mean() for s in S] for w in range(1,25)];z=('ずらした24通りでの位置',round(np.mean([min(b)<min(v) for b in B])*100),'その中央',f3(np.median(B,axis=0)))
        print(t,'回数',[len(x[1]) for x in r],'1回',f3(v),'÷誤差',round(float(te),2),'年率',W([x[0] for x in r]),'候補2への差',gain([x[0] for x in r]),*z,flush=True);return r
    print('--- ② 切り替え');show('切り替えあり(中心)',SW,ctrl=True);show('切り替えなし(両方いつも)',[(k,sg,None) for k in'tr' for sg in(1,-1)]);show('トレンド用だけ(いつも)',[('t',1,None),('t',-1,None)]);show('レンジ用だけ(いつも)',[('r',1,None),('r',-1,None)]);show('逆に切り替え',[('t',1,[2,3]),('t',-1,[2,3]),('r',1,[1,2]),('r',-1,[1,2])])
    for i,n in enumerate(('トレンド用の買い','トレンド用の売り','レンジ用の買い','レンジ用の売り')): show('  中心の中の '+n,SW[i:i+1],ctrl=True)
    print('--- ③ 条件');[show(f'{n}つ以上',SW,n) for n in range(6)];[show(f'{c}を外して3つ以上',SW,3,c) for c in COND]
