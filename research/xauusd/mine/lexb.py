"""114巡目の部品表を作る。足4種×lex.lib に、価格帯・ほかの市場・暦・外部データを足す。出力: mine/lex_select.npz(探す側)と lex_seal.npz(答え合わせだけが開く)"""
import sys,os,json,time,warnings,numpy as np,pandas as pd,rb_path,feat,lex
from numba import njit
warnings.filterwarnings('ignore');g=feat.g;M=feat.M;S=pd.Series
@njit(cache=True)
def profile(x,w,sid,N):
    """前日の滞在時間の一番長い値段と、その周り7割の範囲。幅は値幅の20分の1"""
    n=len(x);o=np.full((n,3),np.nan);s=0;cur=np.full(3,np.nan)
    for i in range(1,n+1):
        if i==n or sid[i]!=sid[s]:
            u=N[s]/20 if N[s]>0 else np.nan
            if u==u:
                lo=x[s:i].min();m=int((x[s:i].max()-lo)/u)+1;c=np.zeros(m)
                for j in range(s,i): c[int((x[j]-lo)/u)]+=1
                p=int(np.argmax(c));a=b=p;t=c[p]
                while t<.7*c.sum():
                    L=c[a-1] if a>0 else -1.;H=c[b+1] if b<m-1 else -1.
                    if H>=L: b+=1;t+=H
                    else: a-=1;t+=L
                cur=np.array([lo+(p+.5)*u,lo+(b+1)*u,lo+a*u])
            else: cur=np.full(3,np.nan)
            e=i
            while e<n and sid[e]==sid[i]: o[e]=cur;e+=1
            s=i
    return o
def build(X):
    X=X.copy();q=g.ny(X.ms.values);q=pd.DatetimeIndex(q.tz_localize(None) if q.tz is not None else q);sd=(q+pd.Timedelta('7h')-pd.Timedelta('1s')).normalize();mi=q.hour*60+q.minute;X['sid']=pd.factorize(sd)[0];n=len(X);x,h,l,N=X.x,X.h,X.l,X.N;T={};F={};Q={}
    def full(f,n_,u,d): T[n_]=(f,np.asarray(u,bool),np.asarray(d,bool))
    for m,nm in((1,'30分'),(4,'2時間'),(8,'4時間'),(46,'1日')):
        B,j=lex.frame(X,m);E,Z,R=lex.lib(B);k=j<n
        def put(v): o=np.zeros(n,bool);o[j[k]]=v[k];return o
        fi=np.searchsorted(j[k],np.arange(n),side='right')-1;st=lambda v:np.where(fi>=0,v[k][np.maximum(fi,0)],False)
        for a,(f,u,d) in E.items(): T[f'{nm} {a}']=(f,put(u),put(d))
        for a,(f,v) in Z.items(): F[f'{nm} {a}']=(f,st(v))
        if m in(1,8):
            for a,(u,d) in R.items(): Q[f'{nm} {a}']=(put(u),put(d))
    on=lambda c:S(c).fillna(False).astype(bool)&~S(c).fillna(False).astype(bool).shift(fill_value=False);px=x.shift();at=(h-l).rolling(46).mean()
    # ---- 価格帯: 抜けと跳ね返り
    def prev(key,fn,src): z=src.groupby(key).agg(fn).shift();return S(z.reindex(key).values)
    wk=pd.factorize(sd.to_period('W-FRI'))[0];mo=pd.factorize(sd.to_period('M'))[0];yr=pd.factorize(sd.year)[0];sid=X.sid.values;LV={}
    for k,nm in((sid,'前日'),(wk,'前週'),(mo,'前月')): LV[nm+'の高値']=prev(k,'max',h);LV[nm+'の安値']=prev(k,'min',l)
    for k,nm in((sid,'当日の始値'),(wk,'週の始値'),(mo,'月の始値'),(yr,'年の始値'),(pd.factorize(q.normalize())[0],'ニューヨーク0時の始値')): LV[nm]=x.groupby(k).transform('first')
    ph,pl,pc=LV['前日の高値'],LV['前日の安値'],prev(sid,'last',x);pv=(ph+pl+pc)/3;LV|={'前日の終値(窓埋め)':pc,'ピボット':pv,'ピボットR1':2*pv-pl,'ピボットS1':2*pv-ph,'カマリラH3':pc+(ph-pl)*.275,'カマリラL3':pc-(ph-pl)*.275,'カマリラH4':pc+(ph-pl)*.55,'カマリラL4':pc-(ph-pl)*.55,'前日の半値':(ph+pl)/2}
    lo_=pd.factorize((pd.to_datetime(X.ms.values,unit='ms',utc=True).tz_convert('Europe/London').tz_localize(None)).normalize())[0]
    for a,b,nm in((1080,180,'アジア'),(180,480,'ロンドン'),(480,1020,'ニューヨーク')):
        ins=((mi>a)|(mi<=b)) if a>b else ((mi>a)&(mi<=b));H=h.where(ins).groupby(sid).cummax().groupby(sid).ffill();L=l.where(ins).groupby(sid).cummin().groupby(sid).ffill();out=~ins&H.notna()
        if nm!='ニューヨーク': LV[nm+'時間の高値']=H.where(out);LV[nm+'時間の安値']=L.where(out)
    for a,nm in((180,'ロンドン'),(500,'COMEX')): ins=(mi>a)&(mi<=a+60);LV[nm+'の最初の1時間の高値']=h.where(ins).groupby(sid).cummax().groupby(sid).ffill().where(mi>a+60);LV[nm+'の最初の1時間の安値']=l.where(ins).groupby(sid).cummin().groupby(sid).ffill().where(mi>a+60)
    tp=(h+l+x)/3
    for k,nm in((sid,'当日'),(wk,'週'),(mo,'月')):
        a=tp.groupby(k).cumsum()/(tp.groupby(k).cumcount()+1);s=np.sqrt(((tp**2).groupby(k).cumsum()/(tp.groupby(k).cumcount()+1)-a**2).clip(lower=0));LV[nm+'の時間平均の値段']=a
        if nm!='月': LV[nm+'の平均+2σ']=a+2*s;LV[nm+'の平均-2σ']=a-2*s
    pr=profile(x.values,x.values,sid,np.nan_to_num(N.values));LV|={'前日の一番長くいた値段(POC)':S(pr[:,0]),'前日の価値の上限(VAH)':S(pr[:,1]),'前日の価値の下限(VAL)':S(pr[:,2])}
    dr=S(prev(sid,'max',h)-prev(sid,'min',l));ad=dr.groupby(sid).first().rolling(14).mean().reindex(sid).values;dH,dL=h.groupby(sid).cummax(),l.groupby(sid).cummin();LV|={'平均日次値幅の上端(ADR)':dL.groupby(sid).shift()+ad,'平均日次値幅の下端(ADR)':dH.groupby(sid).shift()-ad}
    for u,nm in((10,'10$'),(50,'50$'),(100,'100$')): LV[nm+'の節目']=(px/(u*1000)).round()*u*1000
    for nm,v in LV.items():
        v=S(np.asarray(v,float));full('価格帯の抜け',nm+'を抜ける',on(x>v)&(px<=v),on(x<v)&(px>=v));full('価格帯の跳ね返り',nm+'で跳ね返る',(l<v)&(x>v)&(px>v),(h>v)&(x<v)&(px<v))
    aH,aL=LV['アジア時間の高値'],LV['アジア時間の安値'];w=(mi>120)&(mi<=300);f1=((h>aH)&w).astype(int).groupby(sid).cummax().astype(bool);f2=((l<aL)&w).astype(int).groupby(sid).cummax().astype(bool);mid=(aH+aL)/2;full('時間帯の形','ジューダスの振り(朝の抜けの逆)',on(f2&(x>mid)&w),on(f1&(x<mid)&w))
    fu=(l>h.shift(2));fd=(h<l.shift(2));sb=((mi>180)&(mi<=240))|((mi>600)&(mi<=660))|((mi>840)&(mi<=900));full('時間帯の形','シルバーバレット(時間内のFVG)',fu&sb,fd&sb)
    # ---- ほかの市場
    mk={};hr=3600000
    for c,s in(('xagusd','銀'),('eurusd','ユーロ'),('audusd','豪ドル'),('usdjpy','ドル円'),('lightcmdusd','原油'),('usa500idxusd','米国株'),('usdcnh','人民元')): tt,v=feat.hour(c);mk[s]=S(feat.asof(tt,v.values.astype(float),X.ms.values))
    full('ほかの市場','銀との食い違い(SMT)',(l<l.shift().rolling(46).min())&(mk['銀']>mk['銀'].shift().rolling(46).min()*1.002)&(x>X.o),(h>h.shift().rolling(46).max())&(mk['銀']<mk['銀'].shift().rolling(46).max()*.998)&(x<X.o));full('ほかの市場','ユーロとの食い違い(SMT)',(l<l.shift().rolling(46).min())&(mk['ユーロ']>mk['ユーロ'].shift().rolling(46).min()*1.001)&(x>X.o),(h>h.shift().rolling(46).max())&(mk['ユーロ']<mk['ユーロ'].shift().rolling(46).max()*.999)&(x<X.o))
    syn={'金銀比':x/mk['銀'],'ユーロ建ての金':x/mk['ユーロ'],'円建ての金':x*mk['ドル円'],'人民元建ての金':x*mk['人民元'],'豪ドル建ての金':x/mk['豪ドル'],'金と原油の比':x/mk['原油'],'金と米国株の比':x/mk['米国株']}
    for nm,v in list(syn.items())+[(k,v) for k,v in mk.items()]: full('ほかの市場',nm+'が5日の範囲を抜ける',on(v>v.shift().rolling(230).max()),on(v<v.shift().rolling(230).min()));r=v.pct_change(8);z=r/r.rolling(1380,min_periods=600).std();full('ほかの市場',nm+'の4時間の急変',on(z>3),on(z<-3))
    rt=lambda v:np.log(v.astype(float)).diff();rx=rt(x);usd=pd.concat([-rt(mk['ユーロ']),-rt(mk['豪ドル']),rt(mk['ドル円'])],axis=1).mean(axis=1)
    cU,cS,cE=rx.rolling(460).corr(usd),rx.rolling(460).corr(rt(mk['銀'])),rx.rolling(460).corr(rt(mk['米国株']));sU=usd.rolling(46).sum();full('ほかの市場','通貨3つで見たドルの急変',on(sU/sU.rolling(1380,min_periods=600).std()>2),on(sU/sU.rolling(1380,min_periods=600).std()<-2))
    for nm,v in(('ドルとの逆相関が強い',cU<-.5),('ドルとの逆相関が崩れている',cU>-.15),('銀との相関が強い',cS>.8),('銀との相関が弱い',cS<.6),('米国株と順相関',cE>.2),('米国株と逆相関',cE<-.2)): F[nm]=('相関の状態',np.asarray(v,bool))
    # ---- 暦と発表
    st=X.st.values;rn=S(st).astype(int).groupby((S(st)!=S(st).shift()).cumsum()).transform('size').values;ne=np.r_[False,st[:-1]&~st[1:]&(rn[:-1]>=2)];be=x.shift(3);full('発表と暦','発表の停止が明けた時の向き',ne&(x>be).values,ne&(x<be).values)
    nx=np.zeros(n);c=99
    for i in range(n): c=0 if ne[i] else c+1;nx[i]=c
    for a,nm in((8,'4時間'),(46,'1日')): d=nx==a;full('発表と暦',f'発表から{nm}後の向き',d&(x>x.shift(a+3)).values,d&(x<x.shift(a+3)).values)
    F['発表から1日以内']=('発表の状態',nx<46);F['発表から3日より後']=('発表の状態',nx>138)
    sdS=S(sd);left=np.array([np.busday_count(a.date(),(a+pd.offsets.MonthEnd(0)).date()+pd.Timedelta('1D')) for a in sdS.groupby(sid).first()])[sid];bd=S(sid).groupby(mo).transform(lambda s:s-s.iloc[0]).values;z=np.zeros(n,bool);cal={'月末3日前の夕方':(left==3)&(mi==1140),'月初の最初の日の夕方':(bd==0)&(mi==1140),'先物オプションの満期の後':(left==4)&(mi==810),'四半期末の前の週':(left==5)&(mi==1140)&np.isin(sd.month,(3,6,9,12)),'第3金曜':(sd.dayofweek==4)&(sd.day>=15)&(sd.day<=21)&(mi==600),'ゴトー日の東京の朝':np.isin(sd.day%5,(0,))&(mi==1170),'週末の前の午後':(sd.dayofweek==4)&(mi==900),'週の始まり':(sd.dayofweek==0)&(mi==1140)}
    for nm,v in cal.items(): full('発表と暦',nm,v,z)
    for m_,nm in((1,'1〜2月'),(3,'3〜5月'),(6,'6〜8月'),(9,'9〜10月'),(11,'11〜12月')): F[nm]=('季節',np.isin(sd.month,{1:(1,2),3:(3,4,5),6:(6,7,8),9:(9,10),11:(11,12)}[m_]))
    for a,b,s in((1080,1200,'アジア朝'),(1200,180,'アジア昼'),(180,500,'欧州'),(500,720,'米国午前'),(720,1010,'米国午後')): F[s]=('時間帯',((mi>=a)|(mi<b)) if a>b else ((mi>=a)&(mi<b)))
    for d in range(5): F['月火水木金'[d]+'曜']=('曜日',sd.dayofweek==d)
    F['月初3日']=('月の中',bd<3);F['月末3日']=('月の中',left<=3)
    for nm in('当日の始値','週の始値','月の始値','年の始値','ピボット','前日の一番長くいた値段(POC)','当日の時間平均の値段','週の時間平均の値段'): F[nm+'の上']=('価格帯の状態',x>LV[nm]);F[nm+'の下']=('価格帯の状態',x<LV[nm])
    F['前日の価値の範囲の中']=('価格帯の状態',(x<LV['前日の価値の上限(VAH)'])&(x>LV['前日の価値の下限(VAL)']));F['当日の値幅が平均を使い切った']=('価格帯の状態',(dH-dL)>ad);F['当日の値幅が平均の半分未満']=('価格帯の状態',(dH-dL)<.5*ad)
    # ---- 外部の日次・週次
    R_=g.R;D={}
    for nm,(c,lag) in {'実質10年':('DFII10',3),'2年':('DGS2',3),'期待インフレ':('T10YIE',3),'VIX':('VIXCLS',3),'GVZ':('GVZCLS',3),'広義のドル':('DTWEXBGS',7)}.items(): v=pd.to_numeric(pd.read_csv(R_+f'ext68/{c}.csv',index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna();D[nm]=(v,v.index+pd.offsets.BDay(lag))
    ct=pd.read_csv(R_+'cot92.csv',parse_dates=[0]);ct.columns=['d','n','oi','l','s'];bad=(ct.d>='2025-09-30')&(ct.d<'2026-01-01');ct=ct[~bad];v=S(((ct.l-ct.s)/ct.oi).values,index=ct.d);D['投機筋の建玉']=(v,v.index+pd.Timedelta('7D'));v=S(ct.oi.values.astype(float),index=ct.d);D['総建玉']=(v,v.index+pd.Timedelta('7D'))
    import contextlib,io
    from gldread import read
    r=read()['US GLD Historical Archive'];y=pd.DataFrame(r[1:],columns=r[0]);y=y[y['Date'].notna()];v=S(pd.to_numeric(y['Tonnes of Gold'],errors='coerce').values,index=pd.to_datetime(y['Date'],format='%d-%b-%Y'));v=v[v>0];D['GLD保有量']=(v,v.index+pd.offsets.BDay(3))
    for nm,(v,ix) in D.items():
        e=(pd.DatetimeIndex(ix)-pd.Timestamp(0)).days.values*86400000+17*hr;w=5 if nm in('投機筋の建玉','総建玉') else 20;y=4 if w==5 else 20;z=(v-v.rolling(w*52 if w==5 else 250,min_periods=100).mean())/v.rolling(w*52 if w==5 else 250,min_periods=100).std();A=lambda s:S(feat.asof(e,np.asarray(s,float),X.ms.values,old=(14 if w==5 else 10)*864e5));d=A(v.diff(y));zz=A(z);hh=A(v>=v.rolling(y*3).max());ll=A(v<=v.rolling(y*3).min())
        full('外部データ',nm+'が3か月の端を更新',on(hh==1),on(ll==1));full('外部データ',nm+'の極端からの戻り',on((zz.shift()>1.5)&(zz<=1.5)),on((zz.shift()<-1.5)&(zz>=-1.5)));F[nm+'が上がっている']=('外部データの状態',d>0);F[nm+'が下がっている']=('外部データの状態',d<0);F[nm+'が高い']=('外部データの状態',zz>1);F[nm+'が低い']=('外部データの状態',zz<-1)
    # ---- 時刻で閉じる終わり方
    for a,nm in((1010,'引け前'),(480,'ロンドン前場の終わり'),(180,'アジアの終わり')): Q[nm+'に閉じる']=(mi==a,mi==a)
    a=(sd.dayofweek==4)&(mi>=960);Q['週末の前に閉じる']=(a,a)
    for nm in('前日の高値','前週の高値'): Q[nm.replace('の高値','の高安に届く')]=(np.asarray(h>=LV[nm]),np.asarray(l<=LV[nm.replace('高値','安値')]))
    return T,{k:(f,np.asarray(v,bool)) for k,(f,v) in F.items()},{k:(np.asarray(a,bool),np.asarray(b,bool)) for k,(a,b) in Q.items()}
def pack(X,T,F,Q,bl,path):
    b=np.full(len(X),-1)
    for i,(_,a,c) in enumerate(bl): b[(X.ms>=pd.Timestamp(a).value//10**6)&(X.ms<pd.Timestamp(c).value//10**6)]=i
    ix=np.flatnonzero(b>=0);ix=ix[np.argsort(b[ix],kind='stable')];P={k:v[ix] for k,v in dict(ms=X.ms.values,O=X.O.values,x=X.x.values,h=X.h.values,l=X.l.values,N=X.N.values,st=X.st.values,cf=X.cf.values,sc=X.sc.values,b=b,day=X.ms.values//86400000).items()}
    P['T']=np.packbits(np.array([v[s][ix] for v in T.values() for s in(1,2)]),axis=1);P['F']=np.packbits(np.array([v[1][ix] for v in F.values()]),axis=1);P['Q']=np.packbits(np.array([v[s][ix] for v in Q.values() for s in(0,1)]),axis=1);np.savez_compressed(path,**P)
if __name__=='__main__':
    t=time.time();X=feat.nodes();T,F,Q=build(X);print('秒',round(time.time()-t))
    c=pd.Timestamp(sys.argv[1] if len(sys.argv)>1 else '2020-03-11 13:00').value//10**6;Y=feat.nodes(c);A,B,C=build(Y);n=len(Y)-1;bad=[k for U,V in((T,A),(F,B),(Q,C)) for k in U if any((np.asarray(U[k][s])[:n]!=np.asarray(V[k][s])[:n]).any() for s in range(len(U[k])) if not isinstance(U[k][s],str))];print('先読みの点検 食い違う部品',len(bad),bad[:20])
    pack(X,T,F,Q,feat.BL,M+'lex_select.npz');pack(X,T,F,Q,feat.SE,M+'lex_seal.npz');json.dump(dict(T=[[k,v[0]] for k,v in T.items()],F=[[k,v[0]] for k,v in F.items()],Q=list(Q)),open(rb_path.HERE+'/lex_parts.json','w'),ensure_ascii=False,indent=0)
    i=(X.ms>=pd.Timestamp('2015-04-01').value//10**6)&(X.ms<pd.Timestamp('2021-07-01').value//10**6);print('きっかけ',len(T),'考え方',len({k.split(' ',1)[1] if k.split(' ')[0] in('30分','2時間','4時間','1日') else k for k in T}),'場面',len(F),'終わり方',len(Q));cn={k:(int(v[1][i].sum()),int(v[2][i].sum())) for k,v in T.items()};print('0回のもの',[k for k,v in cn.items() if max(v)==0]);print('20回未満',sum(max(v)<20 for v in cn.values()));print('多すぎる(1割超)',[k for k,v in cn.items() if max(v)>.1*i.sum()]);print('場面が常に真か偽',[k for k,v in F.items() if not .01<v[1][i].mean()<.97]);print('秒',round(time.time()-t))
