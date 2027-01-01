"""材料を作る。30分の節目ごとに、その時点で終わっている足だけから、場面(F)ときっかけ(T)の真偽を出す。
出力: $XAU_WORK/mine/select.npz(探す側が開いてよい)と seal.npz(judge.py だけが開く)。部品ごとに理由を1行で持つ。"""
import sys,os,glob,json,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import base,r59,rb_sig as g
M=g.R+'mine/';os.makedirs(M,exist_ok=True)
BL=(('s1','2015-04-01','2018-07-01'),('s2','2018-07-01','2021-07-01'),('s3','2023-02-01','2025-01-01'))          # 探す側が見る
SE=(('v1','2021-10-01','2023-01-01'),('v2','2025-01-01','2026-01-01'),('z1','2026-01-01','2026-12-01'))          # 答え合わせ v、封印 z
def nodes(cut=None):
    dff,D,*_=base.get();Q=[]
    for k in('old','22','now'):
        d=D[k];nt,rt,_=r59.nights(d['ms'],dff);cf=np.cumsum(np.nan_to_num(np.r_[0,(d['C']*rt)[:-1]]*nt/36500));Q.append(pd.DataFrame(dict(ms=d['ms'],O=d['O'],C=d['C'],N=d['N'],st=d['st'],cf=cf,sc=k=='old',k=k)))
    F=pd.concat(Q,ignore_index=True);F=F.drop_duplicates('ms').reset_index(drop=True);assert F.ms.is_monotonic_increasing
    if cut: F=F[F.ms<cut].reset_index(drop=True)
    b=F.ms.values//1800000;j=np.flatnonzero(np.r_[False,b[1:]!=b[:-1]]);H=pd.Series(np.maximum(F.C,F.O)).groupby(b).max().values;assert len(H)==len(j)+1;L=pd.Series(np.minimum(F.C,F.O)).groupby(b).min().values
    X=pd.DataFrame(dict(ms=F.ms.values[j],O=F.O.values[j],N=F.N.values[j],st=F.st.values[j],cf=F.cf.values[j],sc=F.sc.values[j],k=F.k.values[j],x=F.C.values[j-1],h=H[:len(j)],l=L[:len(j)],gap=(F.ms.values[j]-F.ms.values[j-1])/36e5));X['o']=X.x.shift();return X   # x,h,l: 直前に終わった30分の終値・高値・安値
def asof(t,v,ms,old=72*36e5):
    i=np.searchsorted(t,ms,side='right')-1;r=np.where(i>=0,v[np.maximum(i,0)],np.nan);return np.where(ms-t[np.maximum(i,0)]>old,np.nan,r)
def hour(c):
    d=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{g.R}mk/{c}_*.csv')) if os.path.getsize(p)>50]);d.columns=[x.lower() for x in d.columns];d=d.drop_duplicates('timestamp').sort_values('timestamp');d=d[(d.high>d.low)|(d.close!=d.close.shift())];return d.timestamp.values+3600000,d.close.reset_index(drop=True)
def build(X):
    F={};T={};R={};x,h,l,N=X.x,X.h,X.l,X.N;q=g.ny(X.ms.values);q=pd.DatetimeIndex(q.tz_localize(None) if q.tz is not None else q);sd=(q+pd.Timedelta('7h')).normalize();mi=q.hour*60+q.minute;sid=pd.Series(pd.factorize(sd)[0])
    def f(fam,nm,v,why): F[nm]=(fam,np.asarray(v,bool));R[fam]=why
    def t(fam,nm,v,why): T[nm]=(fam,np.asarray(v,bool));R[fam]=why
    up=lambda a,fam,nm,why:(f(fam,nm+'↑',a>0,why),f(fam,nm+'↓',a<0,why))
    for n,s in((46,'1日'),(138,'3日'),(460,'10日'),(1380,'30日'),(2760,'60日')): up(x-x.shift(n),'金の流れ',s,'その長さの買い手・売り手のどちらが含み益かで、投げる側が変わる')
    for n,s in((230,'5日'),(920,'20日')):
        hi,lo=h.rolling(n).max(),l.rolling(n).min();p=(x-lo)/(hi-lo);f('範囲の位置',s+'の上3分の1',p>2/3,'範囲の端では、利食いと損切りの注文が集まる側が決まる');f('範囲の位置',s+'の下3分の1',p<1/3,R['範囲の位置']);f('範囲の位置',s+'の真ん中',(p>=1/3)&(p<=2/3),R['範囲の位置'])
    rg=(h.rolling(46).max()-l.rolling(46).min())/N;f('荒さ','直前1日が広い',rg>1.25,'動いた直後は持ち高の整理が残る');f('荒さ','直前1日が狭い',rg<.75,'動かない間に注文がたまる');nr=(N/x)/(N/x).rolling(46*250,min_periods=46*120).median();f('荒さ','今の値幅が1年の中で広い',nr>1.15,'動いた直後は持ち高の整理が残る');f('荒さ','今の値幅が1年の中で狭い',nr<.87,'動かない間に注文がたまる')
    for a,b,s in((1080,1200,'アジア朝'),(1200,180,'アジア昼'),(180,500,'欧州'),(500,720,'米国午前'),(720,1010,'米国午後')): f('時間帯',s,((mi>=a)|(mi<b)) if a>b else ((mi>=a)&(mi<b)),'主に売買する人が時間帯で入れ替わる')
    for d in range(5): f('曜日','月火水木金'[d]+'曜',sd.dayofweek==d,'週末の持ち越しを避ける人と、週の初めに建て直す人がいる')
    dom=pd.Series(sd).groupby(sid.values).first();ym=dom.dt.to_period('M');fr=ym.groupby(ym).cumcount();bd=np.array([np.busday_count(a.date(),(a+pd.offsets.MonthEnd(0)).date()+pd.Timedelta('1D')) for a in dom]);f('月の中','月初3日',fr.values[sid]<3,'年金などの入金と配分の直しは月の変わり目に集まる');f('月の中','月末3日',bd[sid]<=3,R['月の中'])
    gp=sid.values;do=x.groupby(gp).transform('first');dc=x.groupby(gp).last();dh,dl=h.groupby(gp).max(),l.groupby(gp).min();pc,ph,pl,pp=[v.shift().values[gp] for v in(dc,dh,dl,dc.shift())];up(x-do,'当日','当日の始まりより','当日に建てた人の損益の向き');up(pd.Series(pc-pp),'前日','前日','前日に建てた人が含み益か');cl=(pc-pl)/(ph-pl);f('前日','前日の引けが高値圏',cl>.8,'引けまで買いが続いたか、利食いが出たかで翌日の在庫が変わる');f('前日','前日の引けが安値圏',cl<.2,R['前日']);w=(ph-pl)/N;f('前日','前日が広い',w>1.3,R['前日']);f('前日','前日が狭い',w<.7,R['前日'])
    mk={}
    for c,s in(('xagusd','銀'),('eurusd','ユーロ'),('audusd','豪ドル'),('usdjpy','ドル円'),('lightcmdusd','原油'),('usa500idxusd','米国株')):
        tt,v=hour(c);mk[s]=asof(tt,v.values,X.ms.values)
        for n,u in((23,'1日'),(115,'5日'),(460,'20日')): up(pd.Series(asof(tt,(v-v.shift(n)).values,X.ms.values)),s,f'{s}{u}',f'{s}を売買する資金の向き。金と同じ資金か、逃げ先としての金かを分ける')
    for nm,(c,lag) in {'実質10年':('DFII10',3),'2年':('DGS2',3),'期待インフレ':('T10YIE',3),'VIX':('VIXCLS',3),'GVZ':('GVZCLS',3),'広義のドル':('DTWEXBGS',7)}.items():
        v=pd.to_numeric(pd.read_csv(g.R+f'ext68/{c}.csv',index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna();ix=v.index+pd.offsets.BDay(lag);e=(ix-pd.Timestamp(0)).days.values*86400000+17*3600000
        for n in(5,20): d=v-v.shift(n);o=pd.Series(asof(e,d.values,X.ms.values,old=10*864e5));up(o,nm,f'{nm}{n}日',f'{nm}が動き続ける間、金を持つ費用や保険の需要が変わる')
    d1=x-x.shift();typ=d1.abs().groupby(mi).transform(lambda s:s.rolling(60,min_periods=40).mean().shift());z=d1/typ
    for k in(2.5,4): t('大きい足',f'普段の{k}倍の上げ',z>k,'急いだ買い手が1人で値段を動かした直後。残りの注文か、在庫を抱えた相手の戻しが続く');t('大きい足',f'普段の{k}倍の下げ',z<-k,'投げの売りが出た直後。残りの投げか、拾った買い手の戻しが続く')
    for n,s in((8,'4時間'),(46,'1日'),(230,'5日'),(920,'20日')):
        hi,lo=h.shift().rolling(n).max(),l.shift().rolling(n).min();a,b=x>hi,x<lo;a1,b1=a&~a.shift(fill_value=False),b&~b.shift(fill_value=False);t('抜け',s+'の高値を上へ',a1,'その間に売った人が全員含み損になり、買い戻しが出る');t('抜け',s+'の安値を下へ',b1,'その間に買った人が全員含み損になり、投げが出る')
        if n<900: ra,rb=(h>hi)&(x<hi)&(x<X.o),(l<lo)&(x>lo)&(x>X.o);t('抜けの失敗',s+'の高値を抜けて戻る',ra,'外側の損切りがこなされた後、続く買い手がいない');t('抜けの失敗',s+'の安値を割って戻る',rb,'外側の投げがこなされた後、続く売り手がいない')
    for m in range(0,1440,30):
        if not 1020<=m<1110: t('時計',f'{m//60:02d}:{m%60:02d}',mi==m,'決まった時刻に注文を出す人(値決め、開場、引け)がいる')
    for n,s in((46,'1日'),(230,'5日')): dv=(x-x.rolling(n).mean())/N;k=.8 if n<50 else 1.6;a=dv>k;b=dv<-k;t('平均からの離れ',s+'平均から上へ離れた',a&~a.shift(fill_value=False),'平均の買値から離れると、利食いできる人が増える');t('平均からの離れ',s+'平均から下へ離れた',b&~b.shift(fill_value=False),'平均の買値から離れると、投げる人が増える')
    a=(x>do);t('当日の始まりの交差','当日の始まりを上へ',a&~a.shift(fill_value=False),'当日の売り手が含み損に変わる');t('当日の始まりの交差','当日の始まりを下へ',~a&a.shift(fill_value=False),'当日の買い手が含み損に変わる')
    a=(x>ph);b=(x<pl);t('前日の高安',"前日の高値を上へ",a&~a.shift(fill_value=False),'前日の売り手の損切りが置かれる所');t('前日の高安',"前日の安値を下へ",b&~b.shift(fill_value=False),'前日の買い手の損切りが置かれる所')
    for k in(3,5): u=(d1>0).rolling(k).sum()==k;v=(d1<0).rolling(k).sum()==k;t('続く足',f'{k}本続けて上げ',u&~u.shift(fill_value=False),'分けて出している大口の買いが続いている印');t('続く足',f'{k}本続けて下げ',v&~v.shift(fill_value=False),'分けて出している大口の売りが続いている印')
    ag=pd.Series(mk['銀']);sz=lambda s,n:(s/s.shift(n)-1)/((s/s.shift(n)-1).abs().rolling(1380,min_periods=600).mean().shift());dd=sz(ag,8)-sz(x,8);a,b=dd>2,dd<-2;t('銀との差','4時間で銀が先に上げた',a&~a.shift(fill_value=False),'投機的な参加者が先に動き、金が追うか、銀だけの事情か');t('銀との差','4時間で銀が先に下げた',b&~b.shift(fill_value=False),R['銀との差']) if '銀との差' in R else None
    usd=pd.Series(mk['ユーロ']);de=sz(usd,8)-sz(x,8);a,b=de>2,de<-2;t('ドルとの差','4時間でドル安なのに金が遅れた',a&~a.shift(fill_value=False),'ドルの動きを金が織り込み終えていない');t('ドルとの差','4時間でドル高なのに金が残った',b&~b.shift(fill_value=False),'金だけを買う人がいる')
    gg=(x-x.shift())/N;t('窓',"休みの後に上で始まる",((X.gap>20)&(X.O-X.x>.15*N)).shift(fill_value=False),'休みの間の出来事を、開いた後に建て直す人がいる');t('窓',"休みの後に下で始まる",((X.gap>20)&(X.O-X.x<-.15*N)).shift(fill_value=False),'休みの間の出来事を、開いた後に建て直す人がいる')
    return F,T,R,sid.values
def pack(X,F,T,sid,bl,path):
    b=np.full(len(X),-1)
    for i,(_,a,c) in enumerate(bl): b[(X.ms>=pd.Timestamp(a).value//10**6)&(X.ms<pd.Timestamp(c).value//10**6)]=i
    lo,hi=[],[]
    for i in range(len(bl)): j=np.flatnonzero(b==i);lo.append(j[0]);hi.append(j[-1]+1)
    P={k:np.concatenate([v[a:c] for a,c in zip(lo,hi)]) for k,v in dict(ms=X.ms.values,O=X.O.values,x=X.x.values,N=X.N.values,st=X.st.values,cf=X.cf.values,sc=X.sc.values,b=b,day=X.ms.values//86400000).items()};P['F']=np.array([np.concatenate([v[a:c] for a,c in zip(lo,hi)]) for _,v in F.values()]);P['T']=np.array([np.concatenate([v[a:c] for a,c in zip(lo,hi)]) for _,v in T.values()]);np.savez_compressed(path,**P)
if __name__=='__main__':
    X=nodes();F,T,R,sid=build(X);pack(X,F,T,sid,BL,M+'select.npz');pack(X,F,T,sid,SE,M+'seal.npz');json.dump(dict(F=[[k,v[0]] for k,v in F.items()],T=[[k,v[0]] for k,v in T.items()],R=R),open(os.path.dirname(os.path.abspath(__file__))+'/parts.json','w'),ensure_ascii=False,indent=0)
    i=(X.ms>=pd.Timestamp('2015-04-01').value//10**6)&(X.ms<pd.Timestamp('2021-07-01').value//10**6);print('節目',len(X),'場面',len(F),'きっかけ',len(T));print('場面の割合',{k:round(float(v[1][i].mean()),2) for k,v in F.items()});print('きっかけの回数(以前6.25年)',{k:int(v[1][i].sum()) for k,v in T.items()})
    c=pd.Timestamp('2020-03-11 13:00').value//10**6;Y=nodes(c);A,B,_,_=build(Y);n=len(Y)-1;bad=[k for S,Z in((F,A),(T,B)) for k in S if (S[k][1][:n]!=Z[k][1][:n]).any()];print('先読みの点検: 途中で切った計算と食い違う部品',bad)
