"""T042 ユーザー指定: 米国時間のティック出来高の急増後の買い。 --count は損益を見ない。
指定: 確定足の出来高が過去250本の上位20%、かつ50本平均+1.3標準偏差超、日付<28、月〜木、合図の足の始値が16:00〜22:59、次の足で買い、22:55決済、SL 4ATR、TP 2ATR。
補った値: 足(5/15/30/60分)、ATR14の単純平均、250本・50本は合図の足を含む、同時に1つ、短い日は最後の足の5分前に決済。足すのは R14 と N16 だけ。"""
from user_ch import *
v=dd.v.values.astype(float);day=t.normalize();mi=np.asarray(t.hour*60+t.minute);dc=np.r_[0,np.flatnonzero(day[1:]!=day[:-1])+1];de=np.r_[dc[1:],n]-1;lastm=mi[de];exd=pd.Series(np.where(lastm<22*60+55,lastm-5,22*60+55),day[dc]);xm=exd.reindex(day).values
TV={'5分':'5min','15分':'15min','30分':'30min','1時間':'1h'};dom=np.asarray(t.day);wd=np.asarray(t.weekday)
def vb(r):
    k=t.floor(r);cut=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];q=bars(r);q['v']=np.add.reduceat(v,cut);q['i']=cut;q['m']=np.asarray(k[cut].hour*60+k[cut].minute);q['d']=day[cut];q['wd']=wd[cut];q['dom']=dom[cut];return q
VB={k:vb(r) for k,r in TV.items()}
@njit(cache=True)
def play(o,h,l,c,ii,A,xm,mi,dn_,no,dl,sp,sl_,S_,T_):
    out=[];free=0;n=len(o);cn=np.zeros(4)
    for j in range(len(ii)):
        i=ii[j]
        if i>=n or dn_[i]!=dn_[ii[j]-1]: cn[1]+=1;continue
        i+=dl
        if i>=n or mi[i]>=xm[i]: cn[1]+=1;continue
        if no[i]: cn[2]+=1;continue
        if i<free: cn[3]+=1;continue
        cn[0]+=1;e=o[i]+sp+sl_;st=e-S_*A[j];tp=e+T_*A[j];k=i
        while True:
            if k>=n or dn_[k]!=dn_[i]: k-=1;x=c[k]-sl_;w=3.;break
            if mi[k]>=xm[k]: x=o[k]-sl_;w=3.;break
            if l[k]<=st: x=(min(o[k],st) if k>i else st)-sl_;w=1.;break
            if h[k]>=tp: x=tp;w=2.;break
            k+=1
        out.append((1.,i,k,e,x,S_*A[j],w));free=k+1
    return out,cn
DNN=pd.factorize(day)[0].astype(np.int64)
def sig(tf,atr=14,pct=True,z=True,me=True,fri=False,tod=False,base=False):
    q=VB[tf];pc=q.c.shift();A=(np.maximum(q.h,pc)-np.minimum(q.l,pc)).rolling(atr).mean();ok=(q.m>=960)&(q.m<1380)&A.notna()&((q.wd<=3)|(fri&(q.wd==4)))
    if me: ok&=q.dom<28
    if base: return q.nx.values[ok],A.values[ok]
    if tod:
        g=q.groupby('m').v;w=(q.v>g.transform(lambda s:s.shift().rolling(20).mean()+1.3*s.shift().rolling(20).std(ddof=0)));ok&=w
    else:
        if pct: ok&=q.v>=q.v.rolling(250).quantile(.8)
        if z: ok&=q.v>q.v.rolling(50).mean()+1.3*q.v.rolling(50).std(ddof=0)
    return q.nx.values[ok],A.values[ok]
def go(ii,A,delay=0,sp=.3,sl_=.05,S_=4.,T_=2.):
    r,cn=play(o,h,l,c,ii.astype(np.int64),A,xm.astype(float),mi.astype(np.int64),DNN,no,delay,sp,sl_,S_,T_);T=pd.DataFrame(r,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.出-T.入;T=T[dm[T.i]>=0].reset_index(drop=True);return T,np.bincount(dm[T.i],T.損益/T.R,ND),cn
POS={(a,b):i for i,(a,b) in enumerate(zip(DNN,mi))};D0=t[dc]
def shift(tf,k):
    ii,A=sig(tf);I=[];B=[]
    for i,a in zip(ii,A):
        if i>=n: continue
        p=POS.get((DNN[i]+k,mi[i]))
        if p is not None and p>0 and dom[p]<28 and wd[p]<=3 and DNN[p-1]==DNN[p]: I.append(p);B.append(a)
    s=np.argsort(I);return go(np.array(I)[s],np.array(B)[s])
if __name__=='__main__':
    tag=sys.argv[1] if len(sys.argv)>1 else ''
    if tag=='--count':
        for tf in TV:
            ii,A=sig(tf);T,D,cn=go(ii,A);h_=mi[ii[ii<n]]//60;d=T.k-T.i;yr=T.groupby(t[T.i].year).size().tolist()
            print(tf,'合図',len(ii),'約定/時間外/停止/保有中',cn.astype(int).tolist(),'範囲内',len(T),yr,'建てる時',pd.Series(h_).value_counts().sort_index().to_dict(),'保有中央分',d.median(),'持越し',int((day[T.i]!=day[T.k]).sum()),'SL中央$',round(T.R.median(),1),'出来高条件が残す割合%',round(len(ii)/len(sig(tf,base=True)[0])*100,1),'理由',T.理由.value_counts().to_dict())
        sys.exit()
    F={}
    for tf in TV:
        T,D,_=go(*sig(tf));F[tf]=(T,D);line(tf,T,D);w=T.損益>0;print('   決済 損切り/利確/時刻',[int((T.理由==z).sum()) for z in(1,2,3)],'最大勝/負pips',round(T.損益.max()*10),round(T.損益.min()*10),'時刻決済の平均pips',round(T.損益[T.理由==3].mean()*10,1))
        g=lambda **a:(lambda q:f'{len(q[0])}回 {q[1].sum():.1f}R')(go(*sig(tf,**a)));u_=lambda **a:(lambda q:f'{q[1].sum():.1f}R')(go(*sig(tf),**a))
        print('   費用0',u_(sp=0.,sl_=0.),'1分遅れ',u_(delay=1),'ATR10',g(atr=10),'ATR20',g(atr=20),'| 上位20%なし',g(pct=False),'1.3σなし',g(z=False),'月末も',g(me=False),'金曜も',g(fri=True),'出来高条件なし',g(base=True),'同じ時刻20日比',g(tod=True))
        r1=lambda q:q[1].sum()/len(q[0]);X=[shift(tf,k) for k in(-23,-17,-13,-9,-6,-4,5,8,11,16,21)];v_=[round(r1(x),3) for x in X];me_=r1((T,D));print('   1回あたりR 実際',round(me_,3),'出来高条件なし',round(r1(go(*sig(tf,base=True))),3),'別の日へずらし11通り',[float(x) for x in v_],'実際以上',sum(x>=me_ for x in v_))
    for tf in TV:
        for nm,a in(('1%',(.01,0.)),('0.5%',(.005,0.))):
            m,L_,p,dd_,wd_,wy,k,cl=account(F[tf][0],*a);print('口座',tf,nm,{0:'完走',1:'失格 日次5%',2:'失格 全体10%'}[wy],str(t[min(k,n-1)])[:10],'月',len(m),'2%達成',int((m>=.02).sum()),'マイナス',int((m<0).sum()),'月平均%',round(m.mean()*100,2),'MaxDD%',round(dd_*100,1),'1日最大損失%',round(wd_*100,1),'lot中央',round(np.median(L_),2))
    why.write('user_vol',[why.report(f'出来高急増後の買い {tf}',why.norm_(pd.Series(F[tf][1],DS))) for tf in TV],' user_vol.py。')
