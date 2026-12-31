"""T043 ユーザー指定: H1のレンジブレイク。損切り=レンジの反対側±バッファー×ATR、利確=リスク×RR、同時1建玉、固定ロット、任意のフィルター。 --count は損益を見ない。
フィルターの境目は、損益を見る前の点検で出た合図の時の分布の中央・3分の1に合わせた。
主の値(損益を見る前に決めた。指定になかった値): レンジ20本、バッファー0.5、RR2、ATR14(単純平均)、ADX14・CCI20・バンド20本2σ、時間帯は建てる時刻が10:00〜19:59。足すのは R14 と N16 だけ。スプレッドは固定3pips(Askのデータがない)。"""
from user_ch import *
Q=BR['1時間'];C_,H_,L_=Q.c,Q.h,Q.l;pc=C_.shift();TR=np.maximum(H_,pc)-np.minimum(L_,pc);A=TR.rolling(14).mean()
wl=lambda x:x.ewm(alpha=1/14,adjust=False).mean();u1,d1=H_.diff(),-L_.diff();pD=wl(u1.where((u1>d1)&(u1>0),0.));mD=wl(d1.where((d1>u1)&(d1>0),0.));ADX=wl((pD-mD).abs()/(pD+mD)*100).where(np.arange(len(Q))>100)
tp_=(H_+L_+C_)/3;mt=tp_.rolling(20).mean();CCI=(tp_-mt)/(.015*tp_.rolling(20).apply(lambda z:np.abs(z-z.mean()).mean(),raw=True))
BW=4*C_.rolling(20).std(ddof=0)/C_.rolling(20).mean()*100;AP=A/C_*100
MA={k:C_.ewm(span=k,adjust=False).mean().where(np.arange(len(Q))>=k) for k in(50,100,200)}
NX=Q.nx.values;en_=np.where(NX<n,ENT[np.minimum(NX,n-1)],n+9);hr_=np.where(NX<n,np.asarray(t.hour)[np.minimum(NX,n-1)],-1);A_=A.values;c_=C_.values
RG={k:(H_.shift().rolling(k).max().values,L_.shift().rolling(k).min().values) for k in(5,10,20,40,60,80)}
@njit(cache=True)
def play(o,h,l,c,en,s,lo,up,A,buf,RR,dm,nd,no,dl,sp,sl_):
    T=[];D=np.zeros(nd);free=0;n=len(o);cn=np.zeros(4)
    for j in range(len(s)):
        if s[j]==0: continue
        cn[0]+=1;i=en[j]+dl;g=s[j]
        if i<free: cn[1]+=1;continue
        if i>=n: continue
        if no[i]: cn[2]+=1;continue
        e=o[i]+sp+sl_ if g>0 else o[i]-sl_;st=lo[j]-buf*A[j] if g>0 else up[j]+buf*A[j];R=g*(e-st)
        if not(R>0) or (o[i]<=st if g>0 else o[i]+sp>=st): cn[3]+=1;continue
        tp=e+g*RR*R;k=i;mk=e;f=0. if g>0 else sp;w=0.
        while True:
            if (l[k]<=st if g>0 else h[k]+sp>=st): x=((min(o[k],st) if g>0 else max(o[k]+sp,st)) if k>i else st)-g*sl_;w=1.;break
            if (h[k]>=tp if g>0 else l[k]+sp<=tp): x=tp;w=2.;break
            if k==n-1: x=c[k]+f;w=5.;break
            if dm[k+1]!=dm[k]:
                if dm[k]>=0: D[dm[k]]+=g*(c[k]+f-mk)/R
                mk=c[k]+f
            k+=1
        if dm[k]>=0: D[dm[k]]+=g*(x-mk)/R
        T.append((float(g),i,k,e,x,R,w));free=k+1
    return T,D,cn
def run(rb=20,buf=.5,rr=2.,hrs=(10,20),ap=None,adx=None,cci=None,ma=None,bw=None,delay=0,sp=.3,sl_=.05,raw=False):
    up,lo=RG[rb];b=c_>up;s=c_<lo;ok=np.isfinite(A_)&np.isfinite(up)
    if hrs: ok&=(hr_>=hrs[0])&(hr_<hrs[1])
    for v,r in((AP,ap),(ADX,adx),(BW,bw)):
        if r: ok&=(v.values>=r[0])&(v.values<=r[1])
    if cci is not None: b=b&(CCI.values>=cci);s=s&(CCI.values<=-cci)
    if ma: m=MA[ma];up_=(m>m.shift()).values;dn_=(m<m.shift()).values;b=b&up_;s=s&dn_
    sg=np.where(b&ok,1,np.where(s&ok,-1,0));T,D,cn=play(o,h,l,c,en_,sg,lo,up,A_,buf,rr,dm,ND,no,delay,sp,sl_)
    if raw: return np.array(T,float).reshape(-1,7),D
    T=pd.DataFrame(T,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D,cn
yr=DS.year.values;Y=lambda D:[round(float(D[yr==z].sum()),1) for z in(2023,2024,2025)]
qz=lambda v,m:[round(float(x),3) for x in np.nanquantile(v[m],[0,.33,.5,.67,1])]
if __name__=='__main__':
    if '--count' in sys.argv:
        T,D,cn=run();d=T.k-T.i;print('合図/保有中/停止/不成立',cn.astype(int).tolist(),'約定',len(T),T.groupby(t[T.i].year).size().tolist(),'買/売',(T.側>0).sum(),(T.側<0).sum(),'SL中央$',round(T.R.median(),1),'最大$',round(T.R.max(),1),'保有中央h',round(d.median()/60,1),'最長日',round(d.max()/1380,1),'5日超',int((d>6900).sum()),'理由',T.理由.value_counts().to_dict(),'二重',int((T.i.values[1:]<T.k.values[:-1]).sum()))
        for k in RG: T,_,cn=run(rb=k);print('レンジ',k,'合図',int(cn[0]),'約定',len(T))
        sgm=(c_>RG[20][0])|(c_<RG[20][1]);sgm&=(hr_>=10)&(hr_<20)
        for nm,v in(('ATR%',AP),('ADX',ADX),('BB幅%',BW),('|CCI|',CCI.abs())):
            print(nm,'合図の時の最小/33/50/67/最大',qz(v.values,sgm),'年別中央',[round(float(np.nanmedian(v.values[sgm&(np.asarray(t[np.minimum(NX,n-1)].year)==z)])),2) for z in(2023,2024,2025)])
        sys.exit()
    T,D,_=run();line('主の値',T,D);print('  決済 損切り/利確/終わり',[int((T.理由==z).sum()) for z in(1,2,5)])
    for nm,s in(('買い',1),('売り',-1)): q=T[T.側==s].reset_index(drop=True);line('  '+nm,q,np.bincount(dm[q.k],q.損益/q.R,ND))
    P_=lambda nm,**a:(lambda q:print(f'{nm} | {len(q[0])}回 勝率{(q[0].損益>0).mean()*100:.1f}% PF{q[0].損益[q[0].損益>0].sum()/-q[0].損益[q[0].損益<=0].sum():.2f} 年別R{Y(q[1])} 計{q[1].sum():.1f}'))(run(**a))
    for nm,a in {'費用0':dict(sp=0.,sl_=0.),'1分遅れ':dict(delay=1),'時間帯なし':dict(hrs=None)}.items(): P_(nm,**a)
    print('レンジ×バッファー×RR');W=[]
    for rb in RG:
        for bf in(0.,.5,1.):
            for rr in(1.,1.5,2.,3.,4.): r,D1=run(rb,bf,rr,raw=True);W.append((rb,bf,rr,len(r),(r[:,6]==2).mean()*100,100/(1+rr),*Y(D1),D1.sum(),why.sh(pd.Series(D1,DS))))
    W=pd.DataFrame(W,columns='レンジ バッファー RR 回数 利確% 分岐% y23 y24 y25 計 シャープ'.split());W.round(2).to_csv('user_rb_grid.csv',index=False);print('90通り 黒字',int((W.計>0).sum()),'3年とも黒字',int(((W.y23>0)&(W.y24>0)&(W.y25>0)).sum()),'計の中央',round(W.計.median(),1),'最大シャープ',round(W.シャープ.max(),2));print(W.pivot_table(index='レンジ',columns='RR',values='計').round(1).to_string());print(W.sort_values('シャープ').tail(5).round(2).to_string(index=False))
    print('フィルター1つずつ')
    for nm,a in {'ATR% 0.24以下':dict(ap=(0,.24)),'ATR% 0.24以上':dict(ap=(.24,9)),'ADX 25以上':dict(adx=(25,100)),'ADX 25以下':dict(adx=(0,25)),'ADX 15〜35':dict(adx=(15,35)),'CCI 100以上':dict(cci=100),'CCI 200以上':dict(cci=200),'MA50の向き':dict(ma=50),'MA100の向き':dict(ma=100),'MA200の向き':dict(ma=200),'BB幅 1.0%以下':dict(bw=(0,1.)),'BB幅 1.0%以上':dict(bw=(1.,99))}.items(): P_(nm,**a)
    # 組み合わせ: 2年で選び、残り1年で確かめる
    g=np.random.default_rng(43);X=[]
    pick=lambda *v:v[g.integers(len(v))]
    for _ in range(1500):
        a=dict(rb=int(pick(*RG)),buf=pick(0.,.5,1.),rr=pick(1.,1.5,2.,3.,4.),ap=pick(None,None,(0,.2),(0,.27),(.15,.35),(.2,9),(.27,9)),adx=pick(None,None,(0,25),(0,35),(15,35),(20,100),(25,100)),cci=pick(None,None,100,150,200),ma=pick(None,None,50,100,200),bw=pick(None,None,(0,1.),(0,1.5),(.5,2),(1.,99),(1.5,99)));X.append((a,run(raw=True,**a)))
    DM=np.array([x[1][1] for x in X]);sh_=lambda D,m:D[:,m].mean(1)/np.maximum(D[:,m].std(1),1e-9)*252**.5
    for z in(2025,2024,2023):
        m=yr==z;nt=np.array([(np.isin(np.asarray(t[np.minimum(x[1][0][:,1].astype(int),n-1)].year),[2023,2024,2025])&(np.asarray(t[np.minimum(x[1][0][:,1].astype(int),n-1)].year)!=z)).sum() if len(x[1][0]) else 0 for x in X]);u_=nt>=60;si=np.where(u_,sh_(DM,~m),-9);top=np.argsort(-si)[:20];so=sh_(DM,m)
        print(f'確かめる年{z} 選ぶ対象{u_.sum()} 選んだ20組: 選ぶ2年のシャープ中央{np.median(si[top]):.2f} → 残り1年 {np.median(so[top]):.2f}(合計R中央 {np.median(DM[top][:,m].sum(1)):.1f}、黒字{int((DM[top][:,m].sum(1)>0).sum())}/20) 対象全体の残り1年 {np.median(so[u_]):.2f}(黒字{(DM[u_][:,m].sum(1)>0).mean()*100:.0f}%) 1番の組 {si[top[0]]:.2f}→{so[top[0]]:.2f}',X[top[0]][0])
    ok=[i for i in range(len(X)) if len(X[i][1][0])>=60];cand=[i for i in ok if why.brief(why.norm_(pd.Series(DM[i],DS)).loc['2023-07-01':])['候補']];print('組み合わせ1500 うち60回以上',len(ok),'3年とも黒字',int(sum(min(Y(DM[i]))>0 for i in ok)),'全期間を見た口座判定で通る組',len(cand),[why.gate(why.norm_(pd.Series(DM[i],DS)).loc['2023-07-01':])['候補'] for i in cand[:20]])
    for nm,lot in(('固定0.05lot',.05),('固定0.1lot',.1),('固定0.2lot',.2)):
        m,Lz,p,dd_,wd_,wy,k,cl=account(T,0.,lot);print('口座',nm,{0:'完走',1:'失格 日次5%',2:'失格 全体10%'}[wy],str(t[min(k,n-1)])[:10],'月',len(m),'2%達成',int((m>=.02).sum()),'マイナス',int((m<0).sum()),'月平均%',round(m.mean()*100,2),'MaxDD%',round(dd_*100,1),'1日最大損失%',round(wd_*100,1),'1回の最大リスク%',round(T.R.max()*lot*15000/1e5,1))
    why.write('user_rb',[why.report('H1レンジブレイク(主の値)',why.norm_(pd.Series(D,DS)))],' user_rb.py。');T.to_csv('user_rb_trades.csv',index=False)
