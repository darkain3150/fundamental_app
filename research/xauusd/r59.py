"""59巡目: 候補を、使っていない期間(2021-07〜2022-12、2026-12)に当てる。決めごとは TICK_RESULTS.md"""
import os,re,glob,html,numpy as np,pandas as pd,rb_sig as g,r57
R=g.R;N_=R+'new/'
def bars(tag):
    r=lambda k:pd.concat([pd.read_csv(f) for f in sorted(glob.glob(N_+k))]).drop_duplicates('timestamp').set_index('timestamp').sort_index();b,a=r(f'x{tag}b*.csv'),r(f'x{tag}a*.csv');i=b.index.intersection(a.index);print(tag,'Bid',len(b),'Ask',len(a),'両方',len(i));b,a=b.loc[i],a.loc[i]
    flat=((b.high==b.low)&(a.high==a.low)).values;c=np.cumsum(np.r_[True,flat[1:]!=flat[:-1]]);n=np.bincount(c)[c];k=~(flat&(n>=30));print('  動きのない30分以上の並びを除く',int((~k).sum()));b,a=(b[k]*1000).round(),(a[k]*1000).round();t=b.index.values
    m=(a+b)/2;D=pd.DataFrame(dict(k=t//300000,t0=t,bo=b.open.values,ao=a.open.values,bh=b.high.values,bl=b.low.values,bc=b.close.values,mc=m.close.values,mh=m.high.values,ml=m.low.values,sp=(a.close-b.close).values));return D.groupby('k').agg(t0=('t0','first'),bo=('bo','first'),ao=('ao','first'),bh=('bh','max'),bl=('bl','min'),bc=('bc','last'),mc=('mc','last'),mh=('mh','max'),ml=('ml','min'),sp=('sp','mean')).reset_index()
def ev21():
    o=[]
    for n,s in(('CPI','CPIAUCSL'),('NFP','PAYEMS'),('PCE','PCEPILFE')): o+=[(n,pd.Timestamp(d)+pd.Timedelta('15h30min')) for d in set(re.findall(r'202[12]-\d\d-\d\d',open(R+f'probe/alf_{s}.html').read()))]
    x=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(R+'probe/fomc.html').read())));mon={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
    for y in(2021,2022):
        b=x[x.index(f'{y} FOMC Meetings'):];k=re.search(r'20\d\d FOMC Meetings',b[10:]);b=b[:k.start()+10]
        for m,a,c in re.findall(r'\b((?:[A-Z][a-z]+/)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*) (\d+)-(\d+)\*? Statement',b): o.append(('FOMC',pd.Timestamp(y,mon[m.split('/')[-1][:3]],int(c))+pd.Timedelta('21h')))
    E=pd.DataFrame(o,columns=['n','t']);print(pd.crosstab(E.n,E.t.dt.year).to_string());return E
def nights(ms,dff):
    n=(g.ny(ms)+pd.Timedelta('7h')).normalize();d=n.values.astype('datetime64[D]').astype(int);return np.where(np.r_[False,d[1:]!=d[:-1]],np.where(np.r_[0,n.dayofweek[:-1]]==2,3,1),0),dff.reindex(n).values,n
def play(F,ms,w,st,dff,a,b,add=0.,v=16.):
    i=(ms>=pd.Timestamp(a).value//10**6)&(ms<pd.Timestamp(b).value//10**6);nt,rt,_=nights(ms[i],dff);assert np.isfinite(rt).all(),'金利の欠け';C=F.bc.values[i].astype(float);out=np.zeros(i.sum());x=[F[k].values[i].astype(float) for k in('bo','bh','bl')]
    z=r57.life(w[i],*x,C,C*(rt+add)/100,st[i],ms[i]//86400000,nt,v,0.,200.,out);nx=np.r_[x[0][1:],C[-1]]
    q=out*(nx-x[0])*r57.K-np.abs(np.diff(out,prepend=0))*200*r57.K-np.r_[0,np.maximum(out[:-1],0)*(C*(rt+add)/100)[:-1]]*r57.K*nt/365
    s=pd.Series(q,index=pd.to_datetime(ms[i],unit='ms'));return z,s
def raw(F,ms,w,st,dff,a,b,cost=200.,fin=1.):
    """口座の決まりを通さない、同じ大きさのままの損益(年率シャープ)"""
    from r47 import walk
    i=(ms>=pd.Timestamp(a).value//10**6)&(ms<pd.Timestamp(b).value//10**6);nt,rt,_=nights(ms[i],dff);x=[F[k].values[i].astype(float) for k in('bo','bh','bl','bc')];r,_,o=walk(w[i],*x,st[i],cost);r=r-fin*np.r_[0,np.maximum(o[:-1],0)*x[3][:-1]]*nt*np.nan_to_num(np.r_[0,rt[:-1]])/36500
    y=pd.Series(r).groupby(pd.to_datetime(ms[i]//86400000,unit='D')).sum();y=y[y.index.weekday<5];return round(float(y.mean()/y.std()*252**.5),2)
if __name__=='__main__':
    dff=pd.concat([pd.read_csv(N_+'dff21.csv',index_col=0,parse_dates=True).iloc[:,0],pd.read_csv(R+'ext/DFF.csv',index_col=0,parse_dates=True).iloc[:,0]]);dff=dff[~dff.index.duplicated()].sort_index()
    f=lambda z:dict(到達=int(z[0]),失格=int(z[1]),七に触れた=int(z[2]),最悪日=round(z[3],2),最低=round(z[4],2),含み損=round(z[5],2),売買=int(z[6]),守り=int(z[7]))
    print('--- 2021-07〜2022-12');E=ev21();F=bars('2[12]');F,ms,a,b,st,Z=g.build(False,F,sorted(glob.glob(N_+'j2[12].csv')),E.t);w=(a+b)/Z[5];s0='2021-10-01';e0='2023-01-01';ok=ms>=pd.Timestamp(s0).value//10**6;print('足',len(F),'形Aの持ち高がある足の割合',round((a[ok]!=0).mean(),3),'形B',round((b[ok]!=0).mean(),3),'スプレッド中央pips',F.sp.median()/100)
    print('年率シャープ 組・形A・形B',raw(F,ms,w,st,dff,s0,e0),raw(F,ms,a/Z[5],st,dff,s0,e0),raw(F,ms,b/Z[5],st,dff,s0,e0))
    print('費用0(金利だけ引く) 組・形A・形B',[raw(F,ms,x,st,dff,s0,e0,0.) for x in(w,a/Z[5],b/Z[5])],'費用も金利も0',raw(F,ms,w,st,dff,s0,e0,0.,0.),'値動き$',F.bc[ok].iloc[0]/1000,F.bc[ok].iloc[-1]/1000)
    for ad in(0.,2.): z,s=play(F,ms,w,st,dff,s0,e0,ad);print('上乗せ',ad,f(z),'月ごと%',s.groupby(s.index.to_period('M')).sum().round(1).to_dict() if ad==0 else '')
    print('--- 2026-12');F0=pd.concat(list(map(g.scan,g.FILES)));X=bars('26')
    q=X.merge(F0,on='k');print('11月の照合 5分足',len(q),'中値の終値の差pips 95%・最大',(abs(q.mc_x-q.mc_y)/100).quantile([.95,1]).round(2).tolist(),'高値',(abs(q.mh_x-q.mh_y)/100).quantile([.95,1]).round(2).tolist())
    F=pd.concat([F0,X[X.k>F0.k.max()]]).sort_values('k').reset_index(drop=True);F,ms,a,b,st,Z=g.build(False,F,sorted(glob.glob(R+'fx/usdjpy_*.csv'))+[N_+'j26.csv']);w=(a+b)/Z[5];W0=np.load(R+'rb_sig.npz')['w'];print('11月までの持ち高が前と同じか',float(abs(w[:len(W0)]-W0).max()));print('最後の足',g.ny(ms[-1:]))
    s0,e0='2026-12-02','2026-12-29 22:00';F['bh']=F.bh.fillna(F.mh);j=F.k.values>F0.k.max();G=F[j].reset_index(drop=True);print('年率シャープ(参考)',raw(G,ms[j],w[j],st[j],dff,s0,e0),'費用0',raw(G,ms[j],w[j],st[j],dff,s0,e0,0.),'形A・形B',raw(G,ms[j],a[j]/Z[5],st[j],dff,s0,e0),raw(G,ms[j],b[j]/Z[5],st[j],dff,s0,e0))
    for ad in(0.,2.): z,s=play(G,ms[j],w[j],st[j],dff,s0,e0,ad);print('上乗せ',ad,f(z),'損益%',round(s.sum(),2),s.groupby(s.index.normalize()).sum().round(2).to_dict() if ad==0 else '')
    print('終了')
