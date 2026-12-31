"""60巡目: 候補1の利益を「上げに乗った分」と「決まりの分」に分ける。2015〜2021年にも当てる。決めごとは TICK_RESULTS.md"""
import re,glob,html,numpy as np,pandas as pd,rb_sig as g,r59
from numba import njit
R=g.R;OLD=R+'old/'
def ev_old():
    o=[]
    for n,s in(('CPI','CPIAUCSL'),('NFP','PAYEMS'),('PCE','PCEPILFE')): o+=[(n,pd.Timestamp(d)+pd.Timedelta('15h30min')) for d in set(re.findall(r'20(?:1[5-9]|20)-\d\d-\d\d',open(R+f'probe/alf_{s}.html').read()))]
    M={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
    for y in range(2015,2021):
        x=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(f'{OLD}fomc{y}.html').read())))
        for m,a,c in set(re.findall(rf'([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d+)-(\d+) Meeting - {y}',x)): o.append(('FOMC',pd.Timestamp(y,M[m.split('/')[-1][:3]],int(c))+pd.Timedelta('21h')))
    E=pd.DataFrame(o,columns=['n','t']);T=pd.crosstab(E.n,E.t.dt.year);print(T.to_string());assert T.loc['FOMC'].tolist()==[8,8,8,8,8,7],'FOMCの回数'   # 2020年3月は予定外の会合と中止で7回
    return pd.concat([E,r59.ev21()])
def width(F):
    d=(g.ny(F.k.values*g.FIVE)+pd.Timedelta('6h59min')).normalize();D=F.assign(d=d).groupby('d').agg(h=('mh','max'),l=('ml','min'),c=('mc','last'));p=D.c.shift()
    return (np.maximum(D.h,p)-np.minimum(D.l,p)).rolling(20).mean().shift().reindex(d).values
@njit
def run(w,O,C,ST,cost,fin):
    n=len(C);r=np.zeros(n);p=0.
    for i in range(n):
        r[i]=p*(O[i]-C[i-1])-max(p,0.)*fin[i] if i else 0.
        t=w[i]
        if ST[i]: t=np.sign(p)*min(abs(p),abs(t)) if t*p>0 else 0.
        r[i]-=cost[i]*abs(t-p);p=t;r[i]+=p*(C[i]-O[i])
    return r
def daily(r,ms): y=pd.Series(r).groupby(pd.to_datetime(ms//86400000,unit='D')).sum();return y[y.index.weekday<5]
def show(tag,F,ms,P,st,N,dff,a,b,cN,years=False):
    i=(ms>=pd.Timestamp(a).value//10**6)&(ms<pd.Timestamp(b).value//10**6);nt,rt,_=r59.nights(ms[i],dff);assert np.isfinite(rt).all(),'金利の欠け';O,C=[F[k].values[i].astype(float) for k in('bo','bc')];fin=np.r_[0,(C*rt)[:-1]]*nt/36500;m=ms[i];n_=i.sum()
    print(f'{tag} {a}〜{b} 値段 {C[0]/1000:.0f}→{C[-1]/1000:.0f}$  往復費用÷20日の値幅% {np.nanmean(400/N[i])*100:.2f}')
    for nm,w in P.items():
        x=w[i].astype(float);z=daily(run(x,O,C,st[i],np.full(n_,200.),fin),m);z0=daily(run(x,O,C,st[i],np.zeros(n_),fin),m);zs=daily(run(x,O,C,st[i],cN*np.nan_to_num(N[i]),fin),m);h=daily(run(np.full(n_,x.mean()),O,C,np.zeros(n_,bool),np.zeros(n_),fin),m)
        k=252**.5/z.std();f=lambda y:round(float(y.mean()*k),2);print(f'   {nm} 費用後 {f(z)} = 乗った分 {f(h)} + 決まりの分 {f(z-h)} | 費用0 {f(z0)} 値幅に合わせた費用 {f(zs)} | 買いの割合 {(x>0).mean():.2f} 売り {(x<0).mean():.2f}')
        if years: print('      費用0の年ごと',{int(y):f(q) for y,q in z0.groupby(z0.index.year)},'費用後',{int(y):f(q) for y,q in z.groupby(z.index.year)})
if __name__=='__main__':
    dff=pd.concat([pd.read_csv(p,index_col=0,parse_dates=True).iloc[:,0] for p in(OLD+'dff.csv',R+'new/dff21.csv',R+'ext/DFF.csv')]);dff=dff[~dff.index.duplicated(keep='last')].sort_index()
    pack=lambda a,b,Z:{'組':(a+b)/Z[5],'形A':a/Z[5],'形B':b/Z[5]}
    F=pd.concat(list(map(g.scan,g.FILES))).sort_values('k').reset_index(drop=True);z=np.load(R+'rb_sig.npz');ms=z['ms'];assert (F.k.values*g.FIVE==ms).all();N=width(F);ok=ms>=pd.Timestamp('2023-02-01').value//10**6;cN=float(np.nanmean(200/N[ok]));P={'組':z['w'],'形A':z['a'],'形B':z['b']}
    for t,a,b in(('最後','2023-01-31','2024-07-01'),('選1','2024-07-01','2025-07-01'),('確1','2025-07-01','2026-01-01'),('選2','2026-01-01','2026-08-01'),('確2','2026-08-01','2026-12-01'),('全','2023-01-31','2026-12-01')): show(t,F,ms,P,z['st'],N,dff,a,b,cN,t=='全')
    E=ev_old()
    F=r59.bars('2[12]');F,ms,a,b,st,Z=g.build(False,F,sorted(glob.glob(R+'new/j2[12].csv')),E.t);show('59巡目の期間',F,ms,pack(a,b,Z),st,width(F),dff,'2021-10-01','2023-01-01',cN)
    r59.N_=OLD;import os
    for q in glob.glob(OLD+'x[ab]20*.csv'): y=q[-9:-4];s=q[-10];l=f'{OLD}x{y}{s}.csv';os.path.exists(l) or os.symlink(q,l)     # r59.bars の名前に合わせる
    F=r59.bars('20[12]*');F,ms,a,b,st,Z=g.build(False,F,sorted(glob.glob(OLD+'j20*.csv')),E.t);print('足',len(F),'スプレッド中央pips',F.sp.median()/100,'年ごとの足',F.groupby(g.ny(ms).year).size().to_dict())
    show('新しい期間',F,ms,pack(a,b,Z),st,width(F),dff,'2015-04-01','2021-07-01',cN,True)
    for y0,y1 in(('2015-04-01','2019-01-01'),('2019-01-01','2021-07-01')): show('  内訳',F,ms,pack(a,b,Z),st,width(F),dff,y0,y1,cN)
    print('終了')
