"""T012 検証のみ(採用はユーザー判断): 銀・ドル円の当日の流れ、金と銀の差。銀・円の往復コストは指定がないので、値幅(20日ATR)に対する割合で水準別に示す。金の往復0.4$は2023〜2025年の平均でATRの約1%。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from eng import *
    from events import events,blocked
s1=lambda x:x.mean()/x.std()*252**.5 if x.std()>0 else 0
A=Data('2025-12-31 23:59');days=A.D.index[A.D.index>='2023-01-20'];ev=events();N=len(days);yr=days.year.values
ms=np.arange(180,1411,30);G={};E_={};AT={};PC={};PP={}
for k,f in(('金','XAUUSD'),('銀','XAGUSD'),('円','USDJPY')):
    u=pd.read_parquet(S+f+'_u.pq').set_index('srv');u=u[~u.index.duplicated()][:'2025-12-31 23:59'];dd=u.groupby(u.index.normalize()).agg(h=('h','max'),l=('l','min'),c=('c','last'));tr=np.maximum(dd.h,dd.c.shift())-np.minimum(dd.l,dd.c.shift());at=(tr/dd.c.shift()).rolling(20,min_periods=10).mean().shift()
    g=lambda off,me:u.o.reindex(pd.DatetimeIndex((days.values[:,None]+pd.to_timedelta(ms+off,unit='m').values[None,:]).ravel()),method=me,tolerance=pd.Timedelta('10min')).values.reshape(N,-1)
    G[k],E_[k]=g(0,'ffill'),g(1,'bfill');AT[k]=at.reindex(days).values;PC[k]=dd.c.shift().reindex(days).values;PP[k]=dd.c.shift(2).reindex(days).values
print('金のコスト/ATR',np.nanmean(.4/(AT['金']*PC['金'])).round(4))
mv={k:(G[k]/PC[k][:,None]-1)/AT[k][:,None] for k in G};fr={k:np.diff(np.log(E_[k]),axis=1)/AT[k][:,None] for k in G};blk=np.array([blocked((days+pd.Timedelta(minutes=int(x)+1)).values,ev) for x in ms]).T
def sim(sig,ret,cost):
    """sig=(日×時刻)の持ち高。9:00以降、差0.25超で変更、引けで0。"""
    p=np.zeros((N,len(ms)-1));c=np.zeros(N);cs=np.zeros(N);x=np.nan_to_num(sig)
    for j in range(len(ms)-1):
        n=x[:,j] if ms[j]>=540 else np.zeros(N);n=np.where((np.abs(n-c)>.25)&~(blk[:,j]&(np.abs(n)>np.abs(c))),n,c);cs+=np.abs(n-c)*cost/2;c=n;p[:,j]=c
    return (p*np.nan_to_num(ret)).sum(1)-cs-np.abs(c)*cost/2
sg={}
for k in G: sg[k+' 前日終値から±0.6超',k]=np.where(np.abs(mv[k])>.6,np.sign(mv[k]),0);sg[k+' 連続',k]=np.clip(1.5*mv[k],-1,1)
rv=mv['銀']-mv['金'];rs=(fr['銀']-fr['金'])
for a in(.4,.8): sg[f'銀−金の差 {a}超を追う','差']=0;sg.pop((f'銀−金の差 {a}超を追う','差'));sg[f'差{a}超を追う','差']=np.where(np.abs(rv)>a,np.sign(rv),0);sg[f'差{a}超の戻り','差']=np.where(np.abs(rv)>a,-np.sign(rv),0)
fr['差']=rs;O={}
for (nm,k),x in sg.items():
    o=f'{nm:18s}'
    for c in(0,.01,.02,.04): r=sim(x,fr[k],c*(2 if k=='差' else 1));O[nm,c]=r;o+=f' | {c*100:.0f}%: '+' '.join(f'{s1(r[yr==y]):+.2f}' for y in(2023,2024,2025))
    print(o)
X=pd.DataFrame({k:O[k,.01] for k in('金 前日終値から±0.6超','銀 前日終値から±0.6超','円 前日終値から±0.6超')},days);print(X.corr().round(2).to_string());print('3銘柄の流れ(コスト1%) シャープ',{y:round(s1(X.sum(axis=1)[yr==y]),2) for y in(2023,2024,2025)},round(s1(X.sum(axis=1)),2))
