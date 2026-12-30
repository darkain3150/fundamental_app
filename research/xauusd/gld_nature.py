"""F001: GLD保有量の性質に沿った再点検。2026年は使わない。GLD自身の終値(公式アーカイブ)で長期も参照する。"""
from port import *
g=pd.read_excel(S+'ext/gldh.bin',sheet_name='US GLD Historical Archive'); g.index=pd.to_datetime(g['Date'],format='%d-%b-%Y')
t=pd.to_numeric(g['Tonnes of Gold'],errors='coerce');p=pd.to_numeric(g['Closing Price'],errors='coerce')
x=pd.concat([t,p],axis=1,keys=['t','p']).dropna()[:'2025-12-31'];f=np.log(x.t).diff();r=np.log(x.p).diff()
print('1) 水準: 年末の保有トンとGLD価格');print(x.groupby(x.index.year).last().loc[2019:].round(1).T.to_string())
print('2) どちらが先か: corr(その日の保有量変化, k日ずらした値動き)  k<0=過去の値動き')
for a,b in (('2010','2022'),('2023','2024'),('2025','2025')):
    print(a,b,{k:round(f[a:b].corr(r.shift(-k)[a:b]),3) for k in (-5,-3,-2,-1,0,1,2,3,5)},'se',round(len(f[a:b])**-.5,3))
    R20=x.p.pct_change(20);F20=x.t.pct_change(20);print('   20日: 過去20日の値動きと',round(F20[a:b].corr(R20.shift(20)[a:b]),2),'同時',round(F20[a:b].corr(R20[a:b]),2),'先の20日',round(F20[a:b].corr(R20.shift(-20)[a:b]),2))
print('3) 局面×保有量: 先20日の値動き%(平均/最大下落の平均), 公表遅れ1営業日を考慮')
tr=np.sign(x.p-x.p.rolling(50).mean()).shift(1);fl=np.sign(x.t.pct_change(20)).shift(1)
fw=x.p.shift(-20)/x.p-1; mn=x.p[::-1].rolling(20).min()[::-1].shift(-1)/x.p-1
for a,b in (('2010','2022'),('2023','2024'),('2025','2025')):
    o=[]
    for T,F,n in ((1,1,'上昇+流入'),(1,-1,'上昇+流出'),(-1,1,'下落+流入'),(-1,-1,'下落+流出')):
        m=(tr==T)&(fl==F);m=m[a:b];z=fw[a:b][m].dropna();o.append(f'{n} {z.mean()*100:.2f}/{mn[a:b][m].mean()*100:.2f} (独立標本≒{len(z)/20:.0f})')
    print(a,b,' | '.join(o))
print('4) 前回のフィルター検査で検出できる最小差(5%水準・検出力80%) 単位R')
A=Data('2025-12-31 23:59');e=signals(A);D=A.D
s=t.dropna().pct_change(20);s.index=s.index+pd.Timedelta(days=2);s=s[~s.index.duplicated(keep='last')].reindex(D.index,method='ffill',limit=5)
for c in ('C1','C2L','C3','C4'):
    q=e[e.s==c];b=A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi);day=pd.DatetimeIndex(b.t).normalize();k=np.sign(s.reindex(day).values)*b.d.values;m=day.year<2025
    n1,n2=((k>0)&m).sum(),((k<0)&m).sum();sd=b.R[m].std();print(c,'n',n1,n2,'平均R %.3f'%b.R[m].mean(),'検出可能な最小差 %.2f'%(2.8*sd*np.sqrt(1/n1+1/n2)))
