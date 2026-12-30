"""T002 2023〜2025年の指標・FOMC・地政学リスク指数の検査。引数: なし"""
import re,html
from regime import *
import warnings;warnings.simplefilter('ignore')
R_=[]
for n,s in(('CPI','CPIAUCSL'),('NFP','PAYEMS'),('PCE','PCEPILFE')):
    ds=sorted(set(re.findall(r'20(?:23|24)-\d\d-\d\d',open(S+f'probe/alf_{s}.html').read()))-({'2023-02-10','2024-02-09'} if n=='CPI' else set()))
    R_+=[(n,pd.Timestamp(d)+pd.Timedelta('15h30min')) for d in ds]
ev=pd.read_csv(X2+'events.csv',header=None,names=['n','d','c']);ev=ev[ev.c!='N/A'];ev['t']=pd.to_datetime(ev.d+' '+ev.c)+pd.Timedelta(hours=8);R_+=[(a,b) for a,b in zip(ev.n,ev.t) if b.year==2025]
x=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(S+'probe/fomc.html').read())))
mon={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
for y in(2023,2024,2025):
    b=x[x.index(f'{y} FOMC Meetings'):];b=b[:re.search(r'20\d\d FOMC Meetings',b[10:]).start()+10] if re.search(r'20\d\d FOMC Meetings',b[10:]) else b
    for m,a,c in re.findall(r'\b((?:[A-Z][a-z]+/)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*) (\d+)-(\d+)\*? Statement',b): R_.append(('FOMC',pd.Timestamp(y,mon[m.split('/')[-1][:3]],int(c))+pd.Timedelta('21h')))
E_=pd.DataFrame(R_,columns=['n','t']).drop_duplicates().sort_values('t').reset_index(drop=True);print(pd.crosstab(E_.n,E_.t.dt.year).to_string());print('FOMC',[str(t.date()) for t in E_[E_.n=='FOMC'].t])
A=Data('2025-12-31 23:59');D=A.D;E_=E_[E_.t.dt.normalize().isin(D.index[D.atr.notna()])];assert (E_[E_.n=='FOMC'].t.dt.year.value_counts()==8).all();e=signals(A);M=A.d.set_index('srv')
rg=lambda t,a,b:(lambda q:q.h.max()-q.l.min() if len(q) else np.nan)(M[t+pd.Timedelta(minutes=a):t+pd.Timedelta(minutes=b-1)])
evd=set(E_.t.dt.normalize());nd=[d for d in D.index[D.atr.notna()] if d not in evd]
print('値幅(発表日の中央値/同時刻の平常日の中央値)')
for n,g in E_.groupby('n'):
    o=f'   {n} n{len(g)} '
    for a,b in((-60,0),(0,5),(5,60),(60,150 if n=='FOMC' else 480)):
        h=g.t.iloc[0]-g.t.iloc[0].normalize();v=[rg(t,a,b)/D.atr[t.normalize()] for t in g.t];q=[rg(d+h,a,b)/D.atr[d] for d in nd];o+=f' {a}〜{b}分 {np.nanmedian(v)/np.nanmedian(q):.2f}倍'
    print(o)
B=[]
for s in('C1','C3','C4','C2L'):
    q=e[e.s==s];b=A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi);b['s']=s;B.append(b)
P=pd.concat(B,ignore_index=True)
def cmp(nm,b,g):
    y=pd.DatetimeIndex(b.t).year;o=f'   {nm:30s}'
    for p,m in(('23-24',y<2025),('25',y==2025)): a,c=b.R.values[g&m],b.R.values[~g&m];d,t,md=welch(a,c);o+=f' | {p} {a.mean() if len(a) else np.nan:+.3f}({len(a)}) 他{c.mean():+.3f}({len(c)}) t{t:+.1f} 最小差{md:.2f}'
    print(o)
T8=E_[E_.n!='FOMC'].t.values;TF=E_[E_.n=='FOMC'].t.values;b=P[P.s!='C2L'];k=lambda T,b:np.array([((T>t)&(T<x)).any() for t,x in zip(b.t.values,b.xt.values)]);w=lambda T,b:np.array([(((T-t)/np.timedelta64(1,'m')<=60)&((T-t)/np.timedelta64(1,'m')>=-30)).any() for t in b.t.values]);dd=lambda b:np.isin(pd.DatetimeIndex(b.t).normalize(),pd.DatetimeIndex(T8).normalize())
print('既存シグナル(C1+C3+C4)');cmp('指標 前60〜後30分に新規',b,w(T8,b));cmp('指標をまたいで保有',b,k(T8,b));cmp('指標の日に新規',b,dd(b));c1=b[b.s=='C1'];cmp('C1 指標の日に新規',c1,dd(c1));cmp('FOMCをまたいで保有',b,k(TF,b))
u=pd.read_parquet(S+'USDJPY_u.pq').set_index('srv').c;print('X6 発表60分後')
G=E_[E_.n!='FOMC'].reset_index(drop=True);i=A.at(G.t+pd.Timedelta('60min'));p0=A.c[A.at(G.t)-1];gd=np.sign(A.c[i-1]-p0);uu=lambda s:u.reindex(G.t+pd.Timedelta(s),method='ffill').values;uj=-np.sign(uu('59min')-uu('-1min'));atr=D.atr.reindex(G.t.dt.normalize()).values;xi=A.at(G.t.dt.normalize()+pd.Timedelta(minutes=1410))
for nm,d in(('金の方向',gd),('ドル円の逆',uj),('両者一致',np.where(gd==uj,gd,0))):
    ok=d!=0;r=A.bt(i[ok],d[ok].astype(int),.7*atr[ok],xi=xi[ok]);y=pd.DatetimeIndex(r.t).year
    print(f'   {nm}',{p:(round(r.R[m].mean(),3),'t%.1f'%(r.R[m].mean()/r.R[m].std()*m.sum()**.5),int(m.sum()),'最小差%.2f'%(2.8*r.R[m].std()/m.sum()**.5)) for p,m in(('23-24',y<2025),('25',y==2025))})
g=pd.read_excel(X2+'gpr.xls',usecols=['date','GPRD']).dropna().set_index('date').GPRD;z=(g.rolling(3).mean()-g.rolling(90).mean())/g.rolling(90).std();z.index=z.index+pd.Timedelta(days=3);z=z.reindex(D.index);r=(D.h-D.l)/D.atr;n1=(D.c-D.o)/D.atr
print('GPR 上振れ日');
for p,m in(('23-24',D.index.year<2025),('25',D.index.year==2025)): print('  ',p,'値幅 %.2f 他%.2f 当日 %+.2f 他%+.2f'%(r[m&(z>1)].mean(),r[m&(z<=1)].mean(),n1[m&(z>1)].mean(),n1[m&(z<=1)].mean()),int((m&(z>1)).sum()),int((m&(z<=1)).sum()))
zz=z.reindex(pd.DatetimeIndex(b.t).normalize()).values;cmp('GPR上振れ日の新規',b,zz>1)
from port import go,line
C=dict(A=dict(risk=(.005,.005,.005,0,0),lock=0.),B=dict(risk=(.004,.004,.004,.002,0),maxpos=(1,2,1,1,1),lock=.021));T=pd.DataFrame(dict(t=A.t[e.ei]))
print('口座 2023-25 (指標+FOMC)')
for n,p in C.items():
    line(go(A,e,dlim=.03,tlim=.065,**p),n+' 停止なし');line(go(A,e,dlim=.03,tlim=.065,mult=pd.Series(1.-w(E_.t.values,T),e.index),**p),n+' 前60〜後30分は新規停止')
