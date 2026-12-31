"""検査4・5。"""
from fund import *
from base3 import load
A=Data('2025-12-31 23:59');H=dirs(A.D,A);last=pd.Series(np.arange(len(A.t))).groupby(A.day).max();B,e=load();e=e[e.s.isin(['C1','C3','C4'])].copy();ld=last.reindex(pd.DatetimeIndex(A.day[e.ei])).values-5;e['xi']=np.minimum(e.xi,ld);e=e[(e.xi-e.ei>=30)&(A.m[e.ei]<=1290)].reset_index(drop=True);dr,_=intraday(H,A,e.ei.values);N=0;OK=[]
def go1(n,z,tp,sl):
    global N
    b=A.bt(z.ei.values,z.d.values,sl,tp=tp,xi=z.xi.values);y=pd.DatetimeIndex(b.t).year;w=b.pnl>0;x=[dstat(b[m]) for m in(y<2025,y==2023,y==2024,y==2025)];N+=1;ok=x[0][1]>=2 and min(x[1][0],x[2][0],x[3][0])>0
    s=f"{'★' if ok else ' '} {n} n{len(b)} 設計R{x[0][0]:+.3f}(t{x[0][1]:+.1f}) 23:{x[1][0]:+.3f} 24:{x[2][0]:+.3f} 25:{x[3][0]:+.3f}(t{x[3][1]:+.1f}) 勝率{w.mean()*100:.0f}% pips 勝+{b.pnl[w].mean()*10:.0f} 負{b.pnl[~w].mean()*10:.0f} 平均 設計{b.pnl[y<2025].mean()*10:+.1f} 2025{b.pnl[y==2025].mean()*10:+.1f} 保有{((b.x-b.ei)/60).mean():.1f}h"
    if ok: OK.append(s)
    return s
print('■検査4 C1・C3・C4 × 適応の方向')
for s in('C1','C3','C4'):
    k=(e.s==s).values;d=e.d.values
    for c,m in(('方向なし',k),('適多数 順',k&(dr['適多数'].values==d)),('適多数 逆',k&(dr['適多数'].values==-d)),('適全一致 順',k&(dr['適全一致'].values==d))):
        z=e[m];print(go1(f'{s} {c} 利確なし 元の損切り',z,0.,z.sl.values))
        for tp in(4.,6.,8.,10.):
            for r in(1.,2.,0.): 
                t=go1(f'{s} {c} 利確{tp:.0f}$ 損切り{"元" if r==0 else f"{r:.0f}倍"}',z,tp,z.sl.values if r==0 else tp*r)
                if tp==10 or t[0]=='★': print(t)
print('■検査5 T3 の時間帯と最初の1回');q=triggers(A);q=q[q['T']=='T3'].reset_index(drop=True);dr,_=intraday(H,A,q.ei.values);mm=A.m[q.ei]
for c in('適多数','適全一致'):
    z=q[dr[c].values==q.d.values];zm=A.m[z.ei];fi=~pd.Series(A.day[z.ei]).duplicated().values
    for n,m in(('9-13時',zm<780),('13-17時',(zm>=780)&(zm<1020)),('17時-',zm>=1020),('最初の1回',fi)):
        for tp in(4.,6.,8.,10.):
            for r in(1.,2.): t=go1(f'T3 {c} {n} 利確{tp:.0f}$ 損切り{r:.0f}倍',z[m],tp,tp*r);tp==10 and print(t)
print('検査数',N,'通過',len(OK));print('\n'.join(OK))
