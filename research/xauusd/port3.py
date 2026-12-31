"""T017 ②別々の理由が同じ日に重なった時だけ建てる / ③口座の成績で毎月選ぶ / 既存の流れと合わせた口座。使うのはその時点までの情報だけ。"""
import io,contextlib,pickle,sys
with contextlib.redirect_stdout(io.StringIO()):
    from box3 import *
    from goal import path,judge,z_,cdf
import why,atexit;atexit.register(why.auto)
b=Box();G=allF(b);F=b.F;day=pd.DatetimeIndex(F['day']);ds=b.A.D.index[b.A.D.index>='2023-01-20'];mon=ds.to_period('M');ms=mon.unique()
N=L2+L3
def pack(delay): return [run_one(b,G,x,delay=delay)[0] for x in N]
def rep(nm,s,start=None):
    if start: s=s[s.index.to_period('M')>=pd.Period(start)]
    if sys._getframe(1).f_globals.get('__name__')=='__main__': why.reg(nm,s)   # 候補が出なければ終了時に理由を逆算する(R33)
    mm=s.index.to_period('M');M=s.groupby(mm).sum();e=s.cumsum();sc=s.std() or 1;nd=s.groupby(mm).size().values;out=[]
    for fx in(.0025,.004,.006):   # 1R=資金の割合。固定
        m_,lo,dq=path((s/1).values,nd,.99,1.,.0205,.065,.03,z_,cdf,fx,0);j=judge(m_);out.append(f'{fx*100:.2f}%:達成{j[0]*100:.0f}/平均{j[1]*100:+.2f}/最低{(lo-1)*100:.1f}/連{int(j[2])}{int(j[3])}')
    print(f'{nm:30s} マイナス月{(M<0).sum():2d}/{len(M)} 隣{cons(M<0):2d} 下落/合計{(e-e.cummax()).min():6.1f}/{s.sum():+6.1f} '+' '.join(f'{s[s.index.year==y].sum():+.1f}' for y in(2023,2024,2025))+f' シャープ{s.mean()/sc*252**.5:.2f} | '+' '.join(out))
    return M
def agree(tr,need,net,cap=3,scale=1.,side=0):
    """同じ日に、先に合図を出した別の仮説の数(同じ向き-反対向き)がneed以上の時だけ、同時cap本まで建てる。1本=scale R。"""
    al=[]
    for i,r in enumerate(tr):
        sg=1 if N[i][0]=='B' else -1
        for q in r: al.append((q[1],q[2],sg,q[3]/q[4],int(q[0]),i))
    al.sort();cnt={};opn=[];o=pd.Series(0.,ds);n=0;pp=[]
    for j,k,sg,R,bar,i in al:
        d=day[bar]
        if d<ds[0]: continue
        cu=cnt.setdefault(d,{1:0,-1:0});z=cu[sg]-(cu[-sg] if net else 0);cu[sg]+=1
        opn=[x for x in opn if x>=j]
        if z>=need and len(opn)<cap and (side==0 or side==sg): o[d]+=R*scale;opn.append(k);n+=1;pp.append(R)
    return o,n
if __name__=='__main__':
    T0=pack(0);T1=pack(1);pickle.dump((T0,T1),open(S+'t17_tr.pkl','wb'))
    print('追加216本、1日1回。② 重なり')
    for need in(0,2,4,6,8):
        for net in(0,1):
            for dl,T in((0,T0),(1,T1)):
                if dl and need not in(4,6): continue
                o,n=agree(T,need,net);rep(f'重なり{need}以上 {"差引" if net else "同向"} {"1分遅れ" if dl else ""} {n}回',o)
    for sd in(1,-1): o,n=agree(T0,4,1,side=sd);rep(f'差引4以上 {"買" if sd>0 else "売"}だけ {n}回',o)
