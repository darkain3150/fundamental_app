"""7巡目: 日〜週の値幅を取る形。30分の節目(r5.marks)で判断。使い方: r7.py"""
import os,numpy as np,pandas as pd,tk,r5
D=os.environ['XAU_WORK']+'/duka/';P=D+'marks.pq'
SEL=[('2024-07-01','2025-07-01'),('2026-01-01','2026-08-01')];CON=[('2025-07-01','2026-01-01'),('2026-08-01','2026-12-01')];FIN=[('2023-01-01','2024-07-01')]
def table():
    if not os.path.exists(P):
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as p: pd.concat(p.map(r5.marks,tk.weeks('2023-01-01','2027-01-01'),chunksize=4)).sort_values('ts').to_parquet(P)
    M=pd.read_parquet(P).reset_index(drop=True);assert M.ts.is_unique
    n=pd.to_datetime(M.ts,unit='ms',utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    # 節目の行は、直前30分の高安を持つ。17:00の行までがその日
    M['day']=(n+pd.Timedelta('7h')-pd.Timedelta('1min')).dt.normalize();M['hm']=n.dt.hour*100+n.dt.minute;M['wk']=(M.day-pd.to_timedelta(M.day.dt.weekday,unit='D'));M['stop']=tk.stops(M.ts.values);M['gap']=M.ts.diff().fillna(0)>5400000
    return M
def ideas(M):
    """考え方ごとに (買い/売り, 入る条件, 損切りの値, 終わる条件, 1回だけの単位)。日足は前日までの確定分だけを使う。"""
    d=M.groupby('day').agg(h=('hi','max'),l=('lo','min'),c=('p','last'));pc=d.c.shift();N=np.maximum(d.h,pc).sub(np.minimum(d.l,pc)).rolling(20).mean()
    f=lambda s:s.shift().reindex(M.day).values;p=M.p.values;N0=f(N)
    for nm,a,b in(('タートル1',20,10),('タートル2',55,20)):
        yield nm,1,p>f(d.h.rolling(a).max()),2*N0,p<f(d.l.rolling(b).min()),None
        yield nm,-1,p<f(d.l.rolling(a).min()),2*N0,p>f(d.h.rolling(b).max()),None
    x=d.c.diff();u=x.clip(lower=0).ewm(alpha=.5,adjust=False).mean();v=(-x.clip(upper=0)).ewm(alpha=.5,adjust=False).mean();rs=f(100*u/(u+v));s2=f(d.c.rolling(200).mean());s5=f(d.c.rolling(5).mean());c=f(d.c)
    op=(M.hm==1830).values
    yield 'RSI2',1,op&(c>s2)&(rs<10),2*N0,op&(c>s5),None
    yield 'RSI2',-1,op&(c<s2)&(rs>90),2*N0,op&(c<s5),None
    a=M[(M.hm>2000)|(M.hm<=300)].groupby('day').agg(h=('hi','max'),l=('lo','min'),n=('p','size'));a=a[a.n>=12].reindex(M.day);h,l=a.h.values,a.l.values;w=((M.hm>300)&(M.hm<=1100)).values;e=(M.hm==1630).values|(M.day!=M.day.shift(-1)).values
    yield 'アジア幅抜け',1,w&(p>h),p-l,e,M.day.values
    yield 'アジア幅抜け',-1,w&(p<l),h-p,e,M.day.values
    k=M.groupby('wk').agg(h=('hi','max'),l=('lo','min')).shift().reindex(M.wk);h,l=k.h.values,k.l.values;e=(M.wk!=M.wk.shift(-1)).values|((M.day.dt.weekday==4)&(M.hm==1630)).values
    yield '先週抜け',1,p>h,p-(h+l)/2,e,M.wk.values
    yield '先週抜け',-1,p<l,(h+l)/2-p,e,M.wk.values
def sim(M,d,I,S,E,serial=True):
    """入る行 I と幅 S。損切りは次の行から。"""
    ex=np.append(np.where(E)[0],len(M)-1);hi,lo,e,e1,ts,gap,es=[M[c].values for c in('hi','lo','e','e1','ts','gap','es')];o=[];free=-1
    for i,s in zip(I,S):
        if serial and i<free or i>=len(M)-2: continue
        x=ex[np.searchsorted(ex,i,side='right')];adv=(lo[i+1:x+1]-e[i]) if d>0 else (e[i]-hi[i+1:x+1])
        q=np.where(adv-400<=-s)[0]
        if len(q): x=i+1+q[0];g=min(-s,adv[q[0]]-400) if gap[x] else -s;g1=g;r=1;m=min(adv[:q[0]].min()-400 if q[0] else 0,g)
        else: g=d*(e[x]-e[i])-400;g1=d*(e1[x]-e1[i])-400;r=3;m=adv.min()-400
        o.append((ts[i],ts[x],g,g1,g+300-es[i]-es[x],min(m,g,0),d,s,r));free=x
    return pd.DataFrame(o,columns='ti to q q1 qr mae d S r'.split())
def first(cond,unit,E,S):
    i=np.where(cond&(S>0))[0]
    if unit is None: return i
    return i[~pd.Series(unit[i]).duplicated().values]
if __name__=='__main__':
    M=table();print('行',len(M),M.day.min(),M.day.max());O=[];st=M.stop.values
    seg=lambda z,R:[z[(z.ti>=pd.Timestamp(a).value//10**6)&(z.ti<pd.Timestamp(b).value//10**6)] for a,b in R]
    for nm,d,c,S,E,un in ideas(M):
        S=np.nan_to_num(S);I=first(c&~st,un,E,S);z=sim(M,d,I,S[I],E);z['rep']=-1;L=[z];i0=np.searchsorted(M.ts.values,z.ti.values)
        for k in range(30):
            y=sim(M,d,i0+7*(k+1),z.S.values,E,False);y['rep']=k;L.append(y)
        Z=pd.concat(L);Z['k']=nm;Z['u']='買' if d>0 else '売';O.append(Z);f=lambda R:[(len(g),round(g.q.mean()/100,1),round(g.q1.mean()/100,1),round(g.qr.mean()/100,1)) for g in seg(z,R)]
        A=pd.concat(seg(z,SEL)).q.mean();B=[pd.concat(seg(Z[Z.rep==k],SEL)).q.mean() for k in range(30)];H=(z.to-z.ti)/3.6e6
        ok=all(g.q.mean()>0 and g.q1.mean()>0 for g in seg(z,SEL)) and np.mean(np.array(B)<A)>=.95;ok2=all(g.q.mean()>0 and g.q1.mean()>0 for g in seg(z,CON))
        print(f"{nm}{'買' if d>0 else '売'} 選ぶ{f(SEL)} 順位{np.mean(np.array(B)<A)*100:.0f}% | 確かめる{f(CON)} | 最後{f(FIN)} | 勝率{(z.q>0).mean()*100:.0f} 保有h中央{H.median():.0f}最長{H.max():.0f} S中央{z.S.median()/100:.0f} {'★選' if ok else ''}{'★確' if ok and ok2 else ''}")
    pd.concat(O).to_parquet(D+'r7.pq')
