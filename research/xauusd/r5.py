"""5巡目: 公開された決まり。30分の節目だけで判断する。節目の0.3秒後(と1秒後)の最初の気配で約定。使い方: r5.py 開始 終了 出力名"""
import sys,os,numpy as np,pandas as pd,tk
def marks(f):
    t,a,b,_,_=tk.load(f);m=(a+b)/2;g=np.arange(t[0]//1800000+1,t[-1]//1800000+1)*1800000;k=np.searchsorted(t,g);o=[]
    for x,j,j0 in zip(g,k,np.concatenate([[0],k[:-1]])):
        if j>=len(t) or t[j]-x>5000 or j==j0: continue   # 休場明けの節目は、直前30分の気配がないので使わない
        r={'ts':x,'p':m[j-1]}
        for n,dl in(('e',300),('e1',1000)):
            q=min(np.searchsorted(t,x+dl),len(t)-1);r[n]=m[q];r[n+'s']=(a[q]-b[q])/2
        s=slice(j0,j);r.update(hi=m[s].max(),lo=m[s].min(),n=j-j0,pv=m[s].sum());o.append(r)
    return pd.DataFrame(o)
def run(M,name):
    """戻り: 1取引ずつ。cost は中値の両側に指定の費用(片道0.2$)。"""
    T=[]
    ny=pd.to_datetime(M.ts,unit='ms',utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None);M=M.assign(ny=ny,day=(ny+pd.Timedelta('6h')).dt.normalize(),hm=ny.dt.strftime('%H:%M'),stop=tk.stops(M.ts.values))
    rg=(M.groupby('day').hi.max()-M.groupby('day').lo.min()).rolling(14).mean().shift(1)
    def add(x,y,d,seg,S):
        if len(seg): T.append(dict(ti=x.ts,to=y.ts,q=d*(y.e-x.e)-400,q1=d*(y.e1-x.e1)-400,qr=d*(y.e-x.e)-x.es-y.es-100,d=d,S=S,mae=min(0,min(d*(seg.hi-x.e).min() if d<0 else (seg.lo-x.e).min(),d*(seg.lo-x.e).min() if d>0 else (x.e-seg.hi).min()))-400))
    if name.startswith('騒音帯'):
        F=-1 if '戻り' in name else 1   # 戻り: 同じ時刻に逆向きで入る
        st='18:30' if '全日' in name else '08:30';A=[]
        for D,g in M.groupby('day'):
            g=g.sort_values('ts');g=g[g.ts>=g.ts[g.hm==st].min()] if (g.hm==st).any() else g[:0];g=g[(g.hm<='16:30')|(g.hm>='18:30')]
            if len(g): A.append(g.assign(mv=(g.p/g.p.iloc[0]-1).abs(),o=g.p.iloc[0],vw=(g.pv.cumsum()-g.pv.iloc[0]+g.p.iloc[0])/(g.n.cumsum()-g.n.iloc[0]+1)))
        A=pd.concat(A);W=A.pivot_table(index='day',columns='hm',values='mv').rolling(14).mean().shift(1)
        opened=0
        for D,g in A.groupby('day'):
            S=rg.get(D,np.nan)/2
            if not S>0: continue
            R=list(g.itertuples());pos=0
            for i,r in enumerate(R):
                s=W.at[D,r.hm]
                last=i==len(R)-1
                if not s==s:   # 平均が欠けた節目は判定できないので持ち続ける。終わりの節目では必ず決済する(W093: 以前は記録ごと消えていた)
                    if pos and last: add(x,r,pos*F,g[(g.ts>x.ts)&(g.ts<=r.ts)],S);pos=0
                    continue
                U,L=r.o*(1+s),r.o*(1-s)
                if pos and (last or (r.p<max(U,r.vw) if pos>0 else r.p>min(L,r.vw))): add(x,r,pos*F,g[(g.ts>x.ts)&(g.ts<=r.ts)],S);pos=0
                if not pos and not last and i>0 and not r.stop and (r.p>max(U,r.vw) or r.p<min(L,r.vw)): pos=1 if r.p>U else -1;x=r;opened+=1
            assert not pos,(D,'決済されない取引')
        assert opened==len(T),(opened,len(T))
    else:
        a,b=dict(最後の30分=('13:00','13:30'),アジア買い=('18:30','03:00'),欧米売り=('03:00','16:30'))[name]
        for D,g in M.groupby('day'):
            z=g.drop_duplicates('hm').set_index('hm',drop=False);S=rg.get(D,np.nan)/2
            if a not in z.index or not S>0 or z.stop[a]: continue
            if b not in z.index:   # 早く閉まる日は、その日の最後の節目で決済する(W093)
                y=g[g.ts>z.ts[a]].sort_values('ts')
                if not len(y): continue
                b_=y.hm.iloc[-1]
            else: b_=b
            d={'アジア買い':1,'欧米売り':-1}.get(name)
            if d is None:
                if '08:30' not in z.index or '09:00' not in z.index: continue
                d=int(np.sign(z.p['09:00']-z.p['08:30']))
            if d: x,y=z.loc[a],z.loc[b_];add(x,y,d,g[(g.ts>x.ts)&(g.ts<=y.ts)],S)
    return pd.DataFrame(T)
if __name__=='__main__':
    a,b,out=sys.argv[1:]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as p: M=pd.concat(p.map(marks,tk.weeks('2026-01-01',b))).sort_values('ts')   # 帯の準備に、開始前の2026年の分も使う
    rng=np.random.default_rng(1);O=[]
    for n in('騒音帯・全日','騒音帯・COMEX','騒音帯戻り・全日','騒音帯戻り・COMEX','最後の30分','アジア買い','欧米売り'):
        z=run(M,n);z=z[z.ti>=pd.Timestamp(a).value//10**6];z['k']=n;gross=z.q+400
        for d,u in((1,'買'),(-1,'売')):
            g=z[z.d==d]
            if len(g)<20:
                if len(g): print(n,u,'件数不足',len(g))
                continue
            raw=gross.values*z.d.values;P=[]
            for _ in range(1000): w=rng.permutation(z.d.values);P.append((raw*w)[w==d].mean()-400)
            pc='該当なし' if z.d.nunique()<2 else f'{(np.array(P)<g.q.mean()).mean()*100:.0f}%'
            print(f"{n}{u} 件数{len(g)} 平均pips{g.q.mean()/100:.2f} 遅れ1秒{g.q1.mean()/100:.2f} 実気配{g.qr.mean()/100:.2f} 向き並べ替え順位{pc} 勝率{(g.q>0).mean()*100:.0f} 勝ち{g.q[g.q>0].mean()/100:.1f} 負け{g.q[g.q<=0].mean()/100:.1f} 保有中央{((g.to-g.ti)/3.6e6).median():.1f}時間 月別",(g.q.groupby(pd.to_datetime(g.ti,unit='ms').dt.strftime('%m')).sum()/100).round().astype(int).to_dict())
        z['u']=np.where(z.d>0,'買','売');z['rep']=-1;O.append(z)
    pd.concat(O).to_parquet(os.environ['XAU_WORK']+f'/duka/{out}.pq')
