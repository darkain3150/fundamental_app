"""goal8 の残った形の確かめと報告項目"""
import numpy as np,pandas as pd,itertools,nofail as nf,goal8 as g8
Z=nf.load(nf.G[4]);P=nf.px(Z);raw=pd.read_parquet(nf.D+'r56all.pq');raw=raw[raw.ti<nf.END]
def mk(k,scale=1.,col='q'):
    z=raw[(raw.k==k)&(raw.d>0)].sort_values('ti').reset_index(drop=True);z['mae']=z.mae+np.minimum(0,z[col]-z.q);z['q']=z[col];z['S']=z.S/scale;return z
A,B='騒音帯戻り・COMEX','アジア買い'
def show(nm,z,r,mode,skip=True):
    a,m=g8.arr(z,P);st=np.searchsorted(m,np.arange(48));h=[g8.race(*a,np.arange(st[i],len(m)),r,mode) for i in range(47) if st[i]<len(m)];e=np.array([x[0] for x in h]);ln=np.array([m[st[i]+h[i][1]-1]-i+1 for i in range(len(h))])
    s,mo=g8.boot(*a,st,r,mode,20000,240,2);o=f'並替: 到達{(s==1).mean()*100:.1f}% 失格{(s==-1).mean()*100:.2f}% 月 中央{np.median(mo[s==1]):.0f} 90%点{np.percentile(mo[s==1],90):.0f}'
    i=np.where((m<36)|(m>42))[0];mm=np.where(m[i]>42,m[i]-7,m[i]);s,mo=g8.boot(*[v[i] for v in a],np.searchsorted(mm,np.arange(41)),r,mode,20000,240,2)
    print(nm,r,'余裕' if mode else '一定',f'開始月{len(h)}: 到達{(e==1).sum()} 失格{(e==-1).sum()} 途中{(e==0).sum()} 月数 中央{np.median(ln[e==1]):.0f} 最短{ln[e==1].min()} 最長{ln[e==1].max()} 最悪日{min(x[2] for x in h):.2f} 最低{min(x[3] for x in h):.2f} 1回{min(x[4] for x in h):.2f} |',o,f'| 26年1〜7月を除く: 到達{(s==1).mean()*100:.1f}% 失格{(s==-1).mean()*100:.2f}% 月 中央{np.median(mo[s==1]):.0f} 90%点{np.percentile(mo[s==1],90):.0f}')
    print('   途中の開始月',[(f'{2023+i//12}-{i%12+1:02d}') for i in np.where(e==0)[0]])
    return a,m
z=mk(A)
for mode in(0,1):
    show('COMEX買 指定',z,1.,mode);show('COMEX買 実気配',mk(A,col='qr'),1.,mode)
show('COMEX買 1秒遅れ',mk(A,col='q1'),1.,1)
w=pd.concat([z,mk(B,.25)]).sort_values('ti').reset_index(drop=True);assert (w.ti.values[1:]>=w.to.values[:-1]).all();show('組 1%+0.25%',w,1.,1)
w2=pd.concat([mk(A,col='qr'),mk(B,.25,'qr')]).sort_values('ti').reset_index(drop=True);show('組 実気配',w2,1.,1)
print('アジア買いだけの 1回の最悪 0.25%',(mk(B).mae/mk(B).S).min()*.25)
def items(z,r):
    """届くたびに1000万円から挑戦し直す。余裕に合わせるロット。"""
    B=1e7;pk=1e7;dd=0;R=[];dn=[];s0=pd.Timestamp('2023-01-01')
    for x in z.itertuples():
        y=min(30,np.floor(1e7*r*min(1,max(0,(B/1e7-.93)/.07))/100/(x.S/1000*15000)*100+1e-9)/100)*15
        if y<=0: continue
        dd=min(dd,((B+x.mae*y)/pk-1)*100);B+=x.q*y;pk=max(pk,B);R.append((x.ti,x.to,x.q/100,x.q*y,y/15))
        if B>=1.08e7: t=pd.Timestamp(x.to,unit='ms');dn.append((str(t)[:10],round((t-s0).days/30.4,1)));s0=t;B=pk=1e7
    R=pd.DataFrame(R,columns='ti to q yen lot'.split());W=R.yen>0;s=lambda b:max(len(list(g)) for v,g in itertools.groupby(b) if v);h=(R.to-R.ti)/3.6e6;mm=R.yen.groupby(pd.to_datetime(R.ti,unit='ms').dt.strftime('%y-%m')).sum()
    print('挑戦の達成日と月数',dn,'現在の残高',round(B),'\n件数',len(R),'月平均',round(len(R)/47,1),'勝率',round(W.mean()*100,1),'平均pips',round(R.q[W].mean(),1),round(R.q[~W].mean(),1),'最大pips',round(R.q.max(),1),round(R.q.min(),1),'\n平均円',round(R.yen[W].mean()),round(R.yen[~W].mean()),'最大円',round(R.yen.max()),round(R.yen.min()),'保有h',round(h.mean(),2),'最大下落',round(dd,2),'連勝敗',s(W),s(~W),'PF',round(R.yen[W].sum()/-R.yen[~W].sum(),2),'シャープ',round(mm.mean()/mm.std(ddof=1)*12**.5,2),'合計円',round(R.yen.sum()),'ロット',R.lot.min(),R.lot.median(),R.lot.max(),'マイナス月',(mm<0).sum())
items(z,1.);print('-- 組');items(w,1.)
