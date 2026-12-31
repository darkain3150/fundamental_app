"""58巡目: 組み直した合図での並べ替え500本と、報告の項目。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r57,os
from r57 import *
R=os.environ['XAU_WORK'].rstrip('/')+'/';W=np.load(R+'rb_sig.npz')['w'];assert len(W)==len(C)
def job(s):
    o=[]
    for a in(0.,1.,2.):
        A,B,O_,H_,L_,C_,LV,ST_,U,N=r56.hist(s,a,W);o+=[life(A+B,O_,H_,L_,C_,LV,ST_,U,N,float(t),fl,200.,None) for a2,fl,t in JJ if a2==a]
    return o
if __name__=='__main__':
    z=job(-1)
    with ProcessPoolExecutor(4) as P: X=np.array(list(P.map(job,range(500),chunksize=10)),float)
    T=table(z,X);print(T[T.下限==0].round(2).to_string());print('通過',(T.通過=='★').sum())
    D=np.load(R+'rb_acct.npz');Tt,cT,cfg,mins,ZZ=D['T'],D['cT'],D['cfg'],D['mins'],D['Z']
    for c in(1,7,10):
        q=pd.DataFrame(Tt[c,:cT[c]],columns='ti to d pnl lots why mx'.split());q['yen']=q.pnl*1e5;q['pips']=q.yen/(q.lots*1500);q['h']=(q.to-q.ti)/3.6e6;w=q.yen>0;L=q[~w];V=q[w];seq=(w!=w.shift()).cumsum();run=w.groupby(seq).agg(['first','size']);n=pd.to_datetime(q.ti,unit='ms',utc=True).dt.tz_convert('America/New_York');n2=pd.to_datetime(q.to,unit='ms',utc=True).dt.tz_convert('America/New_York');ov=(n+pd.Timedelta('7h')).dt.date!=(n2+pd.Timedelta('7h')).dt.date
        dy=q.groupby(pd.to_datetime(q.to,unit='ms').dt.normalize()).pnl.sum();dy=dy.reindex(pd.bdate_range('2023-01-31','2026-11-30')).fillna(0)
        print('\n=== 設定',cfg[c]);print(dict(取引=len(q),月平均=round(len(q)/47,1),勝率買=round(w[q.d>0].mean()*100,1),勝率売=round(w[q.d<0].mean()*100,1),買数=int((q.d>0).sum()),売数=int((q.d<0).sum()),平均pips勝=round(V.pips.mean(),1),平均pips負=round(L.pips.mean(),1),平均pips全=round(q.pips.mean(),1),最大pips勝=round(q.pips.max(),1),最大pips負=round(q.pips.min(),1),平均円勝=round(V.yen.mean()),平均円負=round(L.yen.mean()),最大円勝=round(q.yen.max()),最大円負=round(q.yen.min()),保有h平均=round(q.h.mean(),1),保有h中央=round(q.h.median(),1),保有h最長=round(q.h.max(),1),最大ロット=round(q.mx.max(),2),ロット中央=round(q.mx.median(),2),連勝=int(run[run['first']]['size'].max()),連敗=int(run[~run['first']]['size'].max()),PF=round(V.yen.sum()/-L.yen.sum(),3),シャープ=round(dy.mean()/dy.std()*252**.5,2)))
        print('損益 買い・売り(円)',round(q.yen[q.d>0].sum()),round(q.yen[q.d<0].sum()),'日またぎの割合',round(ov.mean()*100,1),'日またぎの損益',round(q.yen[ov].sum()),'その日のうち',round(q.yen[~ov].sum()),'守りで閉じた',q.why.value_counts().to_dict(),'最短の保有(分)',round(q.h.min()*60,2))
        m=q.groupby(pd.to_datetime(q.to,unit='ms').dt.to_period('M')).pnl.sum();print('月 プラス',int((m>0).sum()),'/',len(m),'最悪月%',round(m.min(),2),m.idxmin(),'年ごと%',m.groupby(m.index.year).sum().round(1).to_dict())
        x=mins[c][mins[c][:,0]>0];d=pd.to_datetime(x[:,0],unit='ms');s=np.r_[np.datetime64('2023-01-31'),d.values[:-1]];print('到達日と日数',[(str(a.date()),int((a-b)/np.timedelta64(1,'D'))) for a,b in zip(d,s)],'年ごと',pd.Series(d.year).value_counts().sort_index().to_dict(),'最後の到達後の残高',round(D['S'][c][0],2))
    print('終了')
