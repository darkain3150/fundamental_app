"""110巡目: 候補2を、厳しい側の費用(広がりは「実際」と「その年の90%点」の大きい方、滑りは片側0.5pips)のティックの口座で測り直す(R47)"""
import sys,numpy as np,pandas as pd,r65,r76,rb_acct as R_,rb_sig as g
from r64 import pnl
from r72 import light
A0,A2='2015-04-01','2021-07-01';SIG=g.R+'r101_sig.npz'
START=sys.argv[1] if len(sys.argv)>1 else ""   # 例 2024-01-01: 合図は全期間で作り、口座だけその日から始める
if False:
    dff,A,t1,_=r65.picks();del A;D={k:light(k) for k in('old','now')}
    for d in D.values(): d['j']=np.flatnonzero(np.r_[(d['ms'][1:]//1800000)!=(d['ms'][:-1]//1800000),False])
    U={k:r65.clock(k,t1) for k in D};V={k:r76.series(D[k],(0.,.5,1)) for k in D};sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']));z={k:c[0]*U[k]+c[1]*V[k] for k in D};s=sd(z['old'])*252**.5;d=D['now'];np.savez(SIG,ms=d['ms'],w=z['now']/s,st=d['st'])
if START: R_.FILES=[f for f in R_.FILES if f.split('/')[-1][:10]>=START];print('始まりのファイル',R_.FILES[0],len(R_.FILES))
P90={'2023':377.,'2024':447.,'2025':777.,'2026':890.}   # ユーザー提供の表の90%点(単位を直した値、0.001$)
_l=R_.load
def load(f):
    t,a,b=_l(f);y=f.split('/')[-1][:4];m=(a+b)/2;h=np.maximum(a-b,P90[y])/2;return t,m+h,m-h
R_.load=load;cfg=[(v,1,0.,0.) for v in(16,18,20)];Z,T,cT,mins,S=R_.run(cfg,SIG);assert cT.max()<T.shape[1];np.savez(g.R+'r110_acct'+START+'.npz',Z=Z,T=T[:,:cT.max()],cT=cT,mins=mins,cfg=np.array(cfg),S=S)
def run1(x):
    b=m=0
    for v in x: b=b+1 if v else 0;m=max(m,b)
    return m
for k,c in enumerate(cfg):
    z=Z[k];t=pd.DataFrame(T[k,:cT[k]],columns=['a','b','side','p','lot','why','mx']);t['y']=t.p*1e5;t['pip']=t.y/t.lot/150/10;t['h']=(t.b-t.a)/36e5   # 1lot・1pips(0.1$)=1,500円
    done=sum(mins[k,i,1]-100 for i in range(int(z[0]+z[1])));rest=S[k,0]-100;op=S[k,16] if S[k,1]!=0 else 0
    W=t[t.y>0];L=t[t.y<=0];yr=(pd.Timestamp('2026-12-01')-pd.Timestamp(START or '2023-01-31')).days/365.25;mo=yr*12
    print('\n==揺れ',c[0],'厳しい費用','取引',len(t),'最初',pd.to_datetime(t.a.min(),unit='ms'),'最後',pd.to_datetime(t.b.max(),unit='ms'),'照合: 一覧+未決済',round(t.p.sum()+op,4),'口座',round(done+rest,4))
    print('到達',int(z[0]),'年',round(z[0]/yr,2),'失格',int(z[1]),'-7%',int(z[2]),'最悪日',round(z[3]*100,2),'最低',round(z[4]-100,2),'山谷',round(z[16]*100,2),'含み損',round(z[5],2),'10秒未満%',z[9]/max(z[7]+z[8],1)*100,'空き日',round(z[12]/864e5,1),'到達日',[str(pd.to_datetime(mins[k,i,0],unit='ms').date()) for i in range(int(z[0]+z[1]))])
    print('月平均取引',round(len(t)/mo,1),'勝率 全・買・売',[round((x.y>0).mean()*100,1) for x in(t,t[t.side>0],t[t.side<0])],'買売の数',(t.side>0).sum(),(t.side<0).sum(),'買売の損益',t.y[t.side>0].sum().round(),t.y[t.side<0].sum().round())
    print('平均pips 勝・負',round(np.average(W.pip),1),round(np.average(L.pip),1),'ロット重み',round(np.average(W.pip,weights=W.lot),1),round(np.average(L.pip,weights=L.lot),1),'最大pips',round(W.pip.max(),1),round(L.pip.min(),1));print('平均円',round(W.y.mean()),round(L.y.mean()),'最大円',round(W.y.max()),round(L.y.min()),'合計',round(t.y.sum()))
    d=t.groupby(pd.to_datetime(t.b,unit='ms').dt.normalize()).y.sum().reindex(pd.bdate_range(START or '2023-01-31','2026-11-30')).fillna(0);o=pd.to_datetime(t.a,unit='ms').dt.date!=pd.to_datetime(t.b,unit='ms').dt.date
    print('保有 平均・中央・最長h',round(t.h.mean(),1),round(t.h.median(),1),round(t.h.max(),1),'連勝・連敗',run1(t.y>0),run1(t.y<=0),'PF',round(W.y.sum()/-L.y.sum(),2),'シャープ(決済日の損益)',round(d.mean()/d.std()*252**.5,2),'日またぎ%',round(o.mean()*100,1),'またぎ損益',round(t.y[o].sum()),'日中',round(t.y[~o].sum()),'平均最大ロット',round(t.mx.mean(),2),t.mx.max(),'上位10件の割合',round(t.y.nlargest(10).sum()/t.y.sum(),2))
    for y,x in t.groupby(pd.to_datetime(t.b,unit='ms').dt.year):
        w_,l_=x[x.y>0],x[x.y<=0];dy=d[d.index.year==y];print('  年',y,'取引',len(x),'勝率買売',[round((q.y>0).mean()*100,1) for q in(x[x.side>0],x[x.side<0])],'pips',round(w_.pip.mean(),1),round(l_.pip.mean(),1),'損益',round(x.y.sum()),'PF',round(w_.y.sum()/-l_.y.sum(),2),'シャープ',round(dy.mean()/dy.std()*252**.5,2))
    print('年ごと損益万円',(t.groupby(pd.to_datetime(t.b,unit='ms').dt.year).y.sum()/1e4).round().to_dict())
print('終了')
