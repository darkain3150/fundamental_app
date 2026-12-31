"""報告項目(rules_trading.md)。対象: 騒音帯戻り・COMEX 買、リスク0.5%。計算し直しの差も、週をまたぐ取引を分けて見る。"""
import numpy as np,pandas as pd,nofail as nf,nofail2 as n2,tk,sys
def rep(k,u,r):
    z=nf.load(('r56all',),k,u);P=nf.px(z);T=list(z[['ti','to','q','mae','d','S']].itertuples(index=False,name=None));bad,w,wd,mn,dd,mr,tot,R,ME=nf.acc(T,r,P,nf.ST[0],rec=True)
    R=pd.DataFrame(R,columns='ti to q yen d lot'.split());q=R.q/100;y=R.yen;W=y>0;s=lambda b:max((len(list(g)) for v,g in __import__('itertools').groupby(b) if v),default=0)
    m=np.array([(b[1]/a[1]-1)*100 for a,b in zip(ME[1::2],ME[2::2])]);h=(R.to-R.ti)/3.6e6
    print(k,u,'リスク',r,'失格',bad,'許容超え',w,'件数',len(R),'月平均',round(len(R)/47,1),'勝率',round(W.mean()*100,1),'\n 平均pips 勝/負',round(q[W].mean(),1),round(q[~W].mean(),1),'最大',round(q.max(),1),round(q.min(),1),'\n 平均円',round(y[W].mean()),round(y[~W].mean()),'最大円',round(y.max()),round(y.min()),'\n 保有h 平均/最長/最短',round(h.mean(),2),h.max(),h.min(),'同時1 最大下落',round(dd,2),'最悪日',round(wd,2),'最低残高%',round(mn,2),'\n 連勝/連敗',s(W),s(~W),'PF',round(y[W].sum()/-y[~W].sum(),3),'月次シャープ(年率)',round(m.mean()/m.std(ddof=1)*12**.5,2),'月数',len(m),'月平均%',round(m.mean(),2),'マイナス月',(m<0).sum(),'最悪月',m.min().round(2),'最良月',m.max().round(2),'\n 合計円',round(y.sum()),'ロット 中央/最小/最大',R.lot.median(),R.lot.min(),R.lot.max(),'停止帯での新規',int(tk.stops(R.ti.values).sum()))
    yy=pd.to_datetime(R.ti,unit='ms').dt.year;print(' 年ごとの円',y.groupby(yy).sum().round().to_dict(),'S中央pips(年)',(z.S/100).groupby(pd.to_datetime(z.ti,unit='ms').dt.year).median().round().to_dict())
rep('騒音帯戻り・COMEX','買',.5);rep('騒音帯戻り・COMEX','買',.25)
for k,u in(('アジア買い','買'),('騒音帯戻り・全日','買')):
    z=nf.load(('r56all',),k,u);c=n2.ticks(z);wk=lambda t:(pd.to_datetime(t,unit='ms')-pd.to_timedelta(0,unit='D')).dt.strftime('%G-%V');x=wk(z.ti)!=wk(z.to);e=(c.q2-z.q).abs()/100
    print(k,'週(UTC月曜)をまたぐ件',x.sum(),'差の最大: またぐ',e[x].max(),'またがない',e[~x].max())
