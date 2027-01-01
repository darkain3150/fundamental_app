"""170巡目: 「発表と暦」の中身。決めごとは TICK_RESULTS.md。使い方: week170.py"""
import os,sys,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../loop',H+'/..',H]
import engine
from engine import W,Side
HL=(8,16,46);R=os.environ['XAU_WORK']+'/'
def spr(S,o,tags):
    import spread
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as P: q=pd.concat(P.map(spread.mins,[(o,t) for t in tags])).drop_duplicates('t').sort_values('t')
    i=np.searchsorted(q.t.values,S.ms);k=np.minimum(i,len(q)-1);ok=q.t.values[k]-S.ms<=120000;return np.where(ok,q.s.values[k],np.nan)   # 節目から2分以内の、1分の終わりの広がり
for s,o,tags in(('A',R+'old05/',[f'{y}?' for y in range(2006,2015)]),('B',R+'old/',[f'20{y}?' for y in range(15,22)])):
    S=Side(W+s+'.npz');t=pd.to_datetime(S.ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None);sd=(t+pd.Timedelta('6h')).dayofweek.values;mi=t.hour.values*60+t.minute.values
    sp=spr(S,o,tags);scale=np.median(S.x)/np.median(sp[np.isfinite(sp)]);f=np.where(S.N>0,1/np.where(S.N>0,S.N,1),np.nan);u=1000. if np.median(S.x)>1e5 else 1.;c=(sp/2+.05)*u*f*100
    G={}
    for d in range(5):
        for m in range(0,1440,30):
            ix=np.flatnonzero((sd==d)&(mi==m)&S.live)
            if len(ix)<200: continue
            for g in(1,-1):
                y=np.zeros(S.nd);k=0
                for h in HL: a=dict(t=0,t2=0,k2=0,c=[],s=g,e=[-1,h,0,0,0,0,0]);v,_=S.run(a,ix=ix);y+=v/3
                G[d,m,g]=S.whole(S.resid(y,S.beta(y)))
    V=np.array(list(G.values()));print('==',s,'枠×向き',len(V),'位置の基準 中央',np.median(V).round(2),'95%点',np.percentile(V,95).round(2),'最大',V.max().round(2));print('  上位8',[(('月火水木金'[k[0]],f'{k[1]//60}:{k[1]%60:02d}','買' if k[2]>0 else '売'),round(G[k],2)) for k in sorted(G,key=G.get,reverse=True)[:8]])
    for nm,d,m,g in(('週の始まり売',0,1140,-1),('週末の前の午後買',4,900,1),('週末の前の午後売',4,900,-1)): print('  ',nm,round(G[d,m,g],2),'位置',round(float((V<G[d,m,g]).mean()*100),1))
    dd=t.normalize()+pd.Timedelta('6h');day=(t+pd.Timedelta('6h')).day.values
    for g in(1,-1):
        D=[]
        for r in range(5):
            ix=np.flatnonzero((day%5==r)&(mi==1170)&S.live);y=sum(S.run(dict(t=0,t2=0,k2=0,c=[],s=g,e=[-1,h,0,0,0,0,0]),ix=ix)[0] for h in HL);D.append(round(S.whole(S.resid(y,S.beta(y))),2))
        print('   19:30 日付を5で割った余り0〜4(0=ゴトー日)','買' if g>0 else '売',D)
    for nm,k in(('日曜18:00',(sd==0)&(mi==1080)),('日曜18:30',(sd==0)&(mi==1110)),('日曜19:00',(sd==0)&(mi==1140)),('月〜木19:00',(sd>0)&(mi==1140)),('金曜15:00',(sd==4)&(mi==900)),('全部',sd>=0)): print('  片道の費用(値幅の%)',nm,'中央',np.nanmedian(c[k]).round(2),'90%点',np.nanpercentile(c[k],90).round(2))
    b0=S.whole(S.net(S.c2));st=np.searchsorted(S.ms,S.ms)   # 始まりは18:30(候補2の節目で休止明け直後を避ける)
    for d in range(5):
        o=[];gr=[]
        j=np.flatnonzero((sd==d)&(mi==1110))
        for h in HL:
            z=S.c2.copy()
            for i in j: z[i:i+h]=0
            o.append(S.whole(S.net(z))-b0);y=S.net(S.c2)-S.net(z);gr.append(S.parts(S.net(z))-S.parts(S.net(S.c2)))
        print('   候補2から外す','月火水木金'[d],'差',np.round(o,3),'平均',np.mean(o).round(3),'期間ごと',np.mean(gr,0).round(3))
