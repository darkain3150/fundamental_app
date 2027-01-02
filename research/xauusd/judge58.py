"""R58 の判定を1か所にまとめる(監査 A001 の指摘1・2)。月の利益=月の最初の気配(UTC)の有効証拠金どうしの差(戻した分を足し戻す。初期資金1,000万円に対する%)。
読み方: 各月2%は見出しと例の金額(1,000万円→1,020万円)に合わせた。「平均3.5%」は月の平均。連続マイナス月・連続0.x%月は合否に使わず(R43)、必ず並べる"""
import numpy as np,pandas as pd
def run1(v):
    b=m=0
    for x in v: b=b+1 if x else 0;m=max(m,b)
    return m
def months(de,days,end=None):
    """de: 日の始まりの有効証拠金+戻した分。end: 最後の有効証拠金+戻した分"""
    s=pd.Series(de,index=days).dropna();f=s.groupby([s.index.year,s.index.month]).first();v=np.r_[f.values,s.values[-1] if end is None else end];return pd.Series(np.diff(v),index=pd.PeriodIndex([f'{y}-{m:02d}' for y,m in f.index],freq='M'))
def judge(Z,S,de,days,years,drop_first=True):
    m=months(de,days,S[22]+equity(S));m=m[1:-1] if drop_first else m;   # 最初と最後の途中の月を除く
    r=Z[0]/years
    return dict(到達=int(Z[0]),年=round(r,2),失格=int(Z[1]),月数=len(m),月平均=round(float(m.mean()),2),二以上=int((m>=2).sum()),マイナス月=int((m<0).sum()),最長マイナス=run1(m<0),最長0台=run1((m>=0)&(m<1)),最悪月=round(float(m.min()),2),最悪日=round(Z[3]*100,2),最低=round(Z[4]-100,2),**five(Z),合格=[n for n,k in(('+8%年3回',r>=3),('各月2%',bool((m>=2).all())),('月平均3.5%',m.mean()>=3.5)) if k and five(Z)['五条件']=='守った']),m
def five(Z):
    """失格の5条件(監査 A005 の指摘1)。日次5%・全体10%は Z[1]、3%は群の確定損+含み損 Z[17]、10秒未満の量 Z[9]、30日は最長の空き Z[12](ミリ秒)"""
    q=Z[9]/max(Z[7]+Z[8],1)*100;e=Z[12]/864e5;b=[n for n,k in(('日次5%・全体10%',Z[1]>0),('オープンリスク3%',Z[17]<-3),('10秒未満10%',q>10),('30日',e>30)) if k];return dict(群の損=round(float(Z[17]),2),十秒未満=round(float(q),3),空き日=round(float(e),1),五条件='・'.join(b)+' に触れた' if b else '守った')
def equity(S): return S[0]+(S[1]*((S[12]-50*np.sign(S[1]))-S[4])*15./1e5 if S[1]!=0 else 0.)   # 終わりの有効証拠金(中値から片道の滑りだけ引いた近似)
def spread(mins,begin,end):
    """+8%への到達の散らばり(監査 A002 の指摘1)。暦の年ごとの回数と、連続12か月の窓(1か月ずつずらす)ごとの回数。候補の報告に必ず並べる"""
    h=pd.to_datetime(mins[mins[:,2]==1][:,0],unit='ms');b=pd.Timestamp(begin);e=pd.Timestamp(end);st=pd.date_range((b+pd.offsets.MonthBegin(0)).normalize(),e-pd.DateOffset(years=1),freq='MS')
    q=np.array([((h>=a)&(h<a+pd.DateOffset(years=1))).sum() for a in st]);return dict(暦の年={int(y):int((h.year==y).sum()) for y in range(b.year,e.year+1)},窓=len(q),最小=int(q.min()),中央=float(np.median(q)),三回以上=round(float((q>=3).mean()*100)))
def best_out(m,sp):
    """到達が一番多い暦の年を除いた、年あたりの到達(監査 A008 の指摘1)。月の数で年に直す"""
    y=max(sp['暦の年'],key=sp['暦の年'].get);k=int((m.index.year!=y).sum());return round((sum(sp['暦の年'].values())-sp['暦の年'][y])/max(k,1)*12,2)
def beside(m,sp,full=(2024,2025)):
    """合否に使わず必ず並べる欄(監査 A006 の指摘1)。毎年3回: まる1年ある暦の年がどれも3回以上。R16: 連続マイナス月か連続0.x%月があれば破棄、なければ8.5割か平均2%で一考"""
    c=max(run1(m<0),run1((m>=0)&(m<1)));g=float((m>=2).mean());return dict(毎年3回=all(sp['暦の年'][y]>=3 for y in full),窓の8割で3回=sp['三回以上']>=80,R16が有効なら='破棄' if c>=2 else '合格' if g==1 else '一考' if g>=.85 or m.mean()>=2 else '破棄',二以上の割合=round(g*100),一番良い年を除く=best_out(m,sp))
