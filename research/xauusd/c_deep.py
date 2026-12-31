"""T012 唯一残る「当日の流れ」(C1・C3・C4)を、性質の違う条件で強弱に分ける。取引ごとの条件は入る時点で分かる値だけ。設計で決めた向きが2025年でも保たれるかを見る。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from fund import *
    from base3 import load
    from feat import feats
A,e=load();D=A.D;e=e[e.s.isin(['C1','C3','C4'])].copy();last=pd.Series(np.arange(len(A.t))).groupby(A.day).max();dn=pd.DatetimeIndex(A.day[e.ei]);e['xi']=np.minimum(e.xi,last.reindex(dn).values-5);e=e[e.xi-e.ei>=60].reset_index(drop=True)
b=A.bt(e.ei.values,e.d.values,e.sl.values,xi=e.xi.values,ov=True);R=b.R.values;d=e.d.values;dy=pd.DatetimeIndex(b.t).normalize();y=dy.year.values;F=feats(A);q=F['bar'][e.ei.values]-1;at=F['da'][q];P=pd.read_pickle(S+'xpred.pkl').reindex(F['t'][q]+pd.Timedelta('15min'))
g=lambda k:F[k][q]
X={'材料の合計×向き':(g('fL')+g('fM')+g('fS'))*d,'金固有の強さ8h×向き':P['金の説明できない分480'].values*d,'他市場の裏付け8h×向き':P['他市場で説明できる分480'].values*d,'ユーロの動き4h×向き':P['EUの動き240'].values*d,'銀の動き4h×向き':g('ag16')*d,'出来高の比':g('rv'),'当日の消化':(g('dh')-g('dl'))/at,'入るまでの直線性':g('er'),'短期の値幅の比':g('vr'),'日足20日平均からの差×向き':(g('c')-g('d20'))/at*d,'10日の進み':g('d10e'),'5日の値幅比':g('datr5'),'平均コストからの差×向き':(g('c')-g('vw'))/at*d,'4時間足の縮み':g('Qbw'),'前日の向き×向き':(g('pc')-g('ppc'))/at*d,'時刻':g('m').astype(float),'週始値からの差×向き':(g('c')-g('wo'))/at*d,'PXの成行の偏り4h×向き':P['PXの成行の偏り240'].values*d,'BTの動き4h×向き':P['BTの動き240'].values*d}
de=y<2025;ud,ix=np.unique(dy,return_inverse=True)
def ct(x,k):
    m=k&np.isfinite(x);v=x[m]-x[m].mean();r=R[m]-R[m].mean();s=np.bincount(ix[m],v*r,len(ud));return s.sum()/np.sqrt((s**2).sum())
print(f'取引{len(R)} 平均R 設計{R[de].mean():+.3f} 2025{R[~de].mean():+.3f}');O=[]
for k,x in X.items():
    x=np.asarray(x,float);c=np.nanquantile(x[de],[1/3,2/3]);t=[np.where(x<=c[0],0,np.where(x>c[1],2,1))==i for i in range(3)];O.append([k]+[ct(np.argsort(np.argsort(x)).astype(float),m) for m in(y==2023,y==2024,y==2025)]+[R[m&z].mean() for z in(de,~de) for m in t])
print(pd.DataFrame(O,columns=['条件','t23','t24','t25','設計 低','中','高','2025 低','中 ','高 ']).round(3).to_string(index=False))
