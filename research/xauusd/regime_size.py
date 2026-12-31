"""T052: 入り口・決済は変えず、地合いで1回のリスクだけを変える(T046・T047)。厚い/薄いの向きは理由から先に決めた。
地合いは前日までの日足と、2営業日遅れ(ドルは1営業日遅れ)の材料。まだ計算できない日は倍率1のまま。
比べ方: 取引の平均リスクを1.25%にそろえ、月の安定(月平均/月のばらつき)・マイナス月・連続を見る。地合いの日付を20〜740日ずらした37通りと比べる。"""
import sys
from risk_scan import *
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import fund
A_=fund.Data('2025-12-31 23:59');D_=A_.D;ix=D_.index
def states():
    c=D_.c;S_={};lg=np.log(c);p=lambda x:x.shift()
    ef=(c-c.shift(10))/c.diff().abs().rolling(10).sum();S_['流れ: 10日の進み具合0.35以上']=p(ef.ge(.35).where(ef.notna()).astype(float))
    e=c.rolling(50).mean();S_['流れ: 50日平均の上で平均も上向き']=p(((c>e)&(e>e.shift(5))).where(e.shift(5).notna()).astype(float))
    r=D_.h-D_.l;v=r.rolling(5).mean()/r.rolling(20).mean();S_['値幅: 5日が20日より広い']=p((v>1).where(v.notna()).astype(float))
    H=fund.dirs(D_,A_);z=sum(np.sign(H[0,h].reindex(ix)) for h in('長','中','短'));S_['材料: 長中短の合計が買い寄り']=(z>=1).where(z.notna()).astype(float)
    dx=np.log(fund.dxy());q=(dx-dx.ewm(span=50,min_periods=50).mean()).dropna();q.index=q.index+fund.BDay(1);q=q[~q.index.duplicated(keep='last')].reindex(ix,method='ffill',tolerance=pd.Timedelta('7D'));S_['ドル: 50日平均より安い']=(q<0).where(q.notna()).astype(float)
    g=pd.to_numeric(pd.read_csv(fund.S+'gvz_t.csv',index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna();g.index=g.index+fund.BDay(2);g=g[~g.index.duplicated(keep='last')].reindex(ix,method='ffill',tolerance=pd.Timedelta('4D'))
    w=g/252**.5/p((r/c.shift()*100).rolling(20).mean());m=p(w.expanding(60).median());S_['予想変動率: 実際の値幅との比が過去の中央より高い']=(w>m).where(w.notna()&m.notna()).astype(float)
    s=pd.read_parquet(fund.S+'XAGUSD_u.pq').set_index('srv').c;s=s.resample('1D').last().dropna().reindex(ix);S_['銀: 20日平均の上']=p((s>s.rolling(20).mean()).where(s.rolling(20).mean().notna()).astype(float))
    X=pd.DataFrame(S_);k=X.mean(axis=1).where(X.notna().sum(axis=1)>=4);X['合計点(7つの平均)']=k;return X
def mult(x,T,hi,lo,sh=0):
    v=np.roll(x.values,sh) if sh else x.values;a=v[ix.get_indexer(t[T.i].normalize())];return np.where(np.isnan(a),1.,lo+(hi-lo)*a)
ONE=M['一定']
def stat(T,u,r):
    U=T.copy();U['R']=T.R/u;return jd(ONE,U,r)
def norm(T,u,r=.0125):
    U=T.copy();U['R']=T.R/(u/u.mean());m,_,_,dd,wd,wy,_,_=go(ONE,U,r)
    if wy: return np.nan,99,99,0,0
    m=m[2:];a=m<0;b=(m>=0)&(m<.01);return m.mean()/m.std(),int(a.sum()),con(a)+con(b),m.mean()*100,wd*100
if __name__=='__main__':
    X=states();q=X[(ix>='2023-03-01')];print('厚い日の割合/計算できない日',{k:(round(q[k].mean(),2),int(q[k].isna().sum())) for k in X})
    HB_={}
    for nm,R in(('T046',lambda **a:user_h4.run(**a)[0]),('T047',lambda **a:DC.run('2R',side='買い',**a)[0])):
        T=R();o1=norm(T,np.ones(len(T)));print(f'\n{nm} 一定 安定{o1[0]:.3f} マイナス月{o1[1]} 連続{o1[2]} 月平均{o1[3]:.2f}% 日次{o1[4]:.1f}%')
        for k in X:
            u=mult(X[k],T,1.5,.5);a=norm(T,u);b=norm(T,mult(X[k],T,.5,1.5));N=[norm(T,mult(X[k],T,1.5,.5,sh)) for sh in range(20,741,20)];ns=np.array([z[0] for z in N]);yy=T.損益/T.R
            f=[]
            for of in(1,2,3): Z=R(off=of);f.append(norm(Z,mult(X[k],Z,1.5,.5))[0]-norm(Z,np.ones(len(Z)))[0])
            ok_=[float(d['リスク']) for d in(stat(T,u,r) for r in np.arange(.006,.0181,.0005)) if not d['失格'] and d['マイナス連続']==0 and d['小月連続']==0 and (d['月平均']>=2 or d['達成']>=85) and d['落込']<=7 and d['日次']<=3.5]
            print(f'{k} | 厚い{int((u>1).sum())}回/薄い{int((u<1).sum())}回 安定{a[0]:.3f} マイナス月{a[1]} 連続{a[2]} 月平均{a[3]:.2f}% 日次{a[4]:.1f}% | 逆の割り当て 安定{b[0]:.3f} マイナス月{b[1]} | ずらし{len(ns)}通り中 実際以上 {int((ns>=a[0]).sum())} 中央{np.nanmedian(ns):.3f} | 区切り1〜3h 差',np.round(f,3).tolist(),'| 基準内の基本リスク%',ok_)
