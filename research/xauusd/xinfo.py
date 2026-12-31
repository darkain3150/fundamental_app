"""T012 新しい情報の先行・同時・結果と、1分空けた先の金との関係。XF()=15分ごとの予測子。"""
from eng import *
def XF(end='2025-12-31 23:59'):
    A=Data(end);g=A.d.set_index('srv');g=g[~g.index.duplicated()];ix=pd.date_range('2022-12-05',end,freq='1min')
    c=lambda s:s.reindex(ix).ffill(limit=30)
    Z={'金':c(g.c)}
    for k,f in(('銀','XAGUSD_u.pq'),('円','USDJPY_u.pq')): u=pd.read_parquet(S+f).set_index('srv').c;Z[k]=c(u[~u.index.duplicated()][:end])
    W={}
    for k,f in(('PX','PAXGUSDT'),('EU','EURUSDT'),('BT','BTCUSDT')):
        u=pd.read_parquet(S+'ext4/'+f+'.pq').set_index('srv');u=u[~u.index.duplicated()];Z[k]=u.c.reindex(ix).ffill(limit=60);W[k]=u[['q','bq','n']].reindex(ix).fillna(0)   # 取引0の分は量0(実際に0)
    L_=np.log(pd.DataFrame(Z));return A,ix,L_,W
def pred(L_,W,step=15):
    q=L_.iloc[step-1::step].copy();q.index=q.index+pd.Timedelta('1min')   # q.index=判断時刻(その直前の分まで)
    r1=q.diff();P={};n20=20*96;sd=lambda x:x.rolling(n20,min_periods=500).std().shift()
    b={};Xc=['銀','円','EU'];R=r1[Xc].fillna(0);y=r1['金'];ok=y.notna();C=pd.DataFrame({(a,b_):(R[a]*R[b_]).where(ok).rolling(n20,min_periods=500).mean() for a in Xc for b_ in Xc});v=pd.DataFrame({a:(R[a]*y).rolling(n20,min_periods=500).mean() for a in Xc})
    M=C.values.reshape(-1,3,3);V_=v.values;B=np.full((len(q),3),np.nan);g_=np.isfinite(M).all((1,2))&np.isfinite(V_).all(1);B[g_]=np.linalg.solve(M[g_]+1e-12*np.eye(3),V_[g_][:,:,None])[:,:,0];B=np.vstack([np.full(3,np.nan),B[:-1]])
    fit=pd.Series((R.values*B).sum(1),q.index);res=(y-fit)
    pr=q.PX-q['金'];fl={k:(2*w.bq-w.q).rolling(1) for k,w in W.items()}
    for k in(15,60,240,480):
        m=k//step;z=lambda x:(x/sd(x)).clip(-4,4)
        for a in('EU','円','BT','銀'): P[f'{a}の動き{k}']=z(q[a].diff(m))
        P[f'金の動き{k}']=z(q['金'].diff(m));P[f'金の説明できない分{k}']=z(res.rolling(m,min_periods=m).sum());P[f'他市場で説明できる分{k}']=z(fit.rolling(m,min_periods=m).sum())
        for a,w in W.items():
            nb=(2*w.bq-w.q).rolling(k).sum().iloc[step-1::step].values;tq=w.q.rolling(k).sum().iloc[step-1::step].values;x=pd.Series(np.where(tq>0,nb/np.maximum(tq,1),0),q.index);P[f'{a}の成行の偏り{k}']=z(x)
            if a=='PX': P[f'PXの代金の多さ×金の向き{k}']=(pd.Series(tq,q.index)/pd.Series(tq,q.index).rolling(n20,min_periods=500).mean().shift()).clip(0,4)*np.sign(q['金'].diff(m))
    P['PXの割高']=((pr-pr.rolling(96,min_periods=40).mean())/pr.rolling(n20,min_periods=500).std().shift()).clip(-4,4);P['PXの割高(短期)']=((pr-pr.rolling(8,min_periods=4).mean())/pr.rolling(n20,min_periods=500).std().shift()).clip(-4,4)
    return q,pd.DataFrame(P)
if __name__=='__main__':
    A,ix,L_,W=XF();print('5分ずれ相関(×100): 他→金(他が先) / 同時 / 金→他')
    q5=L_.iloc[4::5].diff()
    for k in('PX','EU','BT','銀','円'):
        print(' ',k,' '.join(f"{y}: {q5[k].shift()[str(y)].corr(q5['金'][str(y)])*100:+.1f}/{q5[k][str(y)].corr(q5['金'][str(y)])*100:+.0f}/{q5[k][str(y)].corr(q5['金'].shift()[str(y)])*100:+.1f}" for y in(2023,2024,2025)))
    q,P=pred(L_,W);P.to_pickle(S+'xpred.pkl');o=pd.Series(A.o,A.t);o=o[~o.index.duplicated()];ent=o.reindex(q.index+pd.Timedelta('1min'),method='bfill',tolerance=pd.Timedelta('3min'));ent.index=q.index
    day=q.index.normalize();m=q.index.hour*60+q.index.minute;vol=(q['金'].diff().abs().rolling(480,min_periods=200).mean().shift())*q['金'].pipe(np.exp);H=[15,60,240];R=[]
    for h in H:
        f=ent.shift(-h//15)-ent;f[(m+h>1425)|(m<120)]=np.nan;f=(f/vol).clip(-15*(h/15)**.5,15*(h/15)**.5)
        for k in P:
            row=[k,h]
            for y in(2023,2024,2025):
                g=(q.index.year==y)&f.notna().values&P[k].notna().values;x=P[k][g];ff=f[g]-f[g].mean();u=(x*ff).groupby(day[g]).sum();row+=[np.corrcoef(x,ff)[0,1]*100,u.mean()/u.std()*len(u)**.5]
            R.append(row)
    R=pd.DataFrame(R,columns=['予測子','先','c23','t23','c24','t24','c25','t25']);s=np.sign(R[['t23','t24','t25']]);R['mn']=np.where((s.nunique(axis=1)==1),R[['t23','t24','t25']].abs().min(axis=1),0);print(len(R),'検査 同符号',(R.mn>0).sum(),'(偶然は約25%) 最小|t|≥1',(R.mn>=1).sum(),f'(偶然の期待 {len(R)*2*.1587**3:.1f})');print(R.sort_values('mn',ascending=False).head(24).round(2).to_string(index=False))
