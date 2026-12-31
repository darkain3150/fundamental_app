"""16巡目の集計。r16.py の後に使う"""
import numpy as np,pandas as pd,r7
D_=r7.D;R=pd.read_parquet(D_+'r16.pq');S=pd.read_parquet(D_+'r16sig.pq');R['r_']=R.q/R.S
import tk
E={1:'反対側',2:'真ん中',3:'窓の終わり'};B=R[(R.k==0)];ms=lambda s:pd.Timestamp(s).value//10**6
print('時刻の確認(サーバー時)',sorted(pd.to_datetime(S[S.way==1]['T'],unit='ms',utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None).add(pd.Timedelta('7h')).dt.hour.unique()))
st=tk.stops(S['T'].values);aim=lambda ex:np.where(S.d<0,S.c0-(S.lo if ex==1 else (S.hi+S.lo)/2),(S.hi if ex==1 else (S.hi+S.lo)/2)-S.c0)
for ex in(1,2,3):
    a=np.ones(len(S),bool) if ex==3 else aim(ex)>400;x=S.wend.values>S['T'].values if ex==3 else np.ones(len(S),bool);n=len(B[(B.ex==ex)&(B.dl==300)]);want=(~st&a&x).sum();print(E[ex],'合図',len(S),'停止',st.sum(),'幅が費用以下',(~st&~a).sum(),'窓の終わりの足',(~st&a&~x).sum(),'入るはず',want,'記録',n,'気配なし',want-n)
seg=lambda z,A:[z[(z['T']>=ms(p))&(z['T']<ms(q))] for p,q in A];ok=0
for (tf,w,ex),g in R.groupby(['tf','way','ex']):
    for nm,d in(('買',(1,)),('売',(-1,)),('両',(1,-1))):
        h=g[g.d.isin(d)];b=h[(h.k==0)&(h.dl==300)];l=h[(h.k==0)&(h.dl==1000)];q=h[h.dl==300];q=pd.concat(seg(q,r7.SEL)).groupby('k').r_.mean();pc=(q[1:]<q[0]).mean();mean=lambda z,A:[round(y.q.mean()/100) for y in seg(z,A)];s=min(y.q.mean() for y in seg(b,r7.SEL)+seg(l,r7.SEL))>0 and pc>=.95;ok+=s;c=min(y.q.mean() for y in seg(b,r7.CON))>0
        print(f'M{tf} 読み方{w} {E[ex]} {nm} 件数{len(b)} 選ぶ{mean(b,r7.SEL)} 順位{pc*100:.0f} 確{mean(b,r7.CON)} 最後{mean(b,r7.FIN)} 平均{b.q.mean()/100:.1f}pips 勝率{(b.q>0).mean()*100:.0f} 保有分{((b.to-b.ti)/6e4).median():.0f} 10秒未満{((b.to-b.ti)<1e4).mean()*100:.1f}%','★選' if s else '','★確' if s and c else '')
print('通過',ok)
b=B[(B.dl==300)&(B.tf==15)&(B.way==1)];print(b.groupby(['ex','z','d']).q.agg(['size',lambda x:round(x.mean()/100,1)]).unstack().to_string())
