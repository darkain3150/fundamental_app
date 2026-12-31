"""T021 ④負ける月の重なり ⑥場面で決める取り出し(成績を使わない)。1時間足の278本。場面の日付をずらした場合と比べる(R29)。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from port5 import *
from logics6 import L6
from logics7 import L7
# 1時間足の取引を集める(判断した足の時刻が要るので box60 側の足で読み直す)
import pickle
bars=pickle.load(open(S+'bars60.pkl','rb'));t60,c60=bars['t'],bars['c'];dv=pd.DatetimeIndex(t60).normalize();rows=[]
for fn,L_ in(('box4_tr.pkl',L4),('box5h_tr.pkl',L5),('box6h_tr.pkl',L6),('box7h_tr.pkl',L7)):
    R=pickle.load(open(S+fn,'rb'));assert len(R)==len(L_)
    for x,q in zip(L_,R):
        r=q[0] if isinstance(q,tuple) else q
        for z in r: i=int(z[0]);s=1 if x[0]=='B' else -1;rows.append((dv[i],s,x[2]+str(s),x[1],s*(c60[i]-c60[max(i-24,0)])>0,z[3]/z[4]))
Q=pd.DataFrame(rows,columns=['d','s','n','k','w','R']);Q=Q[(Q.d>=ds[0])&(Q.d<=ds[-1])];cl_=Q.groupby('n').w.mean()>.5;Q['順']=Q.n.map(cl_)
D=b.A.D;pc=D.c.shift();d20=D.c.rolling(20).mean().shift();er=((D.c-D.c.shift(10)).abs()/D.c.diff().abs().rolling(10).sum()).shift();u=(er>=.35)&(pc>d20)&(d20>d20.shift(3));v=(er>=.35)&(pc<d20)&(d20<d20.shift(3));sc=pd.Series(np.where(u,1,np.where(v,-1,0)),D.index).reindex(ds)
TB={'A 上昇は買い・下降は順張りの売り・もみ合いは逆張り':lambda q,z:((z==1)&(q.s==1))|((z==-1)&(q.s==-1)&q.順)|((z==0)&~q.順),'B 流れの日は順張り・もみ合いは逆張り':lambda q,z:((z!=0)&q.順)|((z==0)&~q.順),'C 上昇は買い・下降は売り・もみ合いは休む':lambda q,z:((z==1)&(q.s==1))|((z==-1)&(q.s==-1)),'D Cに加え、もみ合いは箱の仮説だけ':lambda q,z:((z==1)&(q.s==1))|((z==-1)&(q.s==-1))|((z==0)&(q.k=='もみ合い'))}
def day_(q): return q.groupby('d').R.sum().reindex(ds).fillna(0)
def nrm(x): sd=x.rolling(120,min_periods=30).std().shift();return (x/sd).replace([np.inf,-np.inf],np.nan).clip(-6,6).fillna(0)
print('取引',len(Q),'仮説',Q.n.nunique(),'順張り',int(cl_.sum()),'逆張り',int((~cl_).sum()),'場面の日数',sc.value_counts().to_dict())
Q['z']=Q.d.map(sc);Q['売買']=Q.s.map({1:'買',-1:'売'});T=Q.groupby(['z','売買','順']).R.agg(['size','sum']);T['1回']=T['sum']/T['size'];print(T.round(3).to_string());print(Q.groupby(['z','売買',Q.d.dt.year]).R.sum().unstack().round(1).to_string())
M=lambda q:day_(q).groupby(mon).sum()
bx=Q[(Q.k=='もみ合い')];ob=Q[(Q.s==1)&~Q.k.isin(['もみ合い','円建て','金銀比','日足の形','週足の形'])]
for nm,q in(('もみ合いの買い',bx[bx.s==1]),('もみ合いの売り',bx[bx.s==-1]),('もみ合い全部',bx)): x,y=M(q),M(ob);print(nm,'マイナス月',(x<0).sum(),'/ 4〜6巡目の買い',(y<0).sum(),'両方',((x<0)&(y<0)).sum(),'独立なら',round((x<0).mean()*(y<0).mean()*36,1),'買いが負けた月の合計',round(x[y<0].sum(),1))
rep('常に全部',nrm(day_(Q)),'2023-07');rep('買いだけ常に',nrm(day_(Q[Q.s==1])),'2023-07')
for nm,f in TB.items():
    o=nrm(day_(Q[f(Q,Q.z)]));print('■',nm);rep('  場面で取り出す',o,'2023-07');rep('  既存の流れ+',q0+.5*o/max(o.std(),1e-9),'2023-07');r=[]
    for k in(40,80,120,160,200,240,300,360,420,480,540):
        z=Q.d.map(pd.Series(np.roll(sc.values,k),ds));x=day_(Q[f(Q,z)]);x=x[x.index>='2023-07'];y=x.groupby(x.index.to_period('M')).sum();r.append((x.sum(),(y<0).sum(),cons(y<0)))
    x=day_(Q[f(Q,Q.z)]);x=x[x.index>='2023-07'];y=x.groupby(x.index.to_period('M')).sum();r=np.array(r);print(f'  実際 {x.sum():+.1f}R マイナス月{(y<0).sum()} 隣{cons(y<0)} / 場面をずらした11通り 合計{r[:,0].min():+.1f}〜{r[:,0].max():+.1f} 実際以上{(r[:,0]>=x.sum()).sum()} マイナス月{r[:,1].min():.0f}〜{r[:,1].max():.0f} 実際以下{(r[:,1]<=(y<0).sum()).sum()}')
