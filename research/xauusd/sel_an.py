"""T025 残し方の比較。期間ごとに、CUT より前の損益だけで残し、次の6か月を均等に持つ。決まりは結果を見る前に固定(2026-12-31)。XAU_TF=60。"""
import os,pickle,numpy as np,pandas as pd,why
S=why.S;CUT=['2024-01-01','2024-07-01','2025-01-01','2025-07-01','2026-01-01']
W=[k for k in range(4) if os.path.exists(S+f'sel_{k}.npy')];D=np.concatenate([np.load(S+f'sel_{k}.npy') for k in W]).astype(np.float32);Q=[pickle.load(open(S+f'sel_{k}.pkl','rb')) for k in W];ds=Q[0][0];I=[x for q in Q for x in q[1]]
fam=np.array([x[0] for x in I]);buy=np.array([x[1] for x in I]);mon=ds.to_period('M');mi=(mon.year*12+mon.month).values;mi=mi-mi[0];A=np.eye(mi[-1]+1,dtype=np.float32)[mi]
ref=pd.read_pickle(S+'hunt_ref.pkl').reindex(ds).fillna(0);print('組',len(D),'入る条件',len(np.unique(fam)))
_,fi=np.unique(fam,return_inverse=True);g=np.random.default_rng(0);M_=D@A
def pick(nd,side):
    m=mi[nd-1]+1;M=M_[:,:m];n=(D[:,:nd]!=0).sum(1);tot=M.sum(1);ok=(n>=3*m)&(side)
    t=np.where(ok,M.mean(1)/np.maximum(M.std(1),1e-6),-9);k=max(int(ok.sum()*.01),30);o={}
    o['0 無作為(回数の条件だけ)']=ok;o['1 上位1%(月の安定度)']=t>=np.sort(t)[-k]
    B=[M[:,j:j+3].sum(1) for j in range(m%3,m,3)];o['2 3か月の区切りすべてで黒字']=ok&(np.min(B,0)>0)
    per=tot/np.maximum(n,1);o['3 回数が少なく1回あたり0.15R超']=ok&(n<=6*m)&(per>.15)
    cnt=np.bincount(fi,ok);ft=np.bincount(fi,np.where(ok,t,0))/np.maximum(cnt,1);good=np.where(cnt>=5,ft,-9);kk=max(int((cnt>=5).sum()*.01),10);o['4 入る条件の8通りの平均が上位1%']=ok&(good[fi]>=np.sort(good)[-kk])
    pos=np.bincount(fi,ok&(tot>0))/np.maximum(cnt,1);o['5 8通りすべてが黒字の入る条件']=ok&(cnt[fi]>=5)&(pos[fi]==1);return o
R=[]
for sn,sd in (('買い',buy),('売り',~buy),('両方',np.ones(len(D),bool))):
    O={};N={}
    for k in range(4):
        nd=int((ds<pd.Timestamp(CUT[k])).sum());mk=(ds>=pd.Timestamp(CUT[k]))&(ds<pd.Timestamp(CUT[k+1]))
        for r,z in pick(nd,sd).items():
            s=pd.Series(D[z].sum(0) if z.any() else np.zeros(len(ds)),ds);O.setdefault(r,pd.Series(0.,ds))[mk]=why.norm_(s)[mk].values;N.setdefault(r,[]).append(int(z.sum()))
            if z.any(): R.append((sn,r,k,z.sum(),D[z][:,mk].sum()/max((D[z][:,mk]!=0).sum(),1),D[z][:,:nd].sum()/max((D[z][:,:nd]!=0).sum(),1)))
    for r,s in O.items():
        s=s[s.index>='2024-01'];x=why.brief(s);y=why.brief(s+ref[s.index]);print(f"{sn} {r:24s} 本数{N[r]} シャープ{x['シャープ']:.2f} マイナス月{x['マイナス月']}/24 隣{x['隣り合う']} 候補{x['候補']} | 既存+ シャープ{y['シャープ']:.2f} {y['マイナス月']}/{y['隣り合う']} 候補{y['候補']}")
s=ref[ref.index>='2024-01'];x=why.brief(s);print('既存だけ',x)
T=pd.DataFrame(R,columns=['側','決まり','期間','本数','後の1回R','前の1回R']);print(T.pivot_table(index=['側','決まり'],columns='期間',values=['前の1回R','後の1回R']).round(3).to_string())
