"""235巡目: ループの全研究を3版を相手に1回だけ測り直す。決めごとは TICK_RESULTS.md。2026年は読まない"""
import sys,os,json;sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/loop_now',H+'/loop']
import numpy as np,now,loop,engine
W=os.environ['XAU_WORK']+'/';D=W+'loop_now/';S={s:engine.Side(D+s+'.npz') for s in'AB'};nA,nB=(int(S[s].wk.sum()) for s in'AB');n=nA+nB;YR=engine.YR
L=[json.loads(x) for x in open(D+'ledger.jsonl') if x.endswith('}\n')];raw=np.fromfile(D+'daily.f2','f2');k=min(len(L),len(raw)//n);X=raw[:k*n].reshape(k,n).astype('f8');I=[i for i in range(k) if not L[i]['flip'] and X[i].std()>0];X=X[I];fam=np.array([L[i]['cfg']['系統'] for i in I]);ids=np.array([L[i]['id'] for i in I])
z=np.load(W+'r235/p3.npz');q=dict(zip(z['d'].tolist(),z['y'].tolist()));d={s:np.unique(S[s].day)[S[s].wk].astype(int) for s in'AB'};p3={s:np.array([q.get(a,np.nan) for a in d[s]]) for s in'AB'};print('研究',len(I),'日数',nA,nB,'3版の欠け',[int(np.isnan(p3[s]).sum()) for s in'AB']);p3={s:np.nan_to_num(v) for s,v in p3.items()}
sl=dict(A=slice(0,nA),B=slice(nA,n));ho={s:S[s].h[S[s].wk] for s in'AB'};c2={s:S[s].c[S[s].wk] for s in'AB'};ir=lambda y:float(y.mean()/y.std()*YR);print('候補2・3版の年率',[round(ir(c2[s]),2) for s in'AB'],[round(ir(p3[s]),2) for s in'AB'],'相関',[round(float(np.corrcoef(c2[s],p3[s])[0,1]),2) for s in'AB'])
Y=np.empty_like(X)
for s,o in(('A','B'),('B','A')):
    M=np.c_[np.ones(len(p3[o])),p3[o],ho[o]];b=np.linalg.pinv(M)@X[:,sl[o]].T;Y[:,sl[s]]=X[:,sl[s]]-(np.c_[p3[s],ho[s]]@b[1:]).T
sc=lambda Z:np.c_[Z[:,:nA].mean(1)/Z[:,:nA].std(1),Z[:,nA:].mean(1)/Z[:,nA:].std(1)]*YR
v0,v1=sc(X),sc(Y);r=lambda a:np.argsort(np.argsort(a));print('順位の一致',round(float(np.corrcoef(r(v0.mean(1)),r(v1.mean(1)))[0,1]),3),'平均',v0.mean(0).round(2),v1.mean(0).round(2));T=[]
for nm,Z,c in(('候補2',X,c2),('3版',Y,p3)):
    p,a,pos,line=loop.bookline(Z,fam,nA);y=(Z[p]/Z[p].std(1)[:,None]).sum(0);g=[ir(c[s]/c[s].std()+.5*y[sl[s]]/y[sl[o]].std())-ir(c[s]) for s,o in(('A','B'),('B','A'))];T.append(set(p));print('相手',nm,'組の値',round(a,2),'位置',round(pos,1),'線',round(line,2),'足した差 A・B',np.round(g,3),'上位',[(int(ids[i]),fam[i]) for i in p][:12])
print('上位12の重なり',len(T[0]&T[1]));w=np.array([[e['ir'] for e in L[i]['d']] if all(L[i]['d']) else [-9,-9] for i in I]);print('単独が両側1.5以上',int((w.min(1)>=1.5).sum()),'1.0以上',int((w.min(1)>=1).sum()),'最高',w.min(1).max())
# 並べるだけ: 2021〜23年で選び2024〜25年で測った値だけで上位12を組む
B_=Y[:,nA:];U=B_/B_.std(1)[:,None];U0=U-U.mean(1)[:,None];v=v1[:,1];p=loop.pick(v,fam);a=ir(U[p].sum(0));G=np.random.default_rng(235).choice([-1.,1.],(nB,400));R=U0@G/nB*YR;u=[]
for j in range(400): q_=loop.pick(R[:,j],fam);u.append(ir(U0[q_].sum(0)*G[:,j]))
print('古→新だけ 組の値',round(a,2),'位置',round(float((np.array(u)<a).mean()*100),1),'線',round(float(np.percentile(u,95)),2))
