"""hunt.py の点検: 元の仮説をそのまま部品から組み直した時、元の計算(run_one)と一致するか。選ぶ期間で切った計算が、全期間の計算の前半と一致するか。速さ。"""
from hunt import *
p=Parts();b,G=p.b,p.G;print({a:(len(q['E']),len(q['X']),len(q['ST']),len(q['TR'])) for a,q in p.side.items()});print('同じ名前で値が違う状態量',p.dup);bad=cmp=0;H={a:[x for x in L4+L5+L6+L7+L8+L9 if x[0]==a] for a in 'BS'};day=b.F['day']
for a in 'BS':
    q=p.side[a]
    for x,g in zip(H[a],q['par']):
        if x[5] or len(g[0])!=len(set(cutat(x[4],'&'))): continue   # 待つ注文と、部品から外した条件を含むものは比べない
        s,n=p.run((a,)+g);r,_=run_one(b,G,x,cap=CAP)
        if s is None: continue
        t=np.zeros(len(p.ds));d=p.dn[r[:,0].astype(int)];np.add.at(t,d[d>=0],(r[:,3]/r[:,4])[d>=0]);cmp+=1
        if not np.allclose(s,t): bad+=1;print('不一致',x[2],s.sum(),t.sum())
print('比べた仮説',cmp,'不一致',bad)
# 材料の仮説(5巡目)は、保存済みの取引とも照合する
z=pickle.load(open(S+'cap10_5.pkl','rb'));print('5巡目の保存形式',type(z),len(z))
g=np.random.default_rng(0);nd=int((p.ds<pd.Timestamp(CUT[1])).sum());u=int(np.flatnonzero(p.dn>=nd)[0]);c=w=0;Q=[make(p,g,[]) for _ in range(3000)];t0=time.time()
for q in Q[:1500]:
    x,_=p.run(q,u);y,_=p.run(q)
    if x is not None and y is not None: c+=1;w+=not(np.allclose(x[:nd],y[:nd]) and x[nd:].sum()==0)
print('期間で切った計算',c,'不一致',w);t0=time.time()
for q in Q: p.run(q,u)
print('1秒あたり',int(len(Q)/(time.time()-t0)))
