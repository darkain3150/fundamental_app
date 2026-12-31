"""T029 取り出し(R23)を、共通の制限なし(R35)の1時間足の仮説374本と1分足用24本で。場面・組み方・選ぶ期間は pick_hunt.py と同じ(組は仮説1本ごと)。引数=場面の日付をずらす営業日。XAU_TF=60。"""
from pick_hunt import *
a=pickle.load(open(S+'free60.pkl','rb'));b=pickle.load(open(S+'free10.pkl','rb'));K={**a[1],**b[1]};p=Parts();ds=p.ds;assert ds.equals(a[0]) and ds.equals(b[0])
X=np.array([why.norm_(pd.Series(v,ds)).values for v in K.values()]).T;B=np.array([k[1]=='B' for k in K]);nm,Q=scenes(p);p=None
mc=lambda s:(lambda x:f"シャープ{x['シャープ']:.2f} マイナス月{x['マイナス月']} 隣{x['隣り合う']}")(why.brief(s))
for d in [int(x) for x in sys.argv[1].split(',')]:
    q=np.roll(Q,d,axis=1) if d else Q
    for n,m in (('買いだけ',B),('買いと売り',B|~B)):
        O,c=run(X[:,m],q,ds,2,np.random.default_rng(29))
        for r,s in O.items(): print(d,n,r,mc(s),'| 既存+ シャープ0 マイナス月0 | 確認',why.gate(s,n=100),flush=True)
        if not d: print('調べた組',c);pickle.dump(O,open(S+f'pickfree_{n}.pkl','wb'))
