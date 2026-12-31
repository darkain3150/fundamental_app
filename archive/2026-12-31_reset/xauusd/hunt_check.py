"""T024 hunt.py の途中経過を、選択に使っていない月だけの口座で判定する。XAU_TF=60。
期間kで選んだ組を、CUT[k] から次の CUT まで(6か月)動かし、4期間=2024-01〜2025-12 の24か月をつなぐ。組み方4種は、結果を見る前に固定(2026-12-31)。
候補が出たら hunt_found.json を書いて終了コード9。2026年は読まない。判定の回数も記録する(回数が増えるほど偶然の合格が増える)。"""
from hunt import *
import why
RULES=['A 点の高い100本を均等','B 合成の安定度を上げる順に30本','C B+既存の流れ','D 月ごとの安定度を上げる順に30本']
def greedy(X,f,k=30,top=600):
    X=X[:,:top];c=np.zeros(len(X));pick=[]
    for _ in range(k):
        v=f(c[:,None]+X);v[pick]=-9e9;j=int(np.argmax(v));pick.append(j);c=c+X[:,j]
    return pick
def build(p,ref,delay=0):
    O={r:pd.Series(0.,p.ds) for r in RULES};n=0;info=[]
    for k,c in enumerate(CUT):
        fn=S+f'hunt_{k}.pkl'
        if not os.path.exists(fn): return None
        Z=pickle.load(open(fn,'rb'));it=sorted(Z['pool'].items(),key=lambda x:-x[1][0]);n+=Z['n']
        if len(it)<100: return None
        nd=int((p.ds<pd.Timestamp(c)).sum());e=pd.Timestamp(CUT[k+1]) if k<3 else pd.Timestamp('2026-01-01');mask=(p.ds>=pd.Timestamp(c))&(p.ds<e)
        X=np.array([v[1][:nd] for _,v in it],float).T;X=X/X.std(0);mi=p.ds[:nd].to_period('M');mi=(mi.year*12+mi.month).values;mi=mi-mi[0];A=(np.eye(mi[-1]+1)[mi]).T
        sh_=lambda Y:Y.mean(0)/Y.std(0);ms_=lambda Y:(lambda M:M.mean(0)/M.std(0))(A@Y)
        P={'A':list(range(100)),'B':greedy(X,sh_),'D':greedy(X,ms_)};cache={}
        def full(j):
            if j not in cache:
                s,_=p.run(it[j][0],delay=delay);cache[j]=np.zeros(len(p.ds)) if s is None else s/max(it[j][1][1][:nd].std(),1e-9)
            return cache[j]
        for r in RULES:
            s=why.norm_(pd.Series(sum(full(j) for j in P['B' if r[0]=='C' else r[0]]),p.ds))
            if r[0]=='C': s=s+ref
            O[r][mask]=s[mask].values
        info.append(dict(期間=k,組=Z['n'],残し=len(it),選ぶ期間の点=round(it[0][1][0],2)))
    return {r:s[s.index>='2024-01-01'] for r,s in O.items()},n,info
if __name__=='__main__':
    p=Parts();ref=pd.read_pickle(S+'hunt_ref.pkl').reindex(p.ds).fillna(0);o=build(p,ref)
    if o is None: print('まだ判定できる数がない');sys.exit()
    O,n,info=o;O1,_,_=build(p,ref,1);rows=[];found=[]
    for r in RULES:
        a,b1=why.brief(O[r]),why.brief(O1[r]);A=why.acct(O[r]);A=A[why.SAFE(A)];rows.append(dict(時刻=time.strftime('%m-%d %H:%M'),調べた組=n,組み方=r,シャープ=round(a['シャープ'],2),マイナス月=a['マイナス月'],隣り合う=a['隣り合う'],達成率最大=round(A[:,2].max(),2) if len(A) else np.nan,月平均最大=round(A[:,3].max()*100,2) if len(A) else np.nan,一分遅れシャープ=round(b1['シャープ'],2),候補=a['候補'] and b1['候補']))
        if rows[-1]['候補']: found.append(r)
    T=pd.DataFrame(rows);f='hunt_log.csv';T.to_csv(f,mode='a',header=not os.path.exists(f),index=False);print(T.to_string(index=False));print(info)
    pickle.dump(O,open(S+'hunt_oos.pkl','wb'))
    if found: json.dump(dict(rules=found,n=n),open(S+'hunt_found.json','w'),ensure_ascii=False);sys.exit(9)
