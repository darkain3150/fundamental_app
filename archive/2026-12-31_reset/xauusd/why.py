"""逆算の仕組み(R33): 候補が出なかった理由を、基準の側から売買の側へさかのぼって分ける。
使い方: port3.rep(...) を使う検証は、終了時に自動で why/<スクリプト名>.md を書く。取引の一覧まで分ける時は report(...) を直接呼ぶ。
内訳は結果を見た後の分解で、「原因の候補」まで。除いた結果・後から選んだ結果を候補として採らない(W020・W044)。先の値動きの予測力は測らない(R29)。"""
import os,sys,pickle,itertools,numpy as np,pandas as pd
from goal import path,judge,z_,cdf
S=os.environ['XAU_WORK'].rstrip('/')+'/';HERE=os.path.dirname(os.path.abspath(__file__))
FX=np.arange(.001,.0151,.001);TOT=.065;DAY=.03
def norm_(x):
    sd=x.rolling(120,min_periods=30).std().shift();return (x/sd).replace([np.inf,-np.inf],np.nan).clip(-6,6).fillna(0)
def acct(s):
    """資金の割合15通り×(目標で止めない/止める)。1行=割合,停止,達成率,月平均,マイナス連続,0.x%連続,最低,失格日"""
    nd=s.groupby(s.index.to_period('M')).size().values;v=s.values.astype(float);o=[]
    for lk in(0,1):
        for f in FX: m,lo,dq=path(v,nd,.99,1.,.0205,TOT,DAY,z_,cdf,f,lk);j=judge(m);o.append((f,lk,j[0],j[1],j[2],j[3],lo-1,dq))
    return np.array(o,float)
SAFE=lambda A:(A[:,6]>-TOT-1e-9)&(A[:,7]==0)
GOAL={'マイナス月が連続しない':lambda A:SAFE(A)&(A[:,4]==0),'0.x%の月が連続しない':lambda A:SAFE(A)&(A[:,5]==0),'8.5割の月で2%':lambda A:SAFE(A)&(A[:,2]>=.85),'月平均2%':lambda A:SAFE(A)&(A[:,3]>=.02),
  '一考の候補(連続なし+8.5割か平均2%)':lambda A:SAFE(A)&(A[:,4]+A[:,5]==0)&((A[:,2]>=.85)|(A[:,3]>=.02)),'原則(全月2%)':lambda A:SAFE(A)&(A[:,2]>=1)}
T_='一考の候補(連続なし+8.5割か平均2%)'
def gate(s,s1=None,n=300,seed=0):
    """候補と呼ぶための確認(T025で固定)。資金割合0.2〜1.5%を0.02%刻みで動かし、続けて10通り以上が基準を満たし、その真ん中の設定が、日々の損益の並べ替えn回の8割以上でも満たすこと。s1(1分遅れ)でも同じ設定が満たすこと。"""
    fs=np.arange(.002,.0151,.0002);nd=s.groupby(s.index.to_period('M')).size().values
    def ok(v,f,lk): m,lo,dq=path(v,nd,.99,1.,.0205,TOT,DAY,z_,cdf,f,lk);j=judge(m);return lo-1>-TOT-1e-9 and dq==0 and j[2]+j[3]==0 and (j[0]>=.85 or j[1]>=.02)
    g=np.random.default_rng(seed);v=s.values.astype(float);best=dict(続く設定=0,並べ替え=0.,候補=False)
    for lk in(0,1):
        z=[ok(v,f,lk) for f in fs];a=0
        for i in range(len(z)+1):
            if i<len(z) and z[i]: continue
            if i-a>best['続く設定']: best=dict(続く設定=i-a,資金割合=float(fs[(a+i-1)//2]),目標で止める=lk,並べ替え=0.,候補=False)
            a=i+1
    if best['続く設定']:
        f,lk=best['資金割合'],best['目標で止める'];best['並べ替え']=float(np.mean([ok(g.permutation(v),f,lk) for _ in range(n)]));best['候補']=bool(best['続く設定']>=10 and best['並べ替え']>=.8 and (s1 is None or ok(s1.values.astype(float),f,lk)))
    return best
def cons(b): b=np.asarray(b);return int((b[1:]&b[:-1]).sum())
def mm(s): return s.groupby(s.index.to_period('M')).sum()
def sh(s): return s.mean()/(s.std() or 1)*252**.5
def brief(s): m=mm(s);return dict(シャープ=sh(s),マイナス月=int((m<0).sum()),隣り合う=cons(m<0),候補=bool(GOAL[T_](acct(s)).any()))
def need(s,top=14.):
    """日々のばらつきをそのままに平均だけを足し、各基準が満たされ、さらに0.5足しても崩れない最小のシャープ。"""
    sd=s.std();b=sh(s);g=np.r_[b,np.arange(np.ceil(b*4+1e-9)/4,top+.51,.25)];P=[acct(s+(x-b)*sd/252**.5) for x in g];R={}
    for k,f in GOAL.items():
        ok=[bool(f(A).any()) for A in P];R[k]=next((g[i] for i in range(len(g)-2) if all(ok[i:i+3])),np.nan)
    return R
def load(fs,ds):
    """1時間足の取引の一覧。fs=((ファイル,仮説の一覧),...)"""
    bt=pd.DatetimeIndex(pickle.load(open(S+'bars60.pkl','rb'))['t']);rows=[]
    for fn,L_ in fs:
        R=pickle.load(open(S+fn,'rb'));assert len(R)==len(L_)
        for x,q in zip(L_,R):
            a='買' if x[0]=='B' else '売'
            for z in (q[0] if isinstance(q,tuple) else q): rows.append((bt[int(z[0])],a,x[1],a+x[2],z[3]/z[4],z[3]*10,.4/z[4],(z[2]-z[1])/60,int(z[5])))
    q=pd.DataFrame(rows,columns=['t','向き','考え方','仮説','R','pips','費用','保有h','決済']);q['d']=q.t.dt.normalize();q['時']=q.t.dt.hour;return q[(q.d>=ds[0])&(q.d<=ds[-1])].reset_index(drop=True)
def split(q,isbad):
    """負けた月と他の月の1回あたりの差を、勝率・勝ちの幅・負けの幅に分ける(並べる順の平均)。"""
    g=lambda x:((x.R>0).mean(),x.R[x.R>0].mean(),x.R[x.R<=0].mean());A,B=g(q[~isbad]),g(q[isbad]);f=lambda p,w,l:p*w+(1-p)*l;o=np.zeros(3)
    for pm in itertools.permutations(range(3)):
        c=list(A)
        for i in pm: v=f(*c);c[i]=B[i];o[i]+=(f(*c)-v)/6
    return A,B,o,f(*A),f(*B)
def tab(rows,cols): return '\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]+['| '+' | '.join(str(x) for x in r)+' |' for r in rows])
def report(name,s,X=None,q=None,base=None,wt=1.,start='2023-07',seed=0,draws=60):
    """s=口座に入れる日次損益(標準偏差を約1にそろえたもの)。X=部品ごとの日次損益の表。q=取引の一覧。base=足し合わせる既存の流れ(部品ではない)。返り値=(本文,一覧の行)"""
    st=pd.Period(start);cut=lambda x:x[x.index.to_period('M')>=st];s=cut(s);A=acct(s);M=mm(s);isb=M<0;bad=M.index[isb];b0=brief(s);now=sh(s);out=[];w=out.append
    mk=lambda x:cut((lambda o:o if base is None else base+wt*o/max(o.std(),1e-9))(norm_(x)))
    w(f'## {name}\n');w(f'期間 {M.index[0]}〜{M.index[-1]}({len(M)}か月)。シャープ{now:.2f}、マイナス月{b0["マイナス月"]}(隣り合い{b0["隣り合う"]})。判定: {"候補の水準あり" if b0["候補"] else "候補なし"}\n')
    if b0['候補']: return '\n'.join(out),[]
    N=need(s);gap=N[T_]-now;ok=A[SAFE(A)];w('### 1. 基準ごとの不足\n')
    if len(ok):
        i,j=ok[ok[:,2].argmax()],ok[ok[:,3].argmax()];z=ok[:,4]+ok[:,5]==0
        w(f'- 内部上限(日次3%・全体6.5%)を守れるのは、資金の割合15通り×目標で止める/止めないの30通り中{len(ok)}通り。その中で最も高い達成率は{i[2]*100:.0f}%(1日の幅{i[0]*100:.1f}%)、最も高い月平均は{j[3]*100:+.2f}%(同{j[0]*100:.1f}%)。')
        w(f'- マイナス月が連続しないのは{int((ok[:,4]==0).sum())}通り、0.x%の月が連続しないのは{int((ok[:,5]==0).sum())}通り、両方は{int(z.sum())}通り。'+(f'両方を満たす中の達成率は最大{ok[z][:,2].max()*100:.0f}%。' if z.any() else ''))
    else: w('- 内部上限を守れる資金の割合がない。')
    w('\n### 2. 基準から逆算した必要量(日々のばらつきを変えず、平均だけを足した時)\n');w(tab([(k,'14でも届かない' if np.isnan(v) else f'{v:.2f}','—' if np.isnan(v) else f'{v-now:+.2f}') for k,v in N.items()],('基準','必要なシャープ','今との差')))
    fx=[];add=lambda k,z,kind,note='':fx.append((k,brief(z),kind,note))
    if q is not None:
        idx=X.index;day=lambda k:k.groupby('d').R.sum().reindex(idx).fillna(0);z=q[q.d.dt.to_period('M')>=st];t=f'\n- 取引は月平均{len(z)/len(M):.0f}回、1回あたり{z.R.mean():+.3f}R({z.pips.mean():+.1f}pips)、往復の費用は1回{z.費用.mean():.3f}R。'
        if base is None and gap==gap: k_=cut(day(q)).std()/252**.5*gap/(len(z)/len(s));t+=f'候補の水準には、同じ回数と同じばらつきのまま1回あたりさらに約{k_:.3f}Rが要る(費用の{k_/z.費用.mean():.1f}倍)。'
        w(t);z=q.copy();z['R']=z.R+z.費用;add('往復の費用が0',mk(day(z)),'売買');z=q.copy();z['R']=z.R.clip(lower=-1);add('損切りの滑りと費用が0(負けは最大1R)',mk(day(z)),'売買')
        if q.向き.nunique()>1:
            for a in('買','売'): add(f'{a}だけにする',mk(day(q[q.向き==a])),'向き')
        gk=q.groupby('考え方').R.sum().sort_values();hk=q.groupby('時').R.sum().sort_values();bh=sorted(hk.index[:3]);add(f'最も悪い考え方({gk.index[0]} {gk.iloc[0]:+.0f}R)を除く',mk(day(q[q.考え方!=gk.index[0]])),'後から選ぶ');add(f'最も悪い3つの時刻({"・".join(map(str,bh))}時)を除く',mk(day(q[~q.時.isin(bh)])),'後から選ぶ')
    if X is not None and X.shape[1]>1:
        X=X.fillna(0);P=cut(X);c=P.sum();g=np.random.default_rng(seed);V=X.values;n_=len(V);o=[]
        for _ in range(draws): r=g.integers(20,n_-20,V.shape[1]);o.append(brief(mk(pd.Series(V[(np.arange(n_)[:,None]+r)%n_,np.arange(V.shape[1])].sum(1),X.index))))
        md={k:float(np.median([x[k] for x in o])) for k in('シャープ','マイナス月','隣り合う')};hit=np.mean([x['候補'] for x in o]);md['候補']=hit>=.5;fx.append((f'部品どうしの負ける日の重なりをなくす(部品ごとに日付をずらす{draws}回の中央)',md,'重なり',f'届いた割合{hit*100:.0f}%'))
        pos=c.index[c>0];add('後から見て赤字の部品をすべて除く',mk(X[pos].sum(axis=1)),'後から選ぶ',f'{len(pos)}/{len(c)}本') if 0<len(pos)<len(c) else None
        if len(c)>20: add('後から見て上位20本だけ',mk(X[c.sort_values(ascending=False).index[:20]].sum(axis=1)),'後から選ぶ')
    w('\n### 3. 1つだけ理想どおりだった場合(上限の目安。候補ではない)\n');w(tab([(k,f"{v['シャープ']:.2f}",f"{v['シャープ']-now:+.2f}",f"{v['マイナス月']:.0f}",f"{v['隣り合う']:.0f}",'届く' if v['候補'] else '届かない',kd+(' '+nt if nt else '')) for k,v,kd,nt in fx],('もし','シャープ','差','マイナス月','隣り合い','候補の水準','種類')) if fx else '部品の一覧がないため分けられない。')
    w('\n### 4. マイナス月の中身\n');D=[]
    for p in bad:
        x=np.sort(s[s.index.to_period('M')==p].values);D.append(int(np.argmax(x.sum()-np.cumsum(x)>=0))+1)
    run=[p for p in bad if (p-1) in bad or (p+1) in bad];w(f'- 連続に入っているマイナス月: {", ".join(map(str,run)) if run else "なし"}')
    if D: w(f'- 悪い日を何日除けばプラスに戻るか: 中央{np.median(D):.0f}日(最小{min(D)}、最大{max(D)})。2日以内で戻る月は{sum(k<=2 for k in D)}/{len(D)}。')
    if q is not None and len(bad):
        z=q[q.d.dt.to_period('M')>=st];nb=z.d.dt.to_period('M').isin(bad);a,b,o,ea,eb=split(z,nb);J={1:'損切り',2:'可変決済',3:'引け',4:'追従'}
        w(f'- 1回あたり: 他の月{ea:+.3f}R→負けた月{eb:+.3f}R。差の内訳は、勝率の低下{o[0]:+.3f}({a[0]*100:.0f}%→{b[0]*100:.0f}%)、勝ちの幅{o[1]:+.3f}({a[1]:.2f}→{b[1]:.2f}R)、負けの幅{o[2]:+.3f}({a[2]:.2f}→{b[2]:.2f}R)。月の回数は{(~nb).sum()/(len(M)-len(bad)):.0f}→{nb.sum()/len(bad):.0f}回。')
        w(f'- 負けた月の合計{z.R[nb].sum():+.0f}Rのうち、費用は{-z.費用[nb].sum():+.0f}R。向き別: '+'、'.join(f'{k}{v:+.0f}R' for k,v in z[nb].groupby('向き').R.sum().items())+'。決済別: '+'、'.join(f'{J[k]}{v:+.0f}R(他の月{z[~nb&(z.決済==k)].R.sum():+.0f}R)' for k,v in z[nb].groupby('決済').R.sum().items())+'。')
    if X is not None and X.shape[1]>1:
        m=P.groupby(P.index.to_period('M')).sum();act=m!=0;r=((m<0)&act).sum(axis=1)/act.sum(axis=1);vr=m.sum(axis=1).var()/m.var().sum();w(f'- 赤字の部品の割合(中央): 負けた月{r[isb].median()*100:.0f}%、他の月{r[~isb].median()*100:.0f}%。月の損益の分散は、部品が無関係な場合の{vr:.1f}倍で、{X.shape[1]}本は無関係な約{X.shape[1]/vr:.0f}本分にあたる。')
    try:
        B=pickle.load(open(S+'bars60.pkl','rb'));c_=pd.Series(np.asarray(B['c'],float),pd.DatetimeIndex(B['t']));dc=c_.groupby(c_.index.normalize()).last();dr=dc.diff();pm=dr.index.to_period('M');F=pd.DataFrame({'月の騰落%':dc.groupby(pm).last().pct_change()*100,'進み具合(月の騰落÷日々の動きの合計)':dr.groupby(pm).sum().abs()/dr.abs().groupby(pm).sum(),'1日の動きの平均%':(dr.abs()/dc.shift()).groupby(pm).mean()*100,'前日と逆に動いた日の割合':(np.sign(dr)*np.sign(dr.shift())<0).groupby(pm).mean()}).reindex(M.index)
        w('\n### 5. 負けた月の値動きの形(済んだ月どうしの比較。先のことは言えない)\n');w(tab([(k,f'{F[k][isb].median():.2f}',f'{F[k][~isb].median():.2f}') for k in F],('項目(中央)','負けた月','他の月')))
    except (FileNotFoundError,KeyError): w('\n1時間足の終値がないため、値動きの形は出せない。')
    rk=sorted([(v['シャープ']-now,k,v) for k,v,kd,_ in fx if kd!='後から選ぶ'],key=lambda x:-x[0]);w('\n### 6. 理由の順位(理想どおりに直した時の上がり幅)\n')
    for i,(u,k,v) in enumerate(rk,1): w(f'{i}. {k}: シャープ{u:+.2f}'+('' if gap!=gap else f'(不足の{u/gap*100:.0f}%)')+('。これだけで届く。' if v['候補'] else '。これだけでは届かない。'))
    if not rk: w('部品の一覧がないため順位は出せない。')
    hs=[v for k,v,kd,_ in fx if '赤字の部品' in k or '上位20' in k]
    if hs: w('\n- 箱か取り出しか: '+('後から見て良い部品だけを集めれば届く。結果を知って選んだ甘い値なので「材料がある」証拠にはならないが、「取り出しの不足」を否定できない。' if any(v['候補'] for v in hs) else '後から見て良い部品だけを集めても届かない。取り出し方だけを変えても、今の箱の材料では足りない。'))
    return '\n'.join(out),[(name,round(now,2),N[T_],rk[0][1] if rk else '部品の一覧なし',round(rk[0][0],2) if rk else np.nan)]
def write(key,parts,note=''):
    os.makedirs(HERE+'/why',exist_ok=True);p=f'{HERE}/why/{key}.md';open(p,'w').write(f'# {key}: 候補が出なかった理由の逆算\n\nwhy.py が自動で書いた。内訳は結果を見た後の分解で、原因の候補まで。理想の場合や後から選んだ場合を候補として採らない。{note}\n\n'+'\n\n'.join(x[0] for x in parts)+'\n')
    f=HERE+'/why/index.csv';d=pd.DataFrame([(key,*r) for x in parts for r in x[1]],columns=['検証','口座','シャープ','必要なシャープ','最も大きい理由','上がり幅'])
    if os.path.exists(f): o=pd.read_csv(f);d=pd.concat([o[o.検証!=key],d])
    d.to_csv(f,index=False);print('逆算を書いた:',os.path.relpath(p,HERE))
REG=[]
def reg(nm,s,X=None,q=None): REG.append((nm.strip(),s.copy(),X,q))
def auto():
    """検証の終了時に自動で呼ばれる。候補の水準の口座がなければ、シャープの高い3つについて逆算を書く。"""
    R=[x for x in REG if x[1].std()>0]
    if not R: return
    h=[x[0] for x in R if brief(x[1])['候補']]
    if h: print('候補の水準を満たす口座があるので逆算は書かない:',h);return
    R=sorted(R,key=lambda x:-sh(x[1]))[:3];write(os.path.splitext(os.path.basename(sys.argv[0]))[0],[report(n,s,X=X,q=q,start=str(s.index[0].to_period('M'))) for n,s,X,q in R],f' 動かした口座{len(REG)}のうち、シャープの高い3つ。')
def cure(name,base,new,start='2023-07'):
    """逆算した理由に効いたか。base=元の口座、new=足す側(どちらも日次)。new が、base の負けた月で勝っているか・月の負けが重ならないか・不足が縮むかを出す。"""
    cut=lambda x:x[x.index.to_period('M')>=pd.Period(start)];B,N_=cut(base),cut(new);b,n=mm(B),mm(N_);z=b<0;sm=B/B.std()+.5*N_/(N_.std() or 1);o,p=brief(B),brief(sm);g=lambda x:need(x)[T_]-sh(x)
    return f'- {name}: 元の口座が負けた{int(z.sum())}か月での合計{n[z].sum():+.1f}、他の月{n[~z].sum():+.1f}。両方が負けた月{int((z&(n<0)).sum())}(無関係なら{z.mean()*(n<0).mean()*len(b):.1f})。0.5の重みで足すと、シャープ{o["シャープ"]:.2f}→{p["シャープ"]:.2f}、マイナス月{o["マイナス月"]}→{p["マイナス月"]}、隣り合い{o["隣り合う"]}→{p["隣り合う"]}、候補の水準までの不足{g(B):.2f}→{g(sm):.2f}。'
