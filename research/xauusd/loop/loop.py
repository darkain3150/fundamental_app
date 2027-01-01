"""自己改善する探索ループ。決めごとは README.md。使い方: loop.py [同時に動かす数] [研究の数の上限]"""
import os,sys,json,time,fcntl,collections,numpy as np,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../mine']
import engine,gate
from engine import W,Side
J=json.load(open(H+'/../mine/lex_parts.json'));ADD=json.load(open(H+'/added.json'));J['T']+=ADD['T'];J['F']+=ADD['F'];FT=sorted({f for _,f in J['T']});FF=sorted({f for _,f in J['F']})
LV=dict(系統=FT+['混ぜる'],場面の数=[0,1,2,3],場面の種類=FF+['混ぜる'],先の出来事=[0,1],終わり方=['時間','追う損切り','損切りと利確','合図','混ぜる'],向き=['買い','売り','両方'],試す数=[300,1500,6000,20000],残す数=[1,5,20,60])
KEY=[(k,v) for k in LV for v in LV[k]];IX={a:i+1 for i,a in enumerate(KEY)};LED=os.environ.get('LOOP_DIR',W)
def setup(flip=None):
    global A,B,BL,OT,OF,TF,CF
    A,B=Side(W+'A.npz'),Side(W+'B.npz');BL=Side.__new__(Side);BL.__dict__.update(B.__dict__);BL.world(0,True)
    L=[(S.nT*np.bincount(S.b)) for S in(A,B)];OT=np.flatnonzero((L[0].min(1)>=30)&(L[1].min(1)>=30));r=np.c_[A.nF,B.nF];OF=np.flatnonzero((r.min(1)>.01)&(r.max(1)<.97))
    TF={f:np.array([i for i in OT if J['T'][i//2][1]==f]) for f in FT};CF={f:np.array([i for i in OF if J['F'][i][1]==f]) for f in FF};TF['混ぜる'],CF['混ぜる']=OT,OF
# ---- 考える役
def exits(r,c):
    k=c['終わり方'];k=r.choice(LV['終わり方'][:4]) if k=='混ぜる' else k;st=int(r.random()<.15)
    if k=='時間': return [-1,int(r.choice([2,4,8,16,46,138])),0,0,0,0,st]
    if k=='追う損切り': return [-1,int(r.choice([46,230,460])),float(r.choice([.5,1,1.5,2,3])),0,0,float(r.choice([0,.5])),st]
    if k=='損切りと利確': return [-1,int(r.choice([46,230])),0,float(r.choice([.5,1,1.5,2,3])),float(r.choice([.5,1,1.5,2,3])),0,st]
    return [int(r.integers(len(J['Q']))),230,0,float(r.choice([0,1,2])),0,0,st]
def side(r,c): return {'買い':1,'売り':-1}.get(c['向き']) or int(r.choice([-1,1]))
def fresh(r,c): n=int(r.integers(c['場面の数']+1));return dict(t=int(r.choice(TF[c['系統']])),t2=int(r.choice(OT)),k2=int(r.choice([4,16,46])) if c['先の出来事'] else 0,c=sorted({int(x) for x in r.choice(CF[c['場面の種類']],n)}) if n else [],s=side(r,c),e=exits(r,c))
def child(r,c,g):
    g=json.loads(json.dumps(g));f=fresh(r,c);k=r.choice(['t','c','e','s','2']+(['c','c'] if c['場面の数']>1 else []))
    if k=='2': g['t2'],g['k2']=f['t2'],f['k2']
    elif k=='c':
        if g['c'] and r.random()<.4: g['c'].pop(int(r.integers(len(g['c']))))
        elif len(g['c'])<c['場面の数']: g['c']=sorted(set(g['c']+[int(r.choice(CF[c['場面の種類']]))]))
        elif g['c']: g['c'][int(r.integers(len(g['c'])))]=int(r.choice(CF[c['場面の種類']]));g['c']=sorted(set(g['c']))
    else: g[k]=f[k]
    return g
hkey=lambda g:json.dumps([g['t'],g['t2'] if g['k2'] else -1,g['k2'],g['c'],g['s'],g['e']])
# ---- Claude が書いた案(ideas.jsonl)。教訓を読んで書いた種から登る。中身は README.md の「探し方の変更3」
def ideas():
    """1行に1案: id、なぜ(why)、元にしたもの(親)、種(きっかけの名前・上下・売買・場面・先の出来事・終わり方)"""
    t={n:i for i,(n,_) in enumerate(J['T'])};f={n:i for i,(n,_) in enumerate(J['F'])};o={}
    for a in jl(H+'/ideas.jsonl'):
        g=[dict(t=2*t[x['きっかけ']]+(x['上下']=='下'),t2=2*t[x['先'][0]]+(x['先'][1]=='下') if x.get('先') else 0,k2=x['先'][2] if x.get('先') else 0,c=sorted(f[n] for n in x['場面']),s={'買い':1,'売り':-1}[x['売買']],e=x['終わり方']) for x in a['種']]
        k={x['売買'] for x in a['種']};o[a['id']]=(g,dict(系統=q if len(TF.get(q:=J['T'][g[0]['t']//2][1],())) else '混ぜる',場面の数=3,場面の種類='混ぜる',先の出来事=1,終わり方='混ぜる',向き=k.pop() if len(k)==1 else '両方',試す数=1500,残す数=5))
    return o                                             # 系統: 年に数回しか出ないきっかけだけの系統は、子を作れないので '混ぜる' にする
# ---- 1回の研究: 片側で登り、もう片側で測る
def climb(S,c,r,seeds=()):
    seen=set();pop=[];n=dup=few=0;NG=c['試す数'];first=max(NG//4,150);miss=sim=0
    todo=[json.loads(json.dumps(g)) for g in seeds]
    while n<NG and miss<5000 and sim<3*NG:
        g=(todo.pop() if todo else child(r,c,pop[int(r.integers(min(100,len(pop))))][1] if pop and r.random()<5/6 else seeds[int(r.integers(len(seeds)))])) if seeds else fresh(r,c) if len(pop)<20 or n<first or r.random()<1/6 else child(r,c,pop[int(r.integers(min(100,len(pop))))][1]);h=hkey(g)
        if h in seen: dup+=1;miss+=1;continue
        seen.add(h);u=S.spots(g)
        if np.bincount(S.b[u],minlength=S.nb).min()<30: few+=1;miss+=1;continue   # 合図の数だけを先に数える(計算の前に落とす)
        y,k=S.run(g,ix=u);sim+=1
        if k.min()<30: few+=1;miss+=1;continue
        miss=0;n+=1
        y=S.resid(y,S.beta(y));v=float(S.parts(y).min())-.05*(len(g['c'])+(g['k2']>0));pop.append((v,g,y[S.wk].astype('f4')))
        if len(pop)>=600 or n%200==0: pop.sort(key=lambda x:-x[0]);del pop[300:]
    pop.sort(key=lambda x:-x[0]);K=[];U=[]
    for v,g,y in pop:
        y=(y-y.mean())/(y.std()+1e-12)
        if not U or max(abs(float(y@u))/len(y) for u in U)<.6: K.append((v,g));U.append(y)
        if len(K)==c['残す数']: break
    return K,dict(n=n,dup=dup,few=few)
def combine(S,F,sd,m=None):
    w=np.zeros(len(S.x))
    for g,s in zip(F,sd): S.run(g,True);w+=S.w_/s
    w/=max(len(F),1);m=engine.BAND*float(np.abs(w*S.N).mean()) if m is None else m;return engine.band(w,S.N,S.st,S.b,m),m
def study(a):
    i,c,seed,flip,seeds=a;t0=time.time();r=np.random.default_rng(seed);o=dict(id=i,ver=3,seed=seed,cfg=c,flip=flip,d=[]);X=[];keep=[]
    for S,f in((A,flip),(B,flip and flip+1)): S.world(f)
    for d,(S,Z) in enumerate(((A,B),(B,A))):
        K,q=climb(S,c,r,seeds)
        if not K: X.append(np.zeros(int(Z.wk.sum()),'f2'));o['d'].append(None);continue
        F=[g for _,g in K];sd=[float(S.run(g)[0][S.wk].std()) for g in F];w,m=combine(S,F,sd);y=S.net(w);be=S.beta(y);s=[float(S.c[S.wk].std()),float(y[S.wk].std())]
        u,_=combine(Z,F,sd,m);yz=Z.net(u);rz=Z.resid(yz,be);lt=None
        if d==0 and not flip: lt=BL.gain(BL.net(u),s)
        o['d'].append(dict(q,k=len(F),best=round(K[0][0],2),tr=round(S.whole(S.resid(y,be)),2),ir=round(Z.whole(rz),3),p=Z.parts(rz).round(2).tolist(),gain=round(Z.gain(yz,s),3),late=lt and round(lt,3),buy=round(float((u>0).mean()),2)));X.append((rz[Z.wk]/(y[S.wk].std()+1e-12)).astype('f2'));keep.append((F,sd,float(m),be.tolist(),s))
    o['r']=round(float(np.mean([x['ir'] if x else 0 for x in o['d']])),3);o['sec']=round(time.time()-t0,1);return o,np.concatenate(X[::-1]),keep   # 並びは A の日、B の日
# ---- 振り返る役
def row(c): v=np.zeros(len(KEY)+1);v[0]=1;v[[IX[(k,c[k])] for k in LV]]=1;return v
class Mind:
    """研究の成績から、探し方の要素ごとの効き目を見込む(要素の足し算、ばらつき0.12、1回の誤差0.3)"""
    def __init__(s): s.P=np.diag(np.r_[4.,np.full(len(KEY),1/.12**2)]);s.q=np.zeros(len(KEY)+1);s.n=np.zeros(len(KEY)+1,int);s.rec=collections.deque(maxlen=60)
    def add(s,o): v=row(o['cfg']);s.P+=np.outer(v,v)/.09;s.q+=v*o.get('新',o['r'])/.09;s.n+=v.astype(int)
    def post(s): C=np.linalg.inv(s.P);return C@s.q,C
    def choose(s,r):
        full={f for f,k in collections.Counter(s.rec).items() if k>=15}   # 1つの系統は、学んだ配分の直近60件のうち15件まで(178巡目)
        m,C=s.post();w=r.multivariate_normal(m,C);bad={j for j in range(1,len(m)) if s.n[j]>=30 and KEY[j-1][0]=='系統' and m[0]+m[j]+2*(C[0,0]+C[j,j]+2*C[0,j])**.5<.2};L=[c for c in(rand(r) for _ in range(300)) if IX[('系統',c['系統'])] not in bad and c['系統'] not in full] or [rand(r)];return max(L,key=lambda c:row(c)@w)
class Seen:
    """前の研究と似た損益の繰り返しを、探し方の学習でだけ割り引く(175巡目)。記録の r・組・関門には使わない"""
    def __init__(s): s.Z=[];s.r=[]
    def add(s,o,x):
        z=np.asarray(x,'f4');z=z-z.mean();k=float(np.linalg.norm(z));o['新']=o['r']
        if k<=1e-9: return
        z/=k
        if s.Z:
            C=np.array(s.Z)@z;j=int(C.argmax());c=float(C[j])
            if c>.3: o['新']=round(min(o['r'],0. if c>.95 else (o['r']-c*s.r[j])/(1-c*c)**.5),3)
            o['似']=round(c,2)
        s.Z.append(z);s.r.append(o['r'])
def rand(r):
    while True:
        c={k:v[int(r.integers(len(v)))] for k,v in LV.items()}
        if len(TF[c['系統']]) and len(CF[c['場面の種類']]): return c
def pick(s,fam,n=12):
    """成績の上から、同じ系統は2つまで"""
    o=[];k=collections.Counter()
    for i in np.argsort(-s):
        if s[i]<=0 or len(o)==n: break
        if k[fam[i]]<2: o.append(int(i));k[fam[i]]+=1
    return o
def bookline(X,fam,nA,worlds=400):
    """上位をまとめた組の、両側の小さい方の値。力のない世界(日ごとの向きを全研究で一斉に入れ替える)で同じ選び方をした時の位置を返す。研究が増えるほど線は上がる"""
    X=X.astype('f4');ir=lambda z:z.mean(-1)/(z.std(-1)+1e-12)*engine.YR;st=lambda Z:min(ir(Z[:nA]),ir(Z[nA:]));v=.5*(ir(X[:,:nA])+ir(X[:,nA:]));p=pick(v,fam)
    if len(p)<4: return p,0.,0.,0.
    Z=X/(X.std(1)[:,None]+1e-9);Z-=np.c_[np.repeat(Z[:,:nA].mean(1)[:,None],nA,1),np.repeat(Z[:,nA:].mean(1)[:,None],X.shape[1]-nA,1)];a=float(st((X[p]/(X[p].std(1)[:,None]+1e-9)).sum(0)));G=np.random.default_rng(len(X)).choice(np.array([-1,1],'f4'),(X.shape[1],worlds));R=.5*(Z[:,:nA]@G[:nA]/nA+Z[:,nA:]@G[nA:]/(X.shape[1]-nA))*engine.YR;u=[]
    for j in range(worlds): q=pick(R[:,j],fam);u.append(st(Z[q].sum(0)*G[:,j]) if q else 0.)
    return p,a,float((np.array(u)<a).mean()*100),float(np.percentile(u,95))
def jl(p): return [json.loads(x) for x in open(p) if x.endswith('}\n')] if os.path.exists(p) else []
def book(ids):
    """選んだ研究の形を、作った側と反対の側だけで1つの持ち高にまとめて測る。戻り: 差(Bの側, Aの側, Bの5分遅れ)と、関門に出す組"""
    K=[json.load(open(f'{LED}forms/{i}.json')) for i in ids];g=[];full=[]
    for d,(S,Z) in enumerate(((A,B),(B,A))):
        S.world(0);Z.world(0);mem=[(k[d][0],k[d][1],1/len(k[d][0])) for k in K];bk=dict(members=mem,m=0.);w=gate.position(S,bk);m=engine.BAND*float(np.abs(w*S.N).mean());bk['m']=m;y=S.net(engine.band(w,S.N,S.st,S.b,m));s=[float(S.c[S.wk].std()),float(y[S.wk].std())];u=gate.position(Z,bk);g.append(Z.gain(Z.net(u),s));full+=mem
        if d==0: g.append(BL.gain(BL.net(u),s))
        bk.update(beta=S.beta(y).tolist(),sd=s);last=bk
    bk=dict(members=full,m=0.);w=gate.position(B,bk);bk['m']=engine.BAND*float(np.abs(w*B.N).mean());y=B.net(engine.band(w,B.N,B.st,B.b,bk['m']));bk.update(beta=B.beta(y).tolist(),sd=[float(B.c[B.wk].std()),float(y[B.wk].std())],key=sorted(ids));return [round(x,3) for x in g],bk
def reflect(L,X,nA,M,say):
    R=[i for i,o in enumerate(L) if not o['flip']];m,C=M.post();e=sorted(((m[0]+m[IX[a]],a,M.n[IX[a]]) for a in KEY if M.n[IX[a]]>=5),key=lambda z:-z[0]);f=lambda z:f'{z[1][0]}={z[1][1]}({z[0]:+.2f}, {z[2]}回)';av=lambda k:(lambda v:round(float(np.mean(v)),3) if v else None)([o['r'] for o in L if o['how']==k and all(o['d'])]);t=dict(t=int(time.time()),n=len(L),tried=sum(x['n'] for o in L for x in o['d'] if x),avg=dict(学んだ配分=av('learn'),無作為の配分=av('random'),力のない世界=av('null'),Claudeの案=av('idea')),良い=[f(z) for z in e[:5]],悪い=[f(z) for z in e[-5:]])
    p,a,pos,line=bookline(X[R],[L[i]['cfg']['系統'] for i in R],nA);ids=[L[R[i]]['id'] for i in p];t['組']=dict(研究=ids,値=round(a,2),位置=round(pos,1),線=round(line,2))
    if pos>=95 and len(ids)>=4:
        g,bk=book(ids);t['組']['足した差']=g;done=jl(LED+'sent.jsonl');new=all(len(set(ids)&set(s['ids']))<len(ids)/2 for s in done)
        if min(g)>=.2 and new and LED==W:
            k=gate.confirm(bk);star=bool(k and gate.sealed(bk));open(LED+'sent.jsonl','a').write(json.dumps(dict(ids=ids,g=g,star=star))+'\n')   # 関門2の合否は書かない
            if star: json.dump(bk,open(LED+'STAR.json','w'))
    if all(M.n[IX[('系統',s)]]>=30 and m[0]+m[IX[('系統',s)]]+2*(C[0,0]+C[IX[('系統',s)],IX[('系統',s)]]+2*C[0,IX[('系統',s)]])**.5<.2 for s in LV['系統'] if len(TF[s])): t['印']='新しい考え方が要る'
    top,low=(e[0],e[-1]) if e else ((0,KEY[0],0),)*2;t['教訓']=f'{f(top)} を増やし、{f(low)} を減らす。'+('' if t["avg"]["学んだ配分"] is None else f'学んだ配分は無作為より {t["avg"]["学んだ配分"]-t["avg"]["無作為の配分"]:+.3f}');open(LED+'lessons.jsonl','a').write(json.dumps(t,ensure_ascii=False)+'\n');say(json.dumps(t,ensure_ascii=False))
def main():
    nw=int(sys.argv[1]) if len(sys.argv)>1 else 3;cap=int(sys.argv[2]) if len(sys.argv)>2 else 10**9;os.makedirs(LED+'forms',exist_ok=True);lk=open(LED+'lock','w');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);engine.lock();setup();say=lambda s:print(time.strftime('%m-%d %H:%M'),s,flush=True)
    nA,nB=int(A.wk.sum()),int(B.wk.sum());RB=(nA+nB)*2;L=jl(LED+'ledger.jsonl');fx=LED+'daily.f2';open(fx,'ab').close();raw=open(fx,'rb').read()
    n=min(len(L),len(raw)//RB);L=L[:n];open(LED+'ledger.jsonl','w').writelines(json.dumps(o,ensure_ascii=False)+'\n' for o in L);open(fx,'r+b').truncate(n*RB);X=[x for x in np.frombuffer(raw[:n*RB],'f2').reshape(n,nA+nB)];M=Mind();N=Seen();[(N.add(o,x),M.add(o)) for o,x in zip(L,X) if not o['flip'] and o['how']!='idea'];M.rec.extend(o['cfg']['系統'] for o in L if o['how']=='learn');i=max([o['id'] for o in L],default=-1)+1;say(f'始め 研究 {n} 件の続きから。きっかけ {len(OT)} 場面 {len(OF)}');P={};busy=set();name={};Q=ProcessPoolExecutor(nw,mp.get_context('fork'));end=n+cap
    while len(L)<end:
        while len(P)<nw:
            r=np.random.default_rng([149,i]);u=r.random();rare=[f for f in FF if M.n[IX[('場面の種類',f)]]<40];how='null' if u<.1 else 'random' if u<.37 or len(L)<60 else 'new' if u<.6 and rare else 'learn';c=M.choose(r) if how=='learn' else rand(r);
            if how=='new': c['場面の種類']=rare[int(r.integers(len(rare)))];c['場面の数']=max(1,c['場面の数'])   # 測った数の少ない場面の分類へ回す(176巡目)
            if how=='learn' and i%3: M.rec.append(c['系統'])
            new=None
            if i%3==0:   # 3件に1件まで、まだ測っていない Claude の案を先に測る(186巡目)
                I=ideas();done={o.get('idea') for o in L}|busy;new=next((k for k in I if k not in done),None)
            if how=='learn' and not i%3 and not new: M.rec.append(c['系統'])
            if new: how,c=('idea',I[new][1]);busy.add(new);name[i]=new
            P[Q.submit(study,(i,c,int(r.integers(2**31)),int(r.integers(1,2**30)) if how=='null' else 0,I[new][0] if new else ()))]=how;i+=1
        for f in wait(P,return_when=FIRST_COMPLETED).done:
            how=P.pop(f);o,x,k=f.result();o['how']=how
            if how=='idea': o['idea']=name.pop(o['id'])
            if o['r']>0 and len(k)==2 and not o['flip']: json.dump(k,open(f'{LED}forms/{o["id"]}.json','w'))
            elif not o['flip'] and len(k)<2: o['r']=min(o['r'],0.);x=x*0
            if not o['flip'] and how!='idea': N.add(o,x)
            open(fx,'ab').write(x.tobytes());open(LED+'ledger.jsonl','a').write(json.dumps(o,ensure_ascii=False)+'\n');L.append(o);X.append(x)
            if not o['flip'] and how!='idea': M.add(o)   # 探し方の学習には混ぜない
            if len(L)%(50 if len(L)<1000 else 250)==0: reflect(L,np.array(X),nA,M,say)
            if os.path.exists(LED+'STAR.json') and not os.path.exists(LED+'STAR_SEEN'): say('★ 関門3まで通った組がある');open(LED+'STAR_SEEN','w').close()
if __name__=='__main__': main()
