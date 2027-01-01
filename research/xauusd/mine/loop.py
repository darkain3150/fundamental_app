"""探す側。select.npz だけを開く。使い方: loop.py 世界 評価数 [種]。世界0=本物、1以上=値動きの向きを日ごとに入れ替えた世界。
考え方の偏りを避ける決まり: 新しい形4割、親からの変更6割。1つのきっかけの種類は残す形の3割まで。似た損益(相関0.6以上)は良い方だけ。"""
import sys,os,json,hashlib,time,numpy as np,rb_path
from score import Box,HOLD,TR,SL
M=rb_path.M;P=json.load(open(rb_path.HERE+'/parts.json'));TF=[x[1] for x in P['T']];FF=[x[1] for x in P['F']];KEEP=40
def lock():
    h=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest();now={k:h(p) for k,p in (('score.py',rb_path.HERE+'/score.py'),('judge.py',rb_path.HERE+'/judge.py'),('feat.py',rb_path.HERE+'/feat.py'),('parts.json',rb_path.HERE+'/parts.json'),('select.npz',M+'select.npz'),('seal.npz',M+'seal.npz'))};q=rb_path.HERE+'/LOCK.json'
    if not os.path.exists(q): json.dump(now,open(q,'w'),indent=1)
    assert json.load(open(q))==now,'採点プログラムかデータが、固定した時から変わっている'
def new(r):
    t=int(r.integers(len(TF)));m=int(r.integers(0,3));a=[-1,-1]
    if m: a[0]=int(r.integers(len(FF)))
    if m==2:
        while a[1]<0 or FF[a[1]]==FF[a[0]]: a[1]=int(r.integers(len(FF)))
    return fix((t,a[0],a[1],int(r.choice((-1,1))),int(r.integers(len(HOLD))),int(r.integers(len(TR))),int(r.integers(len(SL))),int(r.integers(2))))
def fix(g):
    t,a,c,sd,h,x,l,z=g
    if a<0: a,c=c,-1
    if c>=0 and c<a: a,c=c,a
    return t,a,c,sd,h,x,l,(z if a>=0 else 0)
def mut(g,r):
    g=list(g);k=int(r.integers(7))
    if k==0: g[0]=int(r.integers(len(TF)))
    elif k in(1,2): g[k]=-1 if r.random()<.25 else int(r.integers(len(FF)))
    elif k==3: g[4]=int(np.clip(g[4]+r.choice((-1,1)),0,len(HOLD)-1))
    elif k==4: g[5]=int(r.integers(len(TR)))
    elif k==5: g[6]=int(r.integers(len(SL)))
    else: g[7]=1-g[7]
    return fix(g)
def name(g):
    t,a,c,sd,h,x,l,z=g;n=lambda i:P['F'][i][0];return ' '.join([('買い' if sd>0 else '売り'),P['T'][t][0],'|',' と '.join(n(i) for i in(a,c) if i>=0) or '場面なし','|',f'{HOLD[h]/2:g}時間',f'追う{TR[x]:g}' if TR[x] else '',f'損切{SL[l]:g}' if SL[l] else '','場面が消えたら閉じる' if z else ''])
def admit(A,g,s,y,par):
    """A: 良い順の(点,形,損益,親)。似た形は良い方だけ残す"""
    v=(y-y.mean())/(y.std()+1e-12)
    for q in A:
        if float((v*q[2]).mean())>=.6:
            if s<=q[0]: return A
    A=[q for q in A if float((v*q[2]).mean())<.6]+[(s,g,v,par)];A.sort(key=lambda q:-q[0]);C={};B=[]
    for q in A:
        k=TF[q[1][0]];C[k]=C.get(k,0)+1
        if C[k]<=KEEP*.3: B.append(q)
    return B[:KEEP]
def run(world,budget,seed=0,log=None):
    B=Box(M+'select.npz',world);r=np.random.default_rng((seed,world));A=[];seen=set();dup=few=n=0;last=0;best=-9
    while n<budget:
        par=None
        if not A or r.random()<.4: g=new(r)
        else: par=A[int(r.integers(len(A)))][1];g=mut(par,r)
        if g in seen: dup+=1;n+=1;continue
        seen.add(g);n+=1;s,y=B.score(g)
        if s==-9: few+=1;continue
        if len(A)<KEEP or s>A[-1][0]:
            A=admit(A,g,s,y,par)
            if A[0][0]>best: best=A[0][0];last=n
    S=np.array([q[0] for q in A]);top=np.array([q[2] for q in A[:12]]).mean(0)
    return dict(world=world,budget=budget,seed=seed,best=round(float(S[0]),3),m12=round(float(S[:12].mean()),3),m40=round(float(S.mean()),3),ens=round(float(B.sh(top).min()),3),dup=dup,few=few,last=last,A=[(round(q[0],3),list(map(int,q[1])),name(q[1]),None if q[3] is None else list(map(int,q[3]))) for q in A])
if __name__=='__main__':
    lock();w,b=int(sys.argv[1]),int(sys.argv[2]);sd=int(sys.argv[3]) if len(sys.argv)>3 else 0;t=time.time();R=run(w,b,sd);R['sec']=round(time.time()-t);open(M+'runs.jsonl','a').write(json.dumps(R,ensure_ascii=False)+'\n');print({k:v for k,v in R.items() if k!='A'},flush=True)
