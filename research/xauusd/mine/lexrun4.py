"""120巡目: きっかけ×向き×場面2つ。費用の軽い終わり方24を、選ばずに平均する。決めごとは TICK_RESULTS.md。使い方: lexrun.py 試す組の数 世界の数"""
import sys,json,time,mmap,multiprocessing as mp,numpy as np,rb_path,cells,judge
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M;C=.0086;R7=.7;TOP=100;DUP=.5
PX=[('2時間で閉じる',4,0,0,0,0,0),('8時間で閉じる',16,0,0,0,0,0),('1日で閉じる',46,0,0,0,0,0),('5日で閉じる',230,0,0,0,0,0),('0.5値幅の追う損切り',230,.5,0,0,0,0),('1値幅の追う損切り',230,1.,0,0,0,0),('2値幅の追う損切り',230,2.,0,0,0,0),('損切り1・利確1',230,0,1.,1.,0,0),('損切り0.5・利確1.5',230,0,.5,1.5,0,0),('損切り1・利確0.5',230,0,1.,.5,0,0),('0.5値幅進んだら建値へ、1値幅で追う',230,1.,1.,0,.5,0),('場面が消えたら閉じる',230,0,0,0,0,1)]
@njit(cache=True)
def walk2(sig,quit,side,hold,tr,sl,tp,be,x,N,st,b,out):
    """quit: 真の節目で閉じる(建てた次の節目から)。判定は30分の終値、約定は次の足の始値"""
    n=len(x);p=0.;e=pk=u=0.;a=k=c=0
    for i in range(n):
        if i and b[i]!=b[i-1] and p!=0: p=0.;c+=1
        if p!=0:
            a+=1;v=x[i]*side
            if v>pk: pk=v
            if a>=hold or (tr>0 and pk-v>=tr*u) or (sl>0 and e-v>=sl*u) or (tp>0 and v-e>=tp*u) or (be>0 and pk-e>=be*u and v<=e) or quit[i]: p=0.;c+=1
        if p==0 and sig[i] and not st[i] and N[i]>0: u=N[i];p=side/u;e=pk=x[i]*side;a=0;k+=1
        out[i]=p
    return k,c+(p!=0)
def sig_(q): t,s,f,e=q;k=B.T[t];return k if f<0 else k&B.F[f]
LIGHT='引け前に閉じる|4時間 CHoCH(構造の転換)(反対)|5日で閉じる|4時間 回帰直線の傾き(反対)|4時間 スーパートレンドの反転(反対)|4時間 RSI 30・70から戻る(反対)|2値幅の追う損切り|4時間 減速(逆へ)(反対)|4時間 一目 転換線と基準線の交差(反対)|4時間 MACDの乖離(反対)|4時間 DMIの交差(反対)|4時間 ATRの急増|4時間 長いヒゲの反転(ピンバー)(反対)|4時間 帯が縮む|4時間 RSIが70・30に届く|4時間 パラボリックSARの反転(反対)|1値幅の追う損切り|0.5値幅進んだら建値へ、1値幅で追う|4時間 2σの帯に届く|4時間 ドンチャン20の中央(反対)|4時間 平均20を値段が越える(反対)|損切り1・利確1|4時間 MACDヒストの折り返し(反対)|4時間 包み足(反対)'.split('|')
def one(q,dO):
    t,s,f,f2=q;sig=B.T[t]&B.F[f]&B.F[f2]
    if np.bincount(B.b[sig.astype(bool)&~B.st],minlength=3).min()<30: return None
    w=W_;g=np.zeros(B.nd);k=np.zeros(B.nd);h=np.zeros(B.nd);z0=np.zeros(B.nd)
    for e in EL:
        if e<NQ: qt=B.Q[2*e+s];P=(230,0.,0.,0.,0.)
        else: P=tuple(map(float,PX[e-NQ][1:6]));qt=NO
        z=walk2(sig,qt,1.-2*s,*P,B.x,B.N,B.st,B.b,w);assert z[0]==z[1]
        if e==EL[0]:
            en=(w!=0)&np.r_[True,w[1:]!=w[:-1]]
            if np.bincount(B.b[en],minlength=3).min()<30: return None
        cells.parts(w,dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,C,g,k);cells.parts(w,dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,h,z0)
    n=len(EL);return g[B.wk]/n,((k-(h-g))[B.wk])/n
def job(a):
    i=a
    for q in A[a:a+SZ]:
        r=one(q,B.dO)
        if r: G[i]=r[0];K[i]=r[1];OK[i]=True
        i+=1
def share(sh,ty): return np.frombuffer(mmap.mmap(-1,int(np.prod(sh))*np.dtype(ty).itemsize),ty).reshape(sh)
def dedup(X,order):
    """X: 行ごとの列。並びの順に取り、既に取ったものとの重なり(余弦)がR7以上なら落とす"""
    X=X/np.maximum(np.sqrt((X*X).sum(1)),1e-9)[:,None];Z=X@X.T;keep=[]
    for i in order:
        if not keep or Z[i,keep].max()<R7: keep.append(i)
    return np.array(keep)
def sums(a):
    """1塊の、全世界の点。戻り: 単独の点と上がり幅(期間ごと)"""
    i=ID[a:a+CH];g=G[i].astype('f4');k=K[i].astype('f4');o=np.empty((2,3,len(i),F_.shape[1]),'f4');m=[];v=[];c=[]
    for d in D: gs=g[:,d];ks=k[:,d];f=F_[d];m.append(gs@f-ks.sum(1)[:,None]);v.append(((gs*gs).sum(1)+(ks*ks).sum(1))[:,None]-2*((gs*ks)@f));c.append((gs*yc[d])@f-(ks@yc[d])[:,None])
    n=sum(map(len,D));sd=np.sqrt(np.maximum(sum(v)/n-(sum(m)/n)**2,1e-12));h=.5/sd
    for p,d in enumerate(D):
        nd=len(d);mu=m[p]/nd;o[0,p]=mu/np.sqrt(np.maximum(v[p]/nd-mu*mu,1e-12))*252**.5
        my,vy=yc[d].mean(),(yc[d]**2).mean();mm=h*mu+my;vv=h*h*v[p]/nd+2*h*c[p]/nd+vy-mm*mm;o[1,p]=mm/np.sqrt(vv)*252**.5-base[p]
    return o
def put(a): SC[:,:,a:a+CH]=sums(a)
def choose(s):
    """点の高い順に、重なりが DUP 未満のものだけを TOP 個"""
    k=np.argpartition(-s,2500)[:2500];k=k[np.argsort(-s[k])];g=G[ID[k]].astype('f4');g/=np.sqrt((g*g).sum(1))[:,None];Z=g@g.T;u=[]
    for i in range(len(k)):
        if not u or Z[i,u].max()<DUP:
            u.append(i)
            if len(u)==TOP: break
    return k[u]
def add_(s):
    v=np.zeros(len(s))
    for c,n in AX: z=np.bincount(c,minlength=n);v+=(np.bincount(c,s,n)/np.maximum(z,1)*(z/(z+50)))[c]    # 数の少ない部品は平均へ寄せる
    return v.astype('f4')
def mixed(y,p):
    y=y/np.sqrt((y**2).mean(1))[:,None];y=y.mean(0);o=np.concatenate([D[a] for a in range(3) if a!=p]);y=y*.5/y[o].std();d=D[p];z=y[d]+yc[d];return z.mean()/z.std()*252**.5-base[p],y[d].mean()/y[d].std()*252**.5
def world(j):
    f=F_[:,j];R=np.zeros((4,3,2));P=[]
    for p in range(3):
        o=[a for a in range(3) if a!=p]
        for v in(0,1):
            s=SC[v][o][:,:,j].min(0)
            for m,z in enumerate((s,add_(s-s.mean()))): k=choose(z);i=ID[k];R[2*v+m,p]=mixed(G[i].astype('f4')*f-K[i].astype('f4'),p);P.append((2*v+m,p,k))
    return R,(P if j==0 and FIRST else None)
if __name__=='__main__':
    t0=time.time();n,nw=int(sys.argv[1]),int(sys.argv[2]);B=cells.B=Box.__new__(Box);Z=np.load(M+'lex_select.npz');L=len(Z['x']);un=lambda a:np.unpackbits(a,axis=1,count=L).astype('u1')
    tmp={k:Z[k] for k in Z.files};tmp['T']=un(tmp['T']);tmp['F']=un(tmp['F']);Q_=un(tmp.pop('Q')).astype(bool);np.savez(M+'lex4_tmp.npz',**tmp);B.__init__(M+'lex4_tmp.npz');B.Q=Q_;NQ=len(Q_)//2;NO=np.zeros(L,bool);W_=np.zeros(L);J_=json.load(open(rb_path.HERE+'/lex_parts.json'))
    # ---- 被りを除く: きっかけは8時間持った時の持ち高、場面は真偽の重なり
    cnt=np.array([[ (B.T[t]&~B.st&(B.b==i)).sum() for i in range(3)] for t in range(len(B.T))]);u=np.flatnonzero(cnt.min(1)>=30);X=np.zeros((len(u),L),'f4')
    for a,t in enumerate(u): walk2(B.T[t],NO,1.,16,0.,0.,0.,0.,B.x,B.N,B.st,B.b,W_);X[a]=W_!=0
    KT=u[dedup(X,np.argsort(-cnt[u].min(1),kind='stable'))];del X
    fr=np.array([[B.F[f][B.b==i].mean() for i in range(3)] for f in range(len(B.F))]);v=np.flatnonzero((fr.min(1)>.01)&(fr.max(1)<.97));KF=v[dedup(B.F[v].astype('f4'),np.argsort(fr[v].mean(1)))]
    nc=lambda I,w:len({J_[w][i//2 if w=='T' else i][0].split(' ',1)[-1] for i in I});print('きっかけ(上と下を別に)',len(B.T),'回数が足りる',len(u),'重なりを除く',len(KT),'考え方',nc(KT,'T'),'| 場面',len(B.F),'→',len(KF),'| 終わり方',NQ+len(PX),'全部の組',len(KT)*2*(len(KF)+1)*(NQ+len(PX)),'秒',round(time.time()-t0),flush=True)
    names=J_['Q']+[x[0] for x in PX];EL=[names.index(x) for x in LIGHT];assert len(EL)==24
    r=np.random.default_rng(120);N2=4*n;A=np.c_[r.choice(KT,N2),r.integers(0,2,N2),np.sort(np.c_[r.choice(KF,N2),r.choice(KF,N2)],1)];A=A[A[:,2]!=A[:,3]];A=np.unique(A,axis=0);r.shuffle(A);A=A[:n];nd=int(B.wk.sum());G=share((len(A),nd),'f2');K=share((len(A),nd),'f2');OK=share((len(A),),'u1');SZ=200
    with ProcessPoolExecutor(4) as P: list(P.map(job,range(0,len(A),SZ)))
    ID=np.flatnonzero(OK);print('試した組',len(A),'回数が足りる',len(ID),'秒',round(time.time()-t0),flush=True)
    db=B.db[B.wk];D=[np.flatnonzero(db==i) for i in range(3)];D=[slice(d[0],d[-1]+1) for d in D];D=[np.arange(d.start,d.stop) for d in D];g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(judge.cand2(B),B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,g,k);yc=((g-k)[B.wk]).astype('f4');yc/=yc.std();base=[yc[d].mean()/yc[d].std()*252**.5 for d in D];print('候補2',np.round(base,2))
    q=A[ID];AX=[(np.unique(q[:,i]*2+q[:,1],return_inverse=True)[1],0) for i in(0,2,3)];AX=[(c,int(c.max())+1) for c,_ in AX]
    x=G[np.random.default_rng(1).choice(ID,min(20000,len(ID)),False)].astype('f4');x/=np.sqrt((x*x).sum(1))[:,None];e=np.linalg.eigvalsh((x.T@x).astype('f8'));print('実質の独立した数(固有値の広がり)',round(e.sum()**2/(e**2).sum()),flush=True);del x
    CH=2000;BT=50;U=[];FIRST=True;a_=None;rg=np.random.default_rng(11400)
    for w0 in range(0,nw+1,BT):
        m=min(BT,nw+1-w0);F_=rg.choice(np.array([-1,1],'f4'),(nd,m));FIRST=w0==0
        if FIRST: F_[:,0]=1
        SC=share((2,3,len(ID),m),'f4')
        with mp.get_context('fork').Pool(4) as P: P.map(put,range(0,len(ID),CH));O=P.map(world,range(m),chunksize=1)
        if FIRST:
            a_,PK=O[0];O=O[1:];LO=np.load(M+'late.npy');lt=np.zeros((4,3))
            for v,p,k in PK: z=[one(A[i],LO) for i in ID[k]];z=[y for y in z if y];lt[v,p]=mixed(np.array([y[0]-y[1] for y in z]),p)[0]
            for v,nm in enumerate(('単独の点・上位','単独の点・足し算','上がり幅・上位','上がり幅・足し算')): print(nm,'売りの割合',[round(float(A[ID[k]][:,1].mean()),2) for v2,p,k in PK if v2==v],'上がり幅',a_[v,:,0].mean().round(3),a_[v,:,0].round(2),'単独',a_[v,:,1].round(2),'5分遅れ',lt[v].mean().round(3),flush=True)
            s=SC[0][:,:,0].min(0);top=choose(s);json.dump([[int(y) for y in A[ID[i]]]+[round(float(s[i]),2)] for i in top],open(M+'lex4_top.json','w'));np.savez(M+'lex4_eff.npz',s=SC[:,:,:,0],q=q,KT=KT,KF=KF)
        U+=[o[0][:,:,0].mean(1) for o in O];print('世界',len(U),'秒',round(time.time()-t0),flush=True)
    if U:
        U=np.array(U);mx=U.max(1);j=int(a_[:,:,0].mean(1).argmax());v=a_[j,:,0].mean();p=(mx<v).mean()*100;np.savez(M+'lex4_res.npz',a=a_,lt=lt,U=U);print('最高',v.round(3),'無作為の中央',np.median(mx).round(3),'95%点',np.percentile(mx,95).round(3),'位置%',round(p,1),'★線を越えた' if p>=95 and v>=.2 and lt[j].mean()>=.2 else '線に届かない','4つそれぞれの位置%',((U<a_[:,:,0].mean(1)).mean(0)*100).round(1))
