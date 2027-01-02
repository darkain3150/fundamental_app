"""201巡目からの探索ループ。探す期間を直近にする(F023)。採点と探し方は ../loop/ のものをそのまま使い、期間と関門だけを替える。使い方: now.py prep | now.py run [同時の数]"""
import os,sys,json,time,types,numpy as np
ARG=sys.argv[1:];N=os.path.dirname(os.path.abspath(__file__));H=N+'/../loop';sys.path[:0]=[H,H+'/../mine',H+'/..']
import engine
W=os.environ['XAU_WORK']+'/loop_now/';engine.W=W;engine.H=N;engine.FILES=[H+'/engine.py',N+'/now.py',W+'A.npz',W+'B.npz',W+'C.npz'];os.environ['LOOP_DIR']=W
OPEN=3                                                                 # 2026年を開く回数の上限(以前の分と合わせる)
def confirm(book):
    """2026年(C)を開く。返すのは合否だけ。値は HIDDEN に書き、見ない"""
    import rb_path
    os.makedirs(W+'HIDDEN',exist_ok=True);p=W+'HIDDEN/log.jsonl';q=rb_path.M+'SEALED/log.jsonl';n=sum(json.loads(x)['open'] for x in open(q)) if os.path.exists(q) else 0;n+=sum(1 for _ in open(p)) if os.path.exists(p) else 0
    if n>=OPEN: return None
    S=engine.Side(W+'C.npz');y=S.net(position(S,book));v=[S.whole(S.resid(y,book['beta'])),S.gain(y,book['sd'])];ok=bool(v[0]>0 and v[1]>0);open(p,'a').write(json.dumps(dict(t=time.time(),v=v,ok=ok,key=book['key']))+'\n');return ok
def prep():
    import rb_path,judge,prep as old
    M=rb_path.M;os.makedirs(W,exist_ok=True);KF=('T','F','Q')
    def read(p):
        Z=dict(np.load(M+p));L=len(Z['x'])
        if os.path.exists(M+'addfx_'+p): E=np.load(M+'addfx_'+p);Z['T'],Z['F']=np.r_[Z['T'],E['T']],np.r_[Z['F'],E['F'],np.load(M+'addcal_'+p)['F']]
        for k in KF: Z[k]=np.unpackbits(Z[k],axis=1,count=L)
        Z['c2']=judge.cand2(old.small(p));return Z
    a,z=read('lex_select.npz'),read('lex_seal.npz');assert all(a[k].shape[0]==z[k].shape[0] for k in KF),[(a[k].shape,z[k].shape) for k in KF]
    late=np.load(M+'late.npy').astype(float);ms=lambda s:np.datetime64(s,'ms').astype('int64');y24=ms('2024-01-01')
    def nx(Z): s=np.r_[Z['b'][1:]==Z['b'][:-1],False];return np.where(s,np.r_[Z['O'][1:],0.]-Z['O'],0.)
    a['late'],z['late']=late,nx(z)                                       # 封印側は5分遅れの値がないので、普通の値を入れる
    def save(n,P):
        o={k:np.concatenate([Z[k][m] for Z,m in P]) for k in('ms','O','x','N','st','cf','day','c2','late')};o['b']=np.concatenate([np.full(int(m.sum()),i,a['b'].dtype) for i,(_,m) in enumerate(P)])
        for k in KF: u=np.concatenate([Z[k][:,m] for Z,m in P],1);o[k]=np.packbits(u,axis=1);o['n'+k]=np.array([[u[i,o['b']==j].mean() for j in range(len(P))] for i in range(len(u))])
        np.savez_compressed(W+n,**o);print(n,len(o['x']),[str(o['ms'][o['b']==j][[0,-1]].astype('datetime64[ms]').astype('datetime64[D]')) for j in range(len(P))])
    s3=a['b']==2;save('A.npz',[(z,z['b']==0),(a,s3&(a['ms']<y24))]);save('B.npz',[(a,s3&(a['ms']>=y24)),(z,z['b']==1)]);save('C.npz',[(z,z['b']==2)]);engine.lock(True)
def run():
    import gate as old
    global position
    position=old.position;g=types.ModuleType('gate');g.position=old.position;g.confirm=confirm;g.sealed=lambda b:True;sys.modules['gate']=g;sys.argv=['loop.py']+(ARG[1:] or ['3']);import loop;loop.main()
if __name__=='__main__': prep() if ARG[0]=='prep' else run()
