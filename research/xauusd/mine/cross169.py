"""169巡目: 通貨で残ったきっかけを金の注文時刻に使う。決めごとは TICK_RESULTS.md。使い方: cross169.py build | judge"""
import os,sys
H_=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H_,H_+'/../../fx']
import numpy as np,pandas as pd,lexfx,lex
from numba import njit
def part(f,end,G): p=os.path.join(H_,f);s=open(p,encoding='utf-8').read();exec(compile(s[:s.index(end)],p,'exec'),G);return G
G_=part('link154.py',"\nA=open_(",dict(__file__=os.path.join(H_,'link154.py')));open_,run,bd,sr,M,judge=[G_[k] for k in('open_','run','bd','sr','M','judge')]
F={'A':'lex_past.npz','B':'lex_select.npz'};OUT=M+'cross169_%s.npz'
def sid(ms): L=pd.to_datetime(ms,unit='ms',utc=True).tz_convert('America/New_York');return pd.factorize((L+pd.Timedelta(hours=7)).tz_localize(None).normalize())[0]
def events(Z):
    n=len(Z['x']);X=pd.DataFrame(dict(ms=Z['ms'],x=Z['x'],h=Z['h'],l=Z['l'],sid=sid(Z['ms'])));X['o']=X.x.shift();N,V=[],[]
    for m,nm in lexfx.FR:
        f,jj=lex.frame(X,m);E,_,_=lex.lib(f);k=jj<n
        for a,(_,u,d) in E.items():
            for s,v in(('上',u),('下',d)): o=np.zeros(n,bool);o[jj[k]]=v[k];N.append(f'{nm} {a} {s}');V.append(o)
    return N,np.array(V)
def build():
    for s in 'AB':
        Z=dict(np.load(M+F[s]));N,V=events(Z)
        for frac in(.37,.81):
            i=int(len(Z['x'])*frac);_,U=events({k:Z[k][:i] for k in('ms','x','h','l')});bad=[N[j] for j in np.flatnonzero((U[:,:i-1]!=V[:,:i-1]).any(1))];print(s,'切った点検',frac,'食い違う部品',bad,flush=True)
        ud,di=np.unique(Z['day'],return_inverse=True);nn=np.nan_to_num(Z['N']);u=np.where(nn>0,1/np.where(nn>0,nn,1),0);same=np.r_[Z['b'][1:]==Z['b'][:-1],False];dO=np.where(same,np.r_[Z['O'][1:],0]-Z['O'],0.).astype(float);live=(nn>0)&~Z['st'].astype(bool);Y=np.zeros((len(N),len(ud)),'f4');q=np.zeros((4,len(ud)))
        for j in range(len(N)): q[:]=0;lexfx.run(V[j],u,8,dO,nn*.0086,np.zeros(len(u)),live,Z['b'],di,*q);Y[j]=q[0]
        np.savez(OUT%s,Y=Y,names=N,V=np.packbits(V,axis=1),cnt=V.sum(1));print(s,len(N),Y.shape,flush=True)
@njit(cache=True)
def late(w,N,st,b,sg,H,m):
    o=np.zeros(len(w));p=0.;c=0
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.;c=0
        if N[i]>0 and not st[i]:
            h=m[b[i]]/N[i];q=w[i]-h if p<w[i]-h else (w[i]+h if p>w[i]+h else p)
            if q==p: c=0
            elif (q-p)*sg[i]<0 and c<H: c+=1
            else: p=q;c=0
        o[i]=p
    return o
@njit(cache=True)
def score(V,sgn,live,b):
    n=V.shape[1];s=np.zeros(n)
    for a in range(len(V)):
        r=0;q=0.
        for i in range(n):
            if i and b[i]!=b[i-1]: r=0;q=0.
            if live[i]:
                if V[a,i]: r=8;q=sgn[a]
                if r<=0: q=0.
            r-=1;s[i]+=q
    return s/len(V)
z_=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5
def judge_():
    X={s:open_(F[s]) for s in 'AB'};P5=np.load(M+'past_05.npz');C=dict(A=P5['W'][np.searchsorted(P5['ms'],X['A'].ms)],B=judge.cand2(X['B']));S={s:np.load(OUT%s) for s in 'AB'};L={s:np.load(lexfx.OUT%s) for s in 'AB'};nm=S['A']['names'];assert (nm==S['B']['names']).all() and (nm==L['A']['names']).all();ok=np.array(['カルマン' not in x for x in nm])
    for s in 'AB': ok&=(S[s]['cnt']>=30)&((L[s]['cnt']>0).sum(1)>=6)
    I=np.flatnonzero(ok);zg,zf,Yg={},{},{}
    for s in 'AB':
        y=S[s]['Y'][I][:,X[s].wk].astype(float);y-=y.mean(0);Yg[s]=y;zg[s]=z_(y);g=np.load(lexfx.OUT%(s+'rel'))['R'][0][I*3][:,L[s]['wk']].astype(float);g-=g.mean(0);zf[s]=z_(g)
    print('使うきっかけ',len(I));rng=np.random.default_rng(169);cc=lambda a,b:float(np.corrcoef(a,b)[0,1]);net=lambda x,w:(lambda z:z[0]-z[1])(run(x,w));R=[]
    for a,b in('AB','BA'):
        x=X[b];P=[x.wk&(x.db==i) for i in range(3)]+[x.wk];f=lambda v:[round(float(sr(v[p])),2) for p in P];u=Yg[b]/Yg[b].std(1,keepdims=True)
        null=u@rng.choice([-1.,1.],(u.shape[1],1000))
        print('==',a+'で選び'+b+'で測る')
        for n,z in(('通貨',zf[a]),('金',zg[a]),('両方',zf[a]/zf[a].std()+zg[a]/zg[a].std())):
            v=cc(z,zg[b]);q=np.array([cc(z,null[:,i]) for i in range(1000)]);print(' ①',n,'一致',round(v,3),'95%点',round(float(np.quantile(q,.95)),3),'位置',round(float((q<v).mean()*100),1))
        V=np.unpackbits(S[b]['V'],axis=1)[:,:len(x.x)].astype(bool)[I];live=(x.N>0)&~x.st.astype(bool);inv=np.where(x.N>0,1/np.where(x.N>0,x.N,1),0.);c=C[b];m=np.array([.25*np.abs(c*x.N)[x.b==k].mean() for k in range(int(x.b.max())+1)]);base=bd(x,c,.25);a0=net(x,base);assert np.abs(late(c,x.N,x.st.astype(bool),x.b,np.ones(len(c)),0,m)-base).max()<1e-9*np.abs(base).max()
        print('  検査 候補2',f(net(x,c)),'幅0.25',f(a0))
        def test(t,sg,show=None):
            s=score(V[t],sg,live,x.b);s=s-s[live].mean();y=late(c,x.N,x.st.astype(bool),x.b,s,8,m);v=net(x,y);d=float(sr(v[x.wk])-sr(a0[x.wk]))
            if show:
                g,k=run(x,bd(x,s*inv,.25));r=late(c,x.N,x.st.astype(bool),x.b,-s,8,m);X0,Y0=a0[x.wk],v[x.wk];h=len(X0)//5;i=rng.integers(h,size=(2000,h));e=lambda q:(lambda w:w.mean(1)/w.std(1)*252**.5)(q[:h*5].reshape(h,5)[i].reshape(2000,-1));dd=e(Y0)-e(X0);cst=lambda w:float(run(x,w)[1][x.wk].mean()/net(x,w)[x.wk].std()*252**.5)
                print(' ②',show,'買いの割合',round(float((sg>0).mean()),2),'費用前',f(g),'費用後',f(g-k));print(' ③',show,'差',round(d,3),[round(float(sr(v[p])-sr(a0[p])),3) for p in P[:3]],'誤差',round(float(dd.std()),3),'0以下%',round(float((dd<=0).mean()*100),1),'逆の点',round(float(sr(net(x,r)[x.wk])-sr(a0[x.wk])),3),'費用の年率 元→後',round(cst(base),2),round(cst(y),2),flush=True);return d,float(dd.std())
            return d
        K=2*len(I)//10
        for n,z in(('通貨',zf[a]),('金',zg[a]),('両方',zf[a]/zf[a].std()+zg[a]/zg[a].std())):
            w=np.r_[z,-z];t=np.argsort(-w)[:K];R.append((n,)+test(t%len(I),np.where(t<len(I),1.,-1.),n))
        q=np.array([test(rng.integers(len(I),size=K),rng.choice([-1.,1.],K)) for _ in range(200)]);print('  無作為200 中央',round(float(np.median(q)),3),'95%点',round(float(np.quantile(q,.95)),3),'位置',{r[0]:round(float((q<r[1]).mean()*100),1) for r in R[-3:]},flush=True)
    for n in('通貨','金','両方'): d,e=np.array([r[1:] for r in R if r[0]==n]).T;w=1/e**2;print(n,'ならした差',round(float((d*w).sum()/w.sum()),3),'誤差',round(float(w.sum()**-.5),3))
if __name__=='__main__': build() if sys.argv[1]=='build' else judge_()
