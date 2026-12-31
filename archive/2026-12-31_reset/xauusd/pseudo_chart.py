"""T057 疑似チャート。実測した月の中央値(負けた月/勝った月)に合う乱数の4時間足を選ぶ。実際の価格ではない。売買の印は T046 の規則(20本高値の終値抜け→2ATRの損切り、2Rの利確)をその疑似の足に当てた結果。EMA200は準備の足が足りないので使わない。"""
import numpy as np,json,os
W=40;N=126;SUB=60;w_=np.array([.6,.8,1.,1.4,1.3,.6]);w_=w_/np.sqrt((w_**2).mean())
def gen(g,sig,mu,mv):
    n=W+N;v=np.repeat(np.tile(w_,n//6+2)[:n],SUB)*sig/np.sqrt(6*SUB);r=g.standard_t(5,n*SUB)*np.sqrt(3/5)*v+np.r_[np.full(W*SUB,mu/(6*SUB)),np.full(N*SUB,mv/(6*SUB))]
    p=np.exp(np.cumsum(r));p=2000*p/p[W*SUB-1];q=p.reshape(n,SUB);o=np.r_[q[0,0],q[:-1,-1]];return np.c_[o,np.maximum(q.max(1),o),np.minimum(q.min(1),o),q[:,-1]],p
def trades(b,p):
    o,h,l,c=b.T;pc=np.r_[o[0],c[:-1]];tr=np.maximum(h,pc)-np.minimum(l,pc);T=[];free=0
    for j in range(21,len(c)-1):
        if j<free or c[j]<=h[j-20:j].max(): continue
        a=tr[j-19:j+1].mean();e=o[j+1]+.35;s=e-2*a;t=e+4*a;y=p[(j+1)*SUB:];x=np.flatnonzero((y<=s)|(y>=t))
        if len(x)==0: T.append((j+1,len(c)-1,e,s,t,0));break
        k=j+1+x[0]//SUB;T.append((j+1,int(k),e,s,t,1 if y[x[0]]>=t else -1));free=k
    return T
def pick(target,sig,mu,mv):
    net,rg,pr,dr,nt,nl=target
    for sd in range(200000):
        g=np.random.default_rng(sd);b,p=gen(g,sig,mu,mv);m=b[W:];d=m.reshape(21,6,4);dc=np.r_[2000,d[:,-1,3]];x=((dc[-1]/dc[0]-1)*100,(m[:,1].max()/m[:,2].min()-1)*100,abs(dc[-1]-dc[0])/abs(np.diff(dc)).sum(),((d[:,:,1].max(1)-d[:,:,2].min(1))/dc[:-1]).mean()*100)
        if abs(x[0]-net)>.4 or abs(x[1]-rg)>.5 or abs(x[2]-pr)>.06 or abs(x[3]-dr)>.1: continue
        T=trades(b,p)
        if any(z[0]<W for z in T) or len(T)!=nt or sum(z[5]<0 for z in T)!=nl or any(z[5]==0 for z in T): continue
        return sd,x,b[W:].round(2).tolist(),[(z[0]-W,z[1]-W,*map(float,z[2:5]),z[5]) for z in T]
A=pick((0.,5.5,.05,1.36,2,2),.0085,.0,.0);B=pick((3.9,7.9,.21,1.43,3,1),.0089,.0,.0019)
for k in(A,B): print(k[0],np.round(k[1],2),[(z[0],z[1],z[5]) for z in k[3]])
json.dump(dict(A=A[2:],B=B[2:]),open(os.environ['XAU_WORK']+'/pseudo.json','w'))
