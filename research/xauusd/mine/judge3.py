"""108巡目の答え合わせ(種類の中の上位3割)。条件は TICK_RESULTS.md の107・108巡目の決めごと。出すのは★の有無だけ。使い方: judge3.py 組 種類 - 幅 費用の割合"""
import sys,json,time,os,numpy as np,rb_path,cells,hold3,net,judge
from concurrent.futures import ProcessPoolExecutor
from score import Box
M=rb_path.M;S=M+'SEALED/'
def positions(B,c,sel,ix):
    cells.B=B;net.IX=ix[np.sort(sel)];W=np.zeros((len(sel),len(B.x)),'f4');e=0
    with ProcessPoolExecutor(4) as P:
        for o,_,_ in P.map(net.job,[(q,c) for q in np.unique(net.IX//202)]): W[e:e+len(o)]=o;e+=len(o)
    return W/net.SC
def combine(B,W,Z,h):
    w=(W*Z[:,None]).sum(0).astype(float);o=np.zeros(len(w))
    for i in range(B.nb): r=B.b==i;o[r]=net.band(w[r],B.N[r],B.st[r],B.b[r],.25*np.abs(w[r]*B.N[r]).mean()) if h else w[r]
    return o
def main():
    c,fam,h=int(sys.argv[1]),sys.argv[2],int(sys.argv[4]);a=1;rt=float(sys.argv[5]);A=Box(M+'select.npz');ix=np.load(M+'cells.npz')['ix'];hold3.TI=ix//202*2+(ix%202)//101;hold3.SI=ix%202;hold3.NT=len(A.T)*2;n=np.bincount(hold3.TI,minlength=hold3.NT);hold3.NC=np.maximum(n,1);hold3.OKT=n>=30
    cells.B=A;net.IX=ix;net.COST=rt;G=[];K=[]
    with ProcessPoolExecutor(4) as P:
        for _,g,k in P.map(net.job,[(q,c) for q in range(len(A.T))]): G.append(g);K.append(k)
    G=np.concatenate(G)[:,A.wk];K=np.concatenate(K)[:,A.wk];db=A.db[A.wk];D=[slice(*(np.flatnonzero(db==i)[[0,-1]]+[0,1])) for i in range(3)];s2=cells.sh(G-K,D).min(1);tr=np.bincount(hold3.TI,s2,hold3.NT)/hold3.NC;sc=np.bincount(hold3.SI,s2,202)/np.maximum(np.bincount(hold3.SI,minlength=202),1);v=tr[hold3.TI]+sc[hold3.SI];PT=json.load(open(rb_path.HERE+'/parts.json'))['T'];k=np.array([q for q in range(len(ix)) if PT[ix[q]//202][1]==fam]);sel=np.sort(k[np.argsort(-v[k])[:max(1,round(len(k)*.3))]]);Z=1/(G-K).std(1)[sel]
    e=combine(A,positions(A,c,sel,ix),Z,h);ca=judge.cand2(A);print('形の数',len(sel),'選ぶ期間での年率(上げ下げ込み、参考)',A.sh(A.y(e,True)).round(2),flush=True);ke,kc=1/A.y(e,True).std(),1/A.y(ca,True).std();B=Box(M+'seal.npz');E=combine(B,positions(B,c,sel,ix),Z,h)*ke;C=judge.cand2(B)*kc
    def f(w):                                                                      # v1 は値幅の割合、v2・z1 は指定の費用
        y=B.y(w,True);z=B.y(w,True,0.);p=np.r_[0.,w[:-1]];p[np.r_[True,B.b[1:]!=B.b[:-1]]]=0.;q=np.bincount(B.di,rt*B.N*np.abs(w-p),B.nd);return B.sh(np.where(B.db==0,z-q,y))
    assert len(E)==len(C)==len(B.ms) and (E!=0).sum()>100;x,u,v=f(E),f(C),f(C+E);ok=lambda i:bool(x[i]>0 and v[i]>u[i]);g=ok(0) and ok(1);os.makedirs(S,exist_ok=True);p=S+'log.jsonl';used=sum(json.loads(l)['open'] for l in open(p)) if os.path.exists(p) else 0;op=g and used<10;star=op and ok(2);k=3 if op else 2
    open(p,'a').write(json.dumps(dict(t=time.time(),arg=sys.argv[1:],E=x[:k].tolist(),C=u[:k].tolist(),CE=v[:k].tolist(),open=int(op),star=star,sel=ix[sel].tolist()))+'\n');print('★ 合格の形あり' if star else '記録した(中身は見せない)')
if __name__=='__main__': main()
