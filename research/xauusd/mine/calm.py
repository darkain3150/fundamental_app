"""111巡目: 候補2の売買を減らす。決めごとは TICK_RESULTS.md"""
import sys,os,io,contextlib,numpy as np,rb_path,cells,net,judge
from score import Box
M=rb_path.M;COST=.0086
def split(B):
    """候補2を 時刻・残り に分ける。時刻+残り=候補2 を確かめる"""
    with contextlib.redirect_stdout(io.StringIO()):
        sys.path.insert(0,os.path.dirname(rb_path.HERE));import base;dff,D,U,V,W=base.get();k='old';A=np.c_[U[k],V[k]];c=np.linalg.lstsq(A,W[k],rcond=None)[0];err=np.abs(A@c-W[k]).max()/np.abs(W[k]).max();u=np.full(len(B.ms),np.nan)
        for k in D: i=np.searchsorted(D[k]['ms'],B.ms);ok=(i<len(U[k]))&np.isnan(u);ok[ok]=D[k]['ms'][i[ok]]==B.ms[ok];u[ok]=c[0]*U[k][i[ok]]
    assert err<1e-6 and np.isfinite(u).all(),err;z=judge.cand2(B);return u,z-u
def form(B,u,r,q,h):
    w=q*u+r;o=np.zeros(len(w))
    for i in range(B.nb): m=B.b==i;o[m]=net.band(w[m],B.N[m],B.st[m],B.b[m],h*np.abs(w[m]*B.N[m]).mean()) if h else w[m]
    return o
if __name__=='__main__':
    B=Box(M+'select.npz');u,r=split(B);S=[(q,h) for q in(1.,.5,0.) for h in(0.,.25,.5,1.)];X=[]
    for q,h in S:
        w=form(B,u,r,q,h);v=[]
        for c in(COST,1e-12): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,c,g,k);v.append(B.sh(g-k))
        X.append(v[0]);t=np.r_[0,np.abs(np.diff(w))*B.N[1:]];print('時刻',q,'幅',h,'費用後',v[0].round(2),'平均',v[0].mean().round(2),'費用0',v[1].round(2),'売買の量(年)',round(t.sum()/np.abs(w*B.N).mean()/(B.wk.sum()/252),0))
    X=np.array(X);d=[]
    for i in range(3): j=[a for a in range(3) if a!=i];k=int(np.argmax(X[:,j].min(1)));d.append(X[k,i]-X[0,i]);print('残す期間',i,'選ばれた',S[k],'上がり幅',round(d[-1],2))
    al=(X.mean(0)-X[0]).mean();print('平均',round(np.mean(d),3),'12通りの平均の上がり幅',round(al,3),'全3期間で選ぶと',S[int(np.argmax(X.min(1)))],'★線を越えた' if np.mean(d)>=.2 and min(d)>0 and al>0 else '線に届かない')
