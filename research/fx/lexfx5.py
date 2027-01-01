"""5巡目: 4時間の単位だけを1つの持ち高にまとめる。決めごとは README.md。使い方: lexfx5.py AB|BA"""
import sys,numpy as np,fx,book
from numba import njit
from lexfx import OUT,HOLD,hold,box,sr
@njit(cache=True)
def strong(s,q,live,b):
    o=np.zeros_like(s)
    for j in range(s.shape[1]):
        p=0.
        for i in range(len(s)):
            if i and b[i]!=b[i-1]: p=0.
            if live[i,j]:
                if p*s[i,j]<=0: p=0.
                if abs(s[i,j])>q[j]: p=1. if s[i,j]>0 else -1.
            o[i,j]=p
    return o
def units():
    Z={s:np.load(OUT%s) for s in 'AB'};n=Z['A']['names'];ok=np.array(['カルマン' not in x for x in n])
    for s in 'AB': ok&=(Z[s]['cnt']>0).sum(1)>=6
    return Z,np.flatnonzero(ok)
def pick(Z,I,s,frac=.1):
    g=np.load(OUT%(s+'rel'))['R'][0][I*3][:,Z[s]['wk']].astype(float);g-=g.mean(0);z=np.r_[sr(g),-sr(g)];t=np.argsort(-z)[:int(len(z)*frac)];return I[t%len(I)],np.where(t<len(I),1.,-1.)
def score(Z,B,T,G):
    s=np.zeros((len(B.ms),7));one=np.ones(len(B.ms));bits=Z[B.side]['bits'][:,T]
    for j in range(7):
        V=np.unpackbits(bits[j],axis=1)[:,:len(B.ms)].astype(bool);x=s[:,j].copy()
        for v,g in zip(V,G): hold(v,one,HOLD[0],B.ok[:,j],B.b,g,x)
        s[:,j]=x
    return s-s.mean(1)[:,None]
def main(a,b):
    Z,I=units();T,G=pick(Z,I,a);A_,B=box(a),box(b);sa,s=score(Z,A_,T,G),score(Z,B,T,G);o=book.gold(b)[B.wk];print(a+'で選び'+b+'で測る 単位',len(T),'買いの割合',round(float((G>0).mean()),2))
    def show(nm,w):
        w=w-np.where(B.u>0,w/np.where(B.u>0,B.u,1),0).mean(1)[:,None]*B.u;g,k,r=B.account(w,parts=True);y=(g-k+r).sum(1);q=y[B.wk];l=w.copy();l[1:]=w[:-1];l[0]=0
        print(' ',nm,'費用前',B.sr(g.sum(1)),'30分遅れの費用前',B.sr(B.account(l,parts=True)[0].sum(1)),'費用後',B.sr(y),'費用の年率',round(float(k.sum(1)[B.wk].mean()/g.sum(1)[B.wk].std()*fx.YR),2),'金との相関',round(float(np.corrcoef(q,o)[0,1]),2),'足した差',[round(book.sr(o/o.std()+v*q/q.std())-book.sr(o),3) for v in(.25,.5,1)],flush=True);return y
    show('ア 比例',fx.band(s/sa.std(0)*B.u,.25*B.u))
    for p in(.8,.9,.95): show(f'イ 上位{100-p*100:.0f}%',strong(s,np.quantile(np.abs(sa),p,axis=0),B.ok,B.b)*B.u)
if __name__=='__main__': main(*sys.argv[1])
