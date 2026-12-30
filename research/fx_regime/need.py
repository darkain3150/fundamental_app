"""How strong must an edge be? Normal daily results, 21 days, close everything at +4.3%, day floor -3.5%, month floor -7%."""
import numpy as np;rng=np.random.default_rng(1);z=rng.standard_normal((40000,21))
for sh in(0,1.4,3,5,6,7,8,10):
    b=(0,0)
    for sd in(.3,.5,.7,.9,1.1,1.3):
        c=np.cumsum(sh/252**.5*sd+sd*z,1);d=sh/252**.5*sd+sd*z;up=c>=4.3;bad=(d<-3.5)|(c<-7);iu=np.where(up.any(1),up.argmax(1),99);ib=np.where(bad.any(1),bad.argmax(1),99);b=max(b,((iu<ib).mean(),sd))
    print(f'Sharpe {sh:4}: best chance a month reaches 4.3% {b[0]*100:5.1f}% (daily sd {b[1]}%), nine in a row {b[0]**9*100:7.3f}%')
