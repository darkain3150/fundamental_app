import numpy as np
from engine import sim
def go(path,orders):
    o=np.array(path,float);h=o+.1;l=o-.1;c=o.copy();a=[np.array(x) for x in zip(*orders)]
    for i in (0,2,6,7):a[i]=a[i].astype(np.int64)
    for i in (1,3,4,5,8,9):a[i]=a[i].astype(float)
    return sim(o,h,l,c,*a)
# i,D,type,px,sl,tp,exp,xt,trail,be
L=(0,1,1,105.,3.,0,9,9,0,0);S=(0,-1,1,95.,3.,0,9,9,0,0)
r=go([100,98,94,96,99,102,106,107,108,109],[L,S]);assert r[0,2]==-1 and r[0,0]==2 and r[0,1]==4,r   # short first & stopped (ask 99.1+.3>97)
assert abs(r[0,3]+5.4)<1e-9 and r[1,2]==1 and r[1,0]==6,r     # fills 93.95, gaps through SL 96.95 to ask 99.3+.05 ; later long is legitimate
r=go([100]*10,[(2,1,0,0.,5.,0,0,8,0,0)]);assert abs(r[0,3]+.40)<1e-9,r   # flat market costs exactly spread+2 slips
r=go([100]*10,[(2,-1,0,0.,5.,0,0,8,0,0)]);assert abs(r[0,3]+.40)<1e-9,r
r=go([100,100,100,90,90,90],[(1,1,0,0.,5.,0,0,5,0,0)]);assert abs(r[0,3]-(89.95-100.35))<1e-9,r  # gap through SL fills at open
print('engine tests ok')