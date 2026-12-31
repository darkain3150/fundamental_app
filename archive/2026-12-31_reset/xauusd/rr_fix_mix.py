"""T054②: 1時間足の買い(2R・3R)と、H4の抜け、4時間足の箱(2R)を同じ重みで合わせる。"""
from box18 import *
import free
S=free.S
e=lambda x,off,dl:(lambda F,en,bx:(lambda v:play(o,h,l,c,bx,F['c'],en,(np.nan_to_num(v(x[3]))>0)&np.isfinite(F['a']),1,v(x[4]),F['c']+2*(F['c']-v(x[4])),np.full(len(F['c']),np.nan),np.zeros(len(F['c']),bool),0,dm,ND,no,dl,.3,.05)[1])(lambda s:np.asarray(np.broadcast_to(eval(s,dict(F)),len(F['c'])),float)))(*FT[off])
nz=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':];b4=[nz(sum(e(x,0,d) for x in L18 if x[0]=='B')) for d in(0,1)];h4=[nz(user_h4.run(delay=d)[1]) for d in(0,1)]
for r in(2,3):
    z=np.load(S+f'rr60_{r}.npy');h1=[nz(z[0]),nz(z[1])];print('相関 1h/H4の抜け/4hの箱',np.corrcoef([h1[0],h4[0],b4[0]]).round(2).tolist())
    for nm,f in((f'1時間足{r}R',lambda d:h1[d]),(f'1時間足{r}R+H4の抜け',lambda d:h1[d]+h4[d]),(f'1時間足{r}R+4時間足の箱',lambda d:h1[d]+b4[d]),('3つ',lambda d:h1[d]+h4[d]+b4[d])): q=why.brief(f(0));print(nm,f"シャープ{q['シャープ']:.2f} マイナス月{q['マイナス月']} 連続{q['隣り合う']}",why.gate(f(0),f(1)))
