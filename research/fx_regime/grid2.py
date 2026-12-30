"""Adaptive: each pair's own recent tendency (does an L-hour move continue or revert?) measured on closed data decides follow or fade. part=0..2"""
import sys,itertools;from port import *
part=int(sys.argv[1]);M,F,E,X=ctx();c=np.log(M.H['c']);A=M.AT/M.H['c'];n=len(c);r=[]
def lag(x,L):return np.vstack([np.full((L,28),np.nan),x[:-L]])
L=(24,48,72)[part]
for W,unit,md in itertools.product((240,480,960),('pair','currency'),('adapt','follow','fade')):
    if md!='adapt' and (W!=240 or unit!='pair'):continue
    z=(c-lag(c,L))/(A*(L/24)**.5);H2=24;pay=lag(z,H2)*(c-lag(c,H2))/A       # known now: did following the move of 24h ago pay?
    pay=np.where(np.isnan(pay),0,pay)
    if unit=='currency':
        q=np.zeros((n,8));
        for p in range(28):q[:,B1[p]]+=pay[:,p]/7;q[:,B2[p]]+=pay[:,p]/7
        pay=(q[:,B1]+q[:,B2])/2
    mu=pd.DataFrame(pay).rolling(W,min_periods=W//2).mean().to_numpy();sg=np.sign(np.nan_to_num(mu))*(np.abs(np.nan_to_num(mu))>.05) if md=='adapt' else np.full_like(z,1. if md=='follow' else -1.)
    G=np.nan_to_num(F['gap'+str(L)])
    for src,thr,size,(mn,cf) in itertools.product(('pair','strength'),(.7,1.2),('flat','more'),MG.items()):
        b=np.nan_to_num(z) if src=='pair' else G/1.4;d=np.sign(b)*(np.abs(b)>thr)*sg;d[:24]=0;a=np.abs(b);s=(d,a,np.ones_like(a) if size=='flat' else np.clip(a/1.3,.5,1.6));m,l=run(M,[s],[cf]);p,w,k=st(M,l);r.append((md,f'{unit}{W}',src,L,thr,size,mn,*m.ret,m.min_eq.min(),m.wd.min(),m.risk.max(),p,w,k))
pd.DataFrame(r,columns=['mode','quiet','tim','L','thr','size','mg',*range(1,10),'min_eq','wd','risk','pips','win','n']).to_pickle(f'{S}/g_ad{part}.pkl')
