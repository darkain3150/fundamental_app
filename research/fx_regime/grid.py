import sys,itertools;from port import *
mode=sys.argv[1];M,F,E,X=ctx();r=[]
for thr,q,t,z,(mn,cf),fr in itertools.product((1.2,1.8,2.4),('none','range','disp'),('none','flow','dip','break','fib'),('flat','more','less'),MG.items(),(True,False)):
    s=sig(M,F,E,X,mode,thr,q,t,z);m,l=run(M,[s],[cf],fri=fr);p,w,c=st(M,l);r.append((mode,thr,q,t,z,mn,fr,*m.ret,m.min_eq.min(),m.wd.min(),m.risk.max(),p,w,c))
pd.DataFrame(r,columns=['mode','thr','quiet','tim','size','mg','fri',*range(1,10),'min_eq','wd','risk','pips','win','n']).to_pickle(f'{S}/g_{mode}.pkl')
