"""Non-JPY pairs: reversion that stops at the mean needs a target, not a trail. Which strength horizon, and is it more than chance (week-shifted signals)?"""
import itertools,sys;from port import *;from concurrent.futures import ProcessPoolExecutor
NJ=np.array(['JPY' not in p for p in PAIRS]);C_=None
def msig(M,F,E,X,L,thr,calm,only_dir=-1):
    b=X if L==480 else np.nan_to_num(F[f'gap{L}']);sd=np.nanstd(b[:,NJ]);d=only_dir*np.sign(b)*(np.abs(b)>thr*sd);h=(np.asarray(M.HT.hour)+1)%24
    if calm:d=np.where(np.nan_to_num(E['disp72'],nan=9.)<.95,d,0)
    d=np.where((h<14)[:,None],d,0);d[:24]=0;a=np.abs(b);return d,a,np.clip(a/(1.5*sd),.6,1.5)
PR=list(itertools.product((48,72,120,240,480),(1.,1.5,2.),(0,1),((.75,1.5),(1.,0),(2.,0)),(0,.5,1.),(48,120)))
def one(a):
    global C_
    C_=C_ or ctx();M,F,E,X=C_;i,sh=a;L,thr,calm,(st_,tr),tp,h=PR[i];s=msig(M,F,E,X,L,thr,calm)
    if sh:s=tuple(np.roll(x,120*sh,0) for x in s)
    m,l=run(M,[s],[[st_,tr,99,1,tp,1.,0,h,1.,12]],k=.03,rmax=.0063,only=NJ);x=l[:,4]/M.pip[(l[:,2]%28).astype(int)] if len(l) else np.zeros(1);return (*PR[i][:3],f'{st_}/{tr}',tp,h,sh,*m.ret,x[x>0].mean() if (x>0).any() else 0,x[x<=0].mean() if (x<=0).any() else 0,100*(x>0).mean(),len(l)/9)
if __name__=='__main__':
    n=len(PR);jobs=[(i,0) for i in range(n)]+[(i,s) for s in range(4,36,2) for i in range(0,n,6)]
    with ProcessPoolExecutor(4) as e:d=pd.DataFrame(list(e.map(one,jobs,chunksize=20)),columns=['L','thr','calm','stop','tp','hold','sh',*range(1,10),'W','Ls','win','n'])
    mc=list(range(1,10));d['mean']=d[mc].mean(axis=1);r=d[d.sh==0];print('real: n',len(r),'positive',(r['mean']>0).mean().round(2),'median',r['mean'].median().round(4))
    for c in('L','thr','calm','stop','tp','hold'):print(c,r.groupby(c)['mean'].mean().mul(100).round(2).to_dict())
    print(r.groupby(['L','tp'])['mean'].mean().mul(100).round(2).unstack().to_string());print(r.sort_values('mean',ascending=False).head(6).round(3).to_string())
    k=set(range(0,n,6));rr=r.iloc[sorted(k)];z=d[d.sh>0]
    for L in(48,72,120,240,480):a=rr[rr.L==L]['mean'].mean();b=z[z.L==L].groupby('sh')['mean'].mean();print('L',L,'real %.4f'%a,'shifted mean %.4f max %.4f'%(b.mean(),b.max()),'share>=real',(b>=a).mean().round(2))
