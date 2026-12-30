"""Upper bound of predictability: learners on ~190 features (returns of many lengths, views, technical family votes, volume, regime). Each month predicted by a model that never saw it (6 trading days purged both sides)."""
from bk import *
import LF,sys
from constitution import H as HY
from sklearn.linear_model import Ridge
import lightgbm as lgb
def feats():
    c=LF.ctxF();X=[];K=[];q0=np.concatenate([at_clock(x) for x in(125,600,960,1260)]);q0=np.sort(q0[q0>600]);jd=np.searchsorted(c.q,q0,side='right')-1;q0=q0[jd>=0];jd=jd[jd>=0];n=len(q0);A=AT5[q0]
    g=lambda s:(s[:,B1]-s[:,B2])
    for L in(3,12,24,48,96,272,816,1360,2720,5440):X.append(g(np.nan_to_num(ret8(q0,L)/L**.5)));K.append(f'ret{L}')
    for n_,v in HY['fundamental'].items():
        s=np.nan_to_num(np.asarray(v['f'](c),float)*np.ones((c.nD,8)));s=(LF.ord_(s)-3.5)*(s.std(1,keepdims=True)>1e-15);X.append(g(s[jd]));K.append('v:'+n_)
    for tf,mins in(('b',60),('c',240)):
        b=Bars(mins);fam={}
        for nm,(f,fn,t) in REG.items():
            if tf in t or not set(t)<=set('abc'):
                s=np.nan_to_num(np.asarray(fn(b),float));fam[f]=fam.get(f,0)+pd.DataFrame(np.sign(s)).ewm(halflife=6).mean().to_numpy()
        i=np.searchsorted(b.e,q0-1,side='right')-1
        for f,s in fam.items():X.append(s[i]);K.append(f't:{f}{tf}')
    c_=M.c[q0-1]
    for w in(272,1360,2720):hi=pd.DataFrame(M.h).rolling(w,min_periods=100).max().to_numpy()[q0-1];lo=pd.DataFrame(M.l).rolling(w,min_periods=100).min().to_numpy()[q0-1];X.append((c_-lo)/(hi-lo+1e-9)-.5);K.append(f'pos{w}')
    sv=pd.DataFrame(np.sign(M.c-M.o)*VOL);vv=pd.DataFrame(VOL)
    for w in(48,272,1360):X.append((sv.rolling(w,min_periods=20).sum()/vv.rolling(w,min_periods=20).sum()).to_numpy()[q0-1]);K.append(f'svol{w}')
    Xs=np.stack(X,2);disp=np.nanstd(np.nan_to_num(ret8(q0,5440)),1);clk=SM[q0]
    ctxt=np.stack([np.repeat(z[:,None],28,1) for z in(disp,clk/1440.,ddow[di[q0]]*1.)],2);return q0,Xs,K,ctxt
def target(q0,h):
    f=np.full((len(q0),28),np.nan);k=q0+h<N;f[k]=(np.log(M.o[q0[k]+h])-np.log(M.o[q0[k]]))/(AT5[q0[k]]/M.o[q0[k]]);return np.clip(f/(h/272)**.5,-4,4)
def lmo(q0,X,y,fit,purge=6*272):
    P=np.full(y.shape,np.nan);mo=lv.mon[q0]
    for m in range(1,10):
        te=mo==m;a,b=q0[te].min(),q0[te].max();tr=((q0<a-purge)|(q0>b+purge));Y=y[tr].ravel();k=~np.isnan(Y)&~np.isnan(X[tr].reshape(-1,X.shape[2])).any(1);P[te]=fit(X[tr].reshape(-1,X.shape[2])[k],Y[k])(X[te].reshape(-1,X.shape[2])).reshape(-1,28)
    return P
def ridge(lam):
    def f(X,y):
        s=X.std(0)+1e-9;a=np.r_[X/s,-X/s];b=np.r_[y,-y];m=Ridge(lam,fit_intercept=False).fit(a,b);return lambda Z:m.predict(np.nan_to_num(Z)/s)
    return f
def gbm(nc):
    def f(X,y):
        a=np.r_[X,np.c_[-X[:,:-nc],X[:,-nc:]]];b=np.r_[y,-y];m=lgb.train(dict(objective='l2',learning_rate=.03,num_leaves=7,min_data_in_leaf=800,feature_fraction=.3,bagging_fraction=.5,bagging_freq=1,lambda_l2=50,verbose=-1,num_threads=2,seed=1),lgb.Dataset(a,b),150);return lambda Z:(m.predict(Z)-m.predict(np.c_[-Z[:,:-nc],Z[:,-nc:]]))/2
    return f
if __name__=='__main__':
    q0,X,K,Z=feats();print('rows',len(q0),'features',len(K));np.savez(S+'/ml1.npz',q0=q0,X=X.astype(np.float32),Z=Z,K=K);XZ=np.concatenate([X,Z],2);mo=lv.mon[q0];w=np.unique(lv.wkid[q0],return_inverse=True)[1];out={}
    for h in(136,272,816,1360):
        y=target(q0,h)
        for nm,fit,D in(('ridge 1e4',ridge(1e4),X),('ridge 1e6',ridge(1e6),X),('gbm',gbm(3),XZ)):
            P=lmo(q0,D,y,fit);ok=~np.isnan(y).any(1)&~np.isnan(P).any(1);ic=np.full(len(q0),np.nan);a=P[ok];b=y[ok];ic[ok]=(a*b).sum(1)/np.sqrt((a**2).sum(1)*(b**2).sum(1));s=pd.Series(ic[ok]).groupby(w[ok]).sum();out[h,nm]=P;print(h,nm,'IC %.3f t %.2f'%(np.nanmean(ic),s.sum()/np.sqrt((s**2).sum())),'by month',np.round([np.nanmean(ic[mo==m]) for m in range(1,10)],2),flush=True)
    pd.to_pickle(out,S+'/ml1_p.pkl')
