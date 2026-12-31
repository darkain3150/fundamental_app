"""T011 地図の升目を、過去の年だけで選んで次の年に売買する。持ち高は差し引きし、往復0.4$を引く。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from map_tod import *
nc=np.flatnonzero(~cst);H2=np.array([1410 if r[2]=='引け' else r[0]+r[2] for r in rows]);T1=np.array([r[0] for r in rows]);tg=np.arange(180,1411,30);PX=np.array([ent[:,ix[x]] if x<1410 else G[:,ix[x]] for x in tg]).T;gt={x:i for i,x in enumerate(tg)}
w0=np.nan_to_num(X/np.nanstd(Fu,0))   # 升目ごとに値幅をそろえる
def trade(cells,sg,y,Xw,gross=False,min_e=0.,mu=None):
    k=yr==y;pos=np.zeros((k.sum(),len(tg)))
    for c,s in zip(cells,sg): pos[:,gt[T1[c]]:gt[H2[c]]]+=(s*Xw[k][:,c])[:,None]
    pos/=atr[k][:,None];p=np.nan_to_num(PX[k]);bad=np.isnan(PX[k]);pos[bad]=0
    dp=np.diff(PX[k],axis=1);dp=np.nan_to_num(dp);q=np.c_[np.zeros(len(pos)),pos[:,:-1],np.zeros(len(pos))]
    g_=(pos[:,:-1]*dp).sum(1);return g_,g_-np.abs(np.diff(q,axis=1)).sum(1)*.2
def tt(ys,Xw):
    o=[]
    for y in ys:
        k=yr==y;f=Fu[k];q=(f-np.nanmean(f,0))*Xw[k];o.append(np.nanmean(q,0)/np.nanstd(q,0)*np.sqrt(np.isfinite(q).sum(0)))
    return np.array(o)
S_=lambda x:x.mean()/x.std()*252**.5 if x.std()>0 else 0.
def proc(perm=None):
    Xw=w0 if perm is None else w0[perm];XX=X if perm is None else X[perm];o={}
    for te,tr in((2024,(2023,)),(2025,(2023,2024))):
        t_=tt(tr,XX);m=t_.sum(0)/len(tr)**.5;same=(np.sign(t_)==np.sign(t_[0])).all(0)
        for c in(1.5,2.,2.5):
            z=nc[(np.abs(m)>=c)[nc]&same[nc]];a,b_=trade(z,np.sign(m[z]),te,Xw);o[te,c]=(len(z),S_(a),S_(b_))
    return o
a=proc();r=np.random.default_rng(1);Z=[]
for _ in range(200):
    p=np.arange(n)
    for y in(2023,2024,2025): k=np.flatnonzero(yr==y);p[k]=r.permutation(k)
    Z.append(proc(p))
for k,v in a.items():
    q=np.array([z[k] for z in Z]);print(f'試験{k[0]} 選ぶ基準t≥{k[1]} 升目{v[0]}(偶然{np.median(q[:,0]):.0f}) シャープ コスト前{v[1]:+.2f}(偶然で以上{(q[:,1]>=v[1]).mean()*100:.0f}%) コスト後{v[2]:+.2f}(偶然の中央{np.median(q[:,2]):+.2f}、以上{(q[:,2]>=v[2]).mean()*100:.0f}%)')
