import os,numpy as np,pandas as pd,sys;sys.path.insert(0,'../fx_strength');from panel import PAIRS;S='/tmp/claude-0/s/676557179081/scratchpad';DR=(S+'/y24',S+'/y25',S);R=[pd.read_pickle(d+'/seeds'+os.environ.get('SET','')+'.pkl') for d in DR];nf,ct=R[0]['nf'],R[0]['ct'];HZ=(4,24,72);O=[]
for r in R:
    o=r['o'].astype(float);mu=np.nanmean(r['fw'],0)[:,None,None,:,None,None];n,s,q=o[...,0],o[...,1],o[...,2];s2=s-n*mu;q2=q-2*mu*s+n*mu**2;O.append((n,s2,q2))
cost=np.mean([r['cost'] for r in R],0)[:,None,None,None]
def pick(k):
    a,b,c=[(x[0][:,:,:,:,k],x[1][:,:,:,:,k],x[2][:,:,:,:,k]) for x in O];n=a[0].sum(-1)+b[0].sum(-1);s=a[1].sum(-1)+b[1].sum(-1);q=a[2].sum(-1)+b[2].sum(-1);m=s/np.maximum(n,1);t=m/np.sqrt(np.maximum(q/np.maximum(n,1)-m*m,1e-6)/np.maximum(n,1));g=np.sign(m);qs=np.concatenate([a[1],b[1]],-1)*g[...,None];qn=np.concatenate([a[0],b[0]],-1)
    ok=(n>=24)&(a[1].sum(-1)*g>0)&(b[1].sum(-1)*g>0)&(((qs>0)&(qn>0)).sum(-1)>=6)&(np.abs(m)>1.5*cost);n3=c[0].sum(-1);m3=c[1].sum(-1)/np.maximum(n3,1)*g;return ok,t,m,n,m3,n3,g,a,b,c
if __name__=='__main__':
    print('tests per pair',O[0][0][0,...,0,0].size,'pairs',28)
    for T in(2.,2.5,3.,3.5,4.):
        row=[]
        for k in range(9):
            ok,t,m,n,m3,n3,*_=pick(k);z=ok&(np.abs(t)>=T)&(n3>=6);row.append((z.sum(),(m3[z]>0).mean() if z.any() else np.nan,m3[z].mean() if z.any() else np.nan,(m3[z]>1.5*np.broadcast_to(cost,z.shape)[z]).mean() if z.any() else np.nan,np.abs(m)[z].mean() if z.any() else np.nan))
        c=np.array(row[1:]);print(f't>={T}: found {row[0][0]} (shifted {np.nanmean(c[:,0]):.0f}, {np.nanmin(c[:,0]):.0f}-{np.nanmax(c[:,0]):.0f}) | same side in 2026 {row[0][1]:.3f} (shifted {np.nanmean(c[:,1]):.3f}, max {np.nanmax(c[:,1]):.3f}) | size chosen {row[0][4]:.3f} -> 2026 {row[0][2]:+.3f} (shifted {np.nanmean(c[:,2]):+.3f}, max {np.nanmax(c[:,2]):+.3f}) | beats costs {row[0][3]:.3f} ({np.nanmean(c[:,3]):.3f})')
    def tab(ax,names,T=2.5):
        for i,x in enumerate(names):
            v=[]
            for k in range(9):
                ok,t,m,n,m3,n3,*_=PK[k];z=ok&(np.abs(t)>=T)&(n3>=6);z=np.take(z,i,ax);v.append((z.sum(),np.take(m3,i,ax)[z].mean() if z.any() else 0,(np.take(m3,i,ax)[z]>0).mean() if z.any() else 0))
            w=np.array(v[1:]);yield x,v[0][0],w[:,0].mean(),v[0][1],w[:,1].mean(),w[:,1].std(),v[0][2],w[:,2].mean()
    PK=[pick(k) for k in range(9)];col='what found shifted size26 ctrl sd same26 ctrl_same'.split()
    print(pd.DataFrame(tab(0,PAIRS),columns=col).round(3).to_string(index=False));print(pd.DataFrame(tab(2,ct),columns=col).round(3).to_string(index=False));print(pd.DataFrame(tab(3,HZ),columns=col).round(3).to_string(index=False))
    f2=[a+x for x in(' HIGH',' LOW') for a in nf];d=pd.DataFrame(tab(1,f2),columns=col);d['z']=(d.size26-d.ctrl)/d.sd.clip(.02);print(d[d.found>=10].sort_values('size26',ascending=False).round(3).head(25).to_string(index=False))
