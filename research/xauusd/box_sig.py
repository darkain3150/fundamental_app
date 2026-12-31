"""T011 差し引き持ち高を「箱の合意」とみなし、遅延への強さ・続く長さ・強さ別の先の値動きを測る。"""
from box_net import *
from eng import Data
A=Data('2025-12-31 23:59');gi=g['i'];hr=(t.hour>=2)&(t.hour<21);yr=t.year.values
def sig(tf,v,sel=None,n=96*20):
    M=np.load(S+f'pos_{tf}_{v}.npy');p=(M if sel is None else M[:,sel]).sum(1);x=pd.Series(np.where(hr,p,np.nan));r=x.rolling(n,min_periods=500);return ((x-r.mean().shift())/r.std().shift()).values   # 直近20日の平均と標準偏差だけで標準化
if __name__=='__main__':
    last=pd.Series(np.arange(len(A.t))).groupby(A.d.srv.dt.normalize()).last();le=last.reindex(day).values
    for tf,v in((5,0),(15,0),(60,0),(5,1),(15,1)):
        z=sig(tf,v);ok=np.isfinite(z)&np.isfinite(vol);u=vol*2   # 1時間の普段の値幅の目安
        print(f'■TF{tf} 版{v} 相関(×100)とt。横=測り始めの遅れ')
        for H in(15,60,120,240):
            s=f'  先{H}分 '
            for dl in(0,1,5,15):
                a=np.minimum(gi+dl,le);e=np.minimum(gi+dl+H,le);f=(A.o[e]-A.o[a])/u;s+=f' | 遅れ{dl}分'
                for y in(2023,2024,2025):
                    k=ok&(yr==y)&(gi+dl+H<=le);zz=z[k];ff=f[k]-f[k].mean();c=np.corrcoef(zz,ff)[0,1];dd=pd.Series(zz*ff).groupby(ds[k]).sum();s+=f' {c*100:+.1f}(t{dd.mean()/dd.std()*len(dd)**.5:+.1f})'
            print(s)
        a=np.minimum(gi+1,le);e=np.minimum(gi+121,le);f=A.o[e]-A.o[a]
        print('  強さ別 先2時間の平均$(1分遅れ、同年平均との差)');q=pd.cut(z,[-99,-2,-1,-.5,.5,1,2,99])
        for y in(2023,2024,2025):
            k=ok&(yr==y)&(gi+121<=le);G=pd.Series(f[k]-f[k].mean()).groupby(np.asarray(q)[k]).agg(['mean','size']);print('   ',y,' '.join(f'{r["mean"]:+.2f}(n{int(r["size"])})' for _,r in G.iterrows()))
