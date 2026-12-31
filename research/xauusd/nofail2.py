"""失格しなかった形の確かめ。使い方: nofail2.py 考え方:向き ...(r56all・r7 から)"""
import sys,numpy as np,pandas as pd,nofail as nf,tk,os
from numba import njit
@njit
def boot(q,mae,day,mon,nm,risk,n,months,seed):
    """月ごとのかたまりを無作為に並べ、months か月動かす。q・mae は損切り幅(S)に対する倍率。戻り: 失格の割合, 許容リスク超えの割合, 最終損益%"""
    np.random.seed(seed);f=0;g=0;E=np.zeros(n)
    a=np.zeros(nm+1,np.int64)
    for i in range(len(mon)): a[mon[i]+1]=i+1
    for i in range(nm): a[i+1]=max(a[i+1],a[i])
    for r in range(n):
        B=100.;base=100.;bad=0;w=0;tot=0.
        for m in range(months):
            if B>=110: B=100.
            k=np.random.randint(nm);pd_=-1
            for i in range(a[k],a[k+1]):
                if day[i]!=pd_: base=B;pd_=day[i]
                low=B+mae[i]*risk
                if low<base*.95 or low<90: bad=1
                if low<base*.965 or low<93: w=1
                B+=q[i]*risk;tot+=q[i]*risk
        f+=bad;g+=w;E[r]=tot
    return f/n*100,g/n*100,E
def ticks(z):
    """元の気配から、入り・出・最大逆行を計算し直す(0.3秒後の最初の気配)。"""
    o=[]
    for f in tk.weeks('2023-01-01','2027-01-01'):
        t,a,b,_,_=tk.load(f)
        for x in z[(z.ti>=t[0])&(z.ti<=t[-1])].itertuples():
            i,j=np.searchsorted(t,[x.ti+300,x.to+300]);j=min(j,len(t)-1);m=(a[i:j+1]+b[i:j+1])/2;d=x.d*(m-m[0]);o.append((x.Index,d[-1]-400,min(0,d.min())-400,(t[i+1:j+1]-t[i:j]).max()/60000))
    return pd.DataFrame(o,columns=['ix','q2','mae2','空き分']).set_index('ix')
if __name__=='__main__':
    for a in sys.argv[1:]:
        k,u=a.split(':');F=[f for f in('r56all','r7') if len(pd.read_parquet(nf.D+f+'.pq',columns=['k'],filters=[('k','==',k)]))][0]
        z=pd.read_parquet(nf.D+F+'.pq',filters=[('k','==',k),('u','==',u),('rep','==',-1)]);z=z[z.ti<nf.END].sort_values('ti').reset_index(drop=True);c=ticks(z) if F=='r56all' else None
        print('==',a,len(z))
        if c is not None: print(' 計算し直しとの差(pips) 損益',round((c.q2-z.q).abs().max()/100,2),'逆行',round((c.mae2-z.mae).abs().max()/100,2),'足りない件',len(z)-len(c))
        y=pd.to_datetime(z.ti,unit='ms');per=np.where(y<'2024','23',np.where(y<'2025','24',np.where(y<'2026','25',np.where(y<'2026-08','26前','26後'))))
        print(' 時期 件数/平均pips/1秒遅れ/実気配/R合計',{p:(len(g),round(g.q.mean()/100,1),round(g.q1.mean()/100,1),round(g.qr.mean()/100,1),round((g.q/g.S).sum(),1)) for p,g in z.groupby(per)})
        print(' 最大逆行/S 最悪5件',(z.mae/z.S).nsmallest(5).round(2).tolist(),'保有h中央/最長',round(((z.to-z.ti)/3.6e6).median(),2),round(((z.to-z.ti)/3.6e6).max(),1))
        mon=(y.dt.year-2023)*12+y.dt.month-1
        for nm,q in(('指定の費用',z.q),('実気配の費用',z.qr)):
            for r in(.1,.25,.5,1.):
                f,g,E=boot((q/z.S).values,(z.mae/z.S+(q-z.q)/z.S).values,(z.to//nf.DAY).values,mon.values,47,r,5000,47,1);print(f'  {nm} リスク{r} 失格{f:.1f}% 許容超え{g:.1f}% 47か月の損益% 中央{np.median(E):.1f} 下5%{np.percentile(E,5):.1f} 負けの割合{(E<0).mean()*100:.0f}%')
