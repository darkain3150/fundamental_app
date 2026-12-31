"""T051: 「月の口座残高が+目標に届いた後は、新しい取引のリスクをk倍」の確認。割合・目標・リスク・区切り・遅れ・始める月・引き直し。内部上限は初期比7%・日次3.5%"""
import sys
from risk_scan import *
RR=np.arange(.01,.0211,.0005)
def F_(k,g): return mk(f'{k} if B>=m0*(1+{g}) else 1.')
def okr(F,T):
    X=[jd(F,T,r) for r in RR];z=[d for d in X if not d['失格'] and d['マイナス連続']==0 and d['小月連続']==0 and (d['月平均']>=2 or d['達成']>=85)];return [float(d['リスク']) for d in z if d['落込']<=7 and d['日次']<=3.5]
def boot(T,k,g,f,n=3000,seed=1):
    G=np.random.default_rng(seed);mon=t[T.k].to_period('M');cnt=pd.Series(1,index=mon).groupby(level=0).sum().reindex(pd.period_range('2023-03','2025-12',freq='M'),fill_value=0).values;r=(T.損益/T.R).values;a_=np.zeros(3)
    for _ in range(n):
        y=r[G.integers(0,len(r),cnt.sum())];E=1.;Q=[];j=0;lo=1.
        for c_ in cnt:
            if E>=1.1:E=1.
            s0=E
            for _ in range(c_):E*=1+f*(k if E>=s0*(1+g) else 1.)*y[j];j+=1;lo=min(lo,E)
            Q.append(E/s0-1)
        Q=np.array(Q);a=Q<0;b=(Q>=0)&(Q<.01);z=con(a)+con(b)==0;a_+=[z,z and (Q.mean()>=.02 or (Q>=.02).mean()>=.85),lo<.9]
    return (a_/n*100).round(1).tolist()
if __name__=='__main__':
    L=[('T046',lambda **a:user_h4.run(**a)[0]),('T047',lambda **a:DC.run('2R',side='買い',**a)[0])]
    H=F_(.5,.02)
    for nm,R in [x for x in L if x[0]==sys.argv[1]]:
        V={'指定どおり':R(),'1分遅れ':R(delay=1),**{f'区切り+{k}h':R(off=k) for k in(1,2,3)}}
        for v,T in V.items(): print(nm,v,'半分@2% 基準かつ内部上限内のリスク',okr(H,T),'| 一定',okr(M['一定'],T))
        T=V['指定どおり']
        for k in(0,.25,.5,.75): print('  倍率',k,{g:okr(F_(k,g),T) for g in(.01,.015,.02,.025,.03,.04)})
        for r in(.014,.0145,.015,.0155,.016): print('  ',jd(H,T,r),'失格の始める月',sum(go(H,T,r,i)[5]>0 for i in st))
        for f in(.0125,.015): print('  引き直し(連続なし/基準/10%割れ) リスク',f,'半分',boot(T,.5,.02,f),'一定',boot(T,1.,.02,f))
        # 始める月ごとに、残りの月で連続が無いか
        q=[];q1=[]
        for i in st[:-12]:
            for z,F in((q,H),(q1,M['一定'])):
                m=go(F,T,.015,i)[0];a=m<0;b=(m>=0)&(m<.01);z.append((con(a)+con(b)==0,m.mean()>=.02))
        print('  始める月(12か月以上残る)',len(q),'連続なし/平均2%以上/両方 半分',np.sum(q,0).tolist(),int(sum(x and y for x,y in q)),'一定',np.sum(q1,0).tolist(),int(sum(x and y for x,y in q1)))

        # スワップ(買いの持ち越し1日あたり$/oz。日数は日付の変わり目の数、業者の値は未確認)
        for w in(0,.1,.25,.5):
            U=T.copy();x=w*(dm[U.k]-dm[U.i]);U['出']=U.出-x;U['損益']=U.損益-x;print('  スワップ',w,'基準内のリスク 半分',okr(H,U),'一定',okr(M['一定'],U))
        # 要件の報告項目(リスク1.5%)
        m,lot,p,dd,wd,wy,k_,cl=go(H,T,.015);U=T.iloc[:len(p)];w=p>0;hr=(U.k-U.i)/60
        def streak(b):
            a=z=0
            for x in b: z=z+1 if x else 0;a=max(a,z)
            return a
        eq=np.cumsum(p);D=pd.Series(p,index=t[U.k].normalize()).groupby(level=0).sum();bd=pd.bdate_range('2023-03-01','2025-12-31');D=D.reindex(bd,fill_value=0)
        q=U.損益.values*10;print('  報告項目',dict(件数=len(p),月平均件数=round(len(p)/34,1),勝率=round(w.mean()*100,1),平均pips=(round(q[w].mean()),round(q[~w].mean())),最大pips=(round(q.max()),round(q.min())),平均円=(int(p[w].mean()),int(p[~w].mean())),最大円=(int(p.max()),int(p.min())),平均保有h=round(hr.mean()),日またぎ=round((dm[U.i]!=dm[U.k]).mean()*100),初期比落込=round(dd*100,1),最高からの落込_決済=round(float((np.maximum.accumulate(np.r_[0,eq])-np.r_[0,eq]).max()/1e5),1),日次=round(wd*100,1),連勝=streak(w),連敗=streak(~w),PF=round(p[w].sum()/-p[~w].sum(),2),シャープ_決済日=round(D.mean()/D.std()*252**.5,2),ロット=(round(lot.min(),2),round(float(np.median(lot)),2),round(lot.max(),2)),最低ロット切上=int(cl)))
        print('  月次%',dict(zip([str(x) for x in pd.period_range('2023-03','2025-12',freq='M')],np.round(m[2:]*100,1).tolist())))
