"""T049: cmp_user.py で上位の自作と、ユーザー提示の上位を、同じ1分単位の口座(user_dc.jd/best、34か月)、近傍、why.gate、取引の引き直しで比べる。XAU_TF=15 と 60 で分けて動かす。"""
import sys;import free as FR0
from life import *
import user_dc as DC,why
from user_h4_chk import con
TF_=TF
def conv(M,r):
    j=r[:,1].astype(int);k=r[:,2].astype(int);o=M.raw[0];e=o[j]+.35;T=pd.DataFrame(dict(側=1,i=j,k=k,入=e,出=e+r[:,3],R=r[:,4],理由=r[:,5],損益=r[:,3]));return T[DC.dm[T.i]>=0].reset_index(drop=True)
def boot(T,rs=(.01,.0125,.015,.02)):
    g=np.random.default_rng(1);mon=DC.t[T.k].to_period('M');cnt=pd.Series(1,index=mon).groupby(level=0).sum().reindex(pd.period_range('2023-03','2025-12',freq='M'),fill_value=0).values;r=(T.損益/T.R).values;O=[]
    for f in rs:
        z=0
        for _ in range(3000):
            y=r[g.integers(0,len(r),cnt.sum())];E=1.;Q=[];j=0
            for c_ in cnt:
                if E>=1.1:E=1.
                s0=E
                for _ in range(c_):E*=1+f*y[j];j+=1
                Q.append(E/s0-1)
            Q=np.array(Q);a=Q<0;b=(Q>=0)&(Q<.01);z+=con(a)+con(b)==0 and (Q.mean()>=.02 or (Q>=.02).mean()>=.85)
        O.append(round(z/30,1))
    return O
def best(T):
    """最初の2か月で失格した賭け方は判定する月がないので外す(失格と同じ扱い)"""
    X=[DC.jd(T,r,2) for r in DC.RS if len(DC.ac(T,r)[0])>2];b=[d for d in X if DC.lim(d) and d['失格']==0];return [d['リスク'] for d in X if DC.ok(d) and DC.lim(d)],(max(b,key=lambda d:d['平均']) if b else None)
def rep(nm,T,D,D1=None,bt=True):
    w=T.損益>0;p,b=best(T);s=lambda d:why.norm_(pd.Series(d,DC.DS)).loc['2023-07-01':];y=pd.Series(D,DC.DS).groupby(DC.DS.year).sum().round(1).tolist()
    print(nm,'|',len(T),'回 勝率%.1f 勝/負pips %.0f/%.0f PF%.2f'%(w.mean()*100,T.損益[w].mean()*10,T.損益[~w].mean()*10,T.損益[w].sum()/-T.損益[~w].sum()),'年別R',y,'計%.1f'%sum(y),'保有h %.0f 日またぎ%.0f%%'%((T.k-T.i).mean()/60,(DC.dm[T.i]!=DC.dm[T.k]).mean()*100));print('   基準を満たすリスク',p,'上限内の最大',b);
    if bt: print('   引き直し%(1/1.25/1.5/2%)',boot(T),'gate',why.gate(s(D),s(D1)) if D1 is not None else '',flush=True)
if __name__=='__main__':
    if TF==15:
        import box14;from logics14 import L14
        M=box14.prep14(Free());assert np.array_equal(M.raw[0],DC.o);L=Life(M);x=next(x for x in L14 if 'Dual Thrust' in x[2]);r,D=L.one(x,'B');r1,D1=L.one(x,'B',1);rep('自作側(公開手法) Dual Thrust',conv(M,r),D,D1)
        for k in('.3','.4','.6','.7'):
            y=tuple(z.replace('.5*rdt',k+'*rdt').replace('1.5*rdt','1.5*rdt') if isinstance(z,str) and i in(4,6) else z for i,z in enumerate(x));r,D=L.one(y,'B');rep(f'  係数{k}',conv(M,r),D,bt=False)
        for q in('1.2','1.8','2.0'):
            y=tuple(z.replace('1.5*rdt',q+'*rdt') if isinstance(z,str) and i==8 else z for i,z in enumerate(x));r,D=L.one(y,'B');rep(f'  利確{q}',conv(M,r),D,bt=False)
    M2,H=load();L2_=Life(M2);assert np.array_equal(M2.raw[0],DC.o)
    for i,x in H:
        if x[2] in(('金利とドルが追い風の日の押し','4時間足の谷が3本守られ、1時間足が山を抜く') if TF==15 else ('下げの足を丸ごと包む陽線が平均の上で出る','ドル円が24時間上げても金の安値が下がらない')) and x[0]=='B':
            if i==1 or i==3 or TF==60:
                for f in 'ABCD':
                    r,D=L2_.one(x,f)
                    if f=='B': rep('自作 '+x[2]+' '+f,conv(M2,r) if not x[5] else conv(M2,r),D,L2_.one(x,f,1)[1]) if not x[5] else print('指値/逆指値',x[2])
    if TF==60:
        import user_h4
        T,D=user_h4.run();rep('ユーザー T046',T,D,user_h4.run(delay=1)[1])
        for k in(1,2,3): T,D=user_h4.run(off=k);rep(f'  T046 区切り+{k}h',T,D,bt=False)
        T,D=DC.run('2R',side='買い');rep('ユーザー T047 2R買い',T,D,DC.run('2R',side='買い',delay=1)[1])
