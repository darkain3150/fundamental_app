"""T048の成績。引数 a=成績と口座 b=値の表(失格・基準) c=照合"""
from user_grid import *
import user_grid as U,itertools
if 'a' in sys.argv:
    print('■資金無限(0.01lot、中身を見る)。含み損の停止と日次目標は 主=あり')
    for b,nm in((1,'両方向'),(0,'逆行だけ')):
        inf(f'{nm} 目標・停止なし',both=b,day=0,flt=0);inf(f'{nm} 停止だけ30万円',both=b,day=0);inf(f'{nm} 目標だけ',both=b,flt=0);T,MR,S=inf(f'{nm} 主',both=b)
        for q,a in {'買いだけ':dict(side=1),'売りだけ':dict(side=-1),'一部決済':dict(part=1),'1.5倍・上限1lot':dict(mult=1.5,maxl=1.),'費用0':dict(sp=0.,sl_=0.)}.items(): inf(f'{nm} {q}(目標・停止なし)',both=b,day=0,flt=0,**a)
        for q,a in {'足の向きを見ない':dict(cd=0),'足の向きを逆に':dict(cd=-1),'間隔なし':dict(gap=0.)}.items(): inf(f'{nm} 部品: {q}(目標・停止なし)',both=b,day=0,flt=0,**a) if not(b==0 and q=='間隔なし') else None
    print('■口座(失格・月初の戻しあり)')
    for b,nm in((1,'両方向'),(0,'逆行だけ')):
        for p in(0,1):
            for L in(.01,.02,.05,.1,.2,.5): acc(f'{nm} {"一部決済" if p else "平均利確"} {L}lot 主',both=b,part=p,lot=L)
        for L in(.01,.05,.1): acc(f'{nm} 平均利確 {L}lot 目標・停止なし',both=b,lot=L,day=0,flt=0)
        for L in(.01,.05,.1): acc(f'{nm} 平均利確 {L}lot 1.5倍・上限1lot 主',both=b,lot=L,mult=1.5,maxl=1.)
        for L in(.05,.1,.2,.5): acc(f'{nm} 平均利確 {L}lot 日次目標0.1%',both=b,lot=L,day=.001)
    print('■始める月を変える(36通り中、失格した数と失格までの日数。2025-12まで)');ms=[int(x) for x in np.flatnonzero(newm) if i0<x<iz];I0=U.i0
    for b,nm in((1,'両方向'),(0,'逆行だけ')):
        for L in(.05,.1,.2):
            r=[]
            for x in [I0]+ms: U.i0=x;S=run(both=b,lot=L)[3];r.append((S['失格'],(t[min(S['k'],n-1)]-t[x]).days))
            U.i0=I0;d=[z[1] for z in r if z[0]];print(f'{nm} {L}lot 失格{len(d)}/{len(r)}(日次{sum(z[0]==1 for z in r)} 全体{sum(z[0]==2 for z in r)}) 日数 中央{np.median(d) if d else None} 最短{min(d) if d else None} 最長{max(d) if d else None}')
    print('■指定外の比較: バスケット全体の損切り(資金の%)を足す')
    for b,nm in((1,'両方向'),(0,'逆行だけ')):
        for ct in(.01,.02,.03):
            for L in(.05,.1,.2): acc(f'{nm} 損切り{ct*100:.0f}% {L}lot',both=b,lot=L,cut=ct,flt=0)
    print('■進まない月で取引は減るか(目標・停止なし、月の建てた数。進み具合=月の騰落÷日々の動きの合計)')
    cd_=pd.Series(c,index=t).resample('1D').last().dropna();p=cd_.groupby(cd_.index.to_period('M')).apply(lambda x:abs(x.iloc[-1]-x.iloc[0])/x.diff().abs().sum());p=p[(p.index>='2023-02')&(p.index<='2025-12')];q=p<=p.quantile(1/3);z=p>=p.quantile(2/3)
    for nm,a in {'間隔+向き 両方向':dict(),'間隔+向き 逆行だけ':dict(both=0),'間隔だけ 両方向':dict(cd=0),'間隔だけ 逆行だけ':dict(cd=0,both=0),'向きだけ':dict(gap=0.)}.items():
        T=run(lim=0,day=0,flt=0,**a)[0];N=T.groupby(t[T.i].to_period('M')).size().reindex(p.index,fill_value=0);print(f'  {nm}: 進まない月{N[q].mean():.0f} 進む月{N[z].mean():.0f} 比{N[q].mean()/N[z].mean():.2f}')
if 'b' in sys.argv:
    R=[]
    for tf,g,p,b,at in itertools.product(TF,(2.,5.,10.,20.,40.),(3.,5.,10.,20.),(1,0),(False,)):
        a=dict(tf=tf,gap=g,tp=p,both=b);T,MR,DE,S,_=run(lim=0,day=0,flt=0,**a);r=dict(足=tf,間隔=g,利確=p,両方向=b,計=T.円.sum()/1e4,DD=S['DD']*1e3,完走=0,基準=0,最良=np.nan)
        for L in(.01,.02,.05,.1,.2,.5,1.):
            for f,dy in((.03,.005),(0,0)):
                _,m,_,S,_=run(lot=L,flt=f,day=dy,**a);q=m<0;z=(m>=0)&(m<.01);safe=S['失格']==0
                if safe:
                    r['完走']+=1;r['最良']=np.nanmax([r['最良'],m.mean()*100]);r['基準']+=int(con(q)+con(z)==0 and ((m>=.02).mean()>=.85 or m.mean()>=.02))
        R.append(r)
    R=pd.DataFrame(R);R['比']=R.計/R.DD;R.round(2).to_csv('user_grid_grid.csv',index=False);k=14*len(R);print('値の組',len(R),'×ロット7×目標停止2=',k,'完走',R.完走.sum(),'基準を満たす',R.基準.sum(),'資金無限で3年の計が黒字の組',int((R.計>0).sum()),'完走した中の月平均の最大%',R.最良.max());print(R.sort_values('最良',ascending=False).head(8).round(2).to_string(index=False));print(R.sort_values('比',ascending=False).head(5).round(2).to_string(index=False));print(R.groupby(['両方向','足'])[['計','DD','完走']].median().round(1).to_string())
if 'c' in sys.argv:
    # 別に書いた計算(建玉の一覧を毎分足し合わせる)と、6か月分を照合
    bn,bc,at,_=QB['M15']
    for i1_ in(int(np.searchsorted(u,pd.Timestamp('2023-07-01'))),):
        for b,part in((1,0),(0,0),(0,1)):
            B=C0;pos=[];out=[];lastp={1:0,-1:0};rest=False;d0=C0;wf=0
            for k in range(i0,i1_):
                fl=lambda bid:sum(s*((bid if s>0 else bid+.3)-e)*z*V for s,e,z,_ in pos)
                if newd[k]: d0=B+fl(o[k]);rest=False
                q=bn[k]
                if q>=0 and bc[q]!=0:
                    s=int(bc[q]);e=o[k]+.35 if s>0 else o[k]-.05;own=[x for x in pos if x[0]==s];far=(not own) or (abs(e-lastp[s])>=5 if b else s*(lastp[s]-e)>=5)
                    if far and not no[k] and not rest and -fl(o[k])<3e5: pos.append((s,e,.01,k));lastp[s]=e
                if not pos: continue
                wf=min(wf,fl(l[k]),fl(h[k]))
                for s in(1,-1):
                    while True:
                        own=[x for x in pos if x[0]==s]
                        if not own: break
                        grp=own if not(part and len(own)>1) else [max(own,key=lambda x:s*x[1]),min(own,key=lambda x:s*x[1])]
                        tg=sum(x[1] for x in grp)/len(grp)+s*5
                        if not (h[k]>=tg if s>0 else l[k]+.3<=tg): break
                        for x in grp: pos.remove(x);B+=s*(tg-x[1])*x[2]*V;out.append((x[3],k))
                if not rest and B+fl(c[k])-d0>=5e4:
                    rest=True
                    for x in pos: B+=x[0]*((c[k]-.05 if x[0]>0 else c[k]+.35)-x[1])*x[2]*V;out.append((x[3],k))
                    pos=[]
            B+=sum(x[0]*((c[i1_-1]-.05 if x[0]>0 else c[i1_-1]+.35)-x[1])*x[2]*V for x in pos)
            T,MR,DE,S,_=run(lim=0,both=b,part=part,i1=i1_);print('照合 両方向' if b else '照合 逆行だけ','一部決済' if part else '平均利確','決済',len(out),int((T.理由!=5).sum()),'残高差',round(B-S['残高'],2),'最大含み損差',round(wf-S['最大含み損'],2))
