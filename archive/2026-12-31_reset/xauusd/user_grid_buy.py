"""T048 買いのグリッドだけ(原文は売り買い両方なので指定外)。引数=足。値の表と、主の値の口座・始める月の違い・逆算"""
from user_grid import *
import user_grid as U,itertools
if sys.argv[1]=='main':
    for b,nm in((1,'両方向'),(0,'逆行だけ')):
        for L in(.01,.02,.05,.1): acc(f'買いだけ {nm} {L}lot 主',both=b,lot=L,side=1);acc(f'買いだけ {nm} {L}lot 目標・停止なし',both=b,lot=L,side=1,day=0,flt=0)
    I0=U.i0;ms=[I0]+[int(x) for x in np.flatnonzero(newm) if i0<x<iz]
    for b in(1,0):
        for L in(.01,.02,.05):
            U.i0=I0;r=[]
            for x in ms: U.i0=x;r.append(run(both=b,lot=L,side=1)[3]['失格'])
            print('買いだけ 始める月','両方向' if b else '逆行だけ',L,'失格',sum(x>0 for x in r),'/',len(r))
    U.i0=I0
    for b,nm in((1,'両方向'),(0,'逆行だけ')):
        T,MR,DE,S,_=run(both=b);print('主 0.01lot',nm,'1日の最後ではなく建玉ごとの日またぎ%',round((u[T.i].normalize()!=u[T.k].normalize()).mean()*100),'理由別の円(万)',(T.groupby(['側','理由']).円.sum()/1e4).round(1).to_dict())
    L=[]
    for b,nm in((1,'両方向'),(0,'逆行だけ')):
        T,MR,DE,S,_=run(both=b,lim=0);D=np.zeros(ND);np.add.at(D,dm[T.k.values],T.円.values);L.append(why.report(f'陽線買い・陰線売りのグリッド 主 {nm}(決済した日に計上、資金無限)',why.norm_(pd.Series(D,DS))))
    why.write('user_grid',L,' user_grid.py。含み損は入らないので、失格の判定は USER_GRID_RESULTS.md の1分単位の口座を見る。')
else:
    N=ok=sv=0;bm=[]
    for g,p,b,L,(f,dy) in itertools.product((2.,5.,10.,20.,40.),(3.,5.,10.,20.),(1,0),(.01,.02,.05,.1,.2,.5),((.03,.005),(0,0))):
        _,m,_,S,_=run(sys.argv[1],gap=g,tp=p,both=b,lot=L,flt=f,day=dy,side=1);N+=1
        if S['失格']==0:
            sv+=1;q=m<0;z=(m>=0)&(m<.01);k=con(q)+con(z)==0 and ((m>=.02).mean()>=.85 or m.mean()>=.02);ok+=k;bm.append((round(m.mean()*100,2),g,p,b,L,f,int((m>=.02).sum()),int(q.sum()),con(q),con(z),round(S['日次']*100,1),round((S['最低']/C0-1)*100,1),round(S['最大含み損']/1e4)))
    print(sys.argv[1],'買いだけ 組',N,'完走',sv,'基準',ok,'月平均の上位(平均%,間隔,利確,両方向,lot,停止,達成,マイナス,連続,0.x連続,日次%,最低%,含み損万)',sorted(bm)[::-1][:4])
