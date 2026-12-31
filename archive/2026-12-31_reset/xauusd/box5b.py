"""T019 材料から書いた個別の仮説を1つずつ動かす(R29)。XAU_TF=60。"""
import box4
from box4 import *
from logics5 import L5
from feat5 import feats5
if __name__=='__main__':
    L2.extend(L3+L4+L5);skel();b,G=setup();F=b.F;G={**G,**feats5(b.A,F)};rg=F['rng'];G['uws']=lambda k:rm(F['uw']*rg,k,'sum')/rm(rg,k,'sum');G['lws']=lambda k:rm(F['lw']*rg,k,'sum')/rm(rg,k,'sum')
    R=[run_one(b,G,x) for x in L5];T,D_=table(b,L5,R);T.round(2).to_csv('box5_list.csv',index=False);D_.to_pickle(S+'box5h_day.pkl');pickle.dump(R,open(S+'box5h_tr.pkl','wb'))
    T1,_=table(b,L5,[run_one(b,G,x,delay=1) for x in L5]);T['1分遅れ計']=T1.計;pd.set_option('display.width',240);pd.set_option('display.unicode.east_asian_width',True);print(T.sort_values('計',ascending=False)[['売買','仮説','回数','y23','y24','y25','計','1分遅れ計','マイナス月','隣り合う','最大下落','勝率','勝pips','負pips','保有h','引け決済']].round(1).to_string(index=False))
    print('本数',len(T),'黒字',(T.計>0).sum(),'3年とも',((T.y23>0)&(T.y24>0)&(T.y25>0)).sum(),'30回未満',(T.回数<30).sum(),'隣り合いなし(30回以上)',T[(T.回数>=30)&(T.隣り合う==0)].仮説.tolist());print(T.groupby('売買')[['y23','y24','y25','計','回数']].sum().round(1).to_string());print(T.groupby('考え方').size().to_dict(),'1分遅れ合計',round(T1.計.sum(),1))
