"""T018 1時間足で判断する個別の仮説。1つずつ動かし月ごとの損益で見る(R29)。XAU_TF=60 で実行。"""
import box2
from box3 import *
from logics4 import L4
from feat4 import feats4
def setup():
    b=Box();F=b.F;X=feats4(b.A,F);m=F['m'];day=F['day'];X['at']=lambda hh:pd.Series(np.where(m==hh*60,F['o'],np.nan)).groupby(day).ffill().values
    return b,{**F,**X}
if __name__=='__main__':
    L2.extend(L3+L4);skel();b,G=setup();R=[run_one(b,G,x) for x in L4];T,D_=table(b,L4,R);T.round(2).to_csv('box4_list.csv',index=False);D_.to_pickle(S+'box4_day.pkl');pickle.dump(R,open(S+'box4_tr.pkl','wb'))
    R1=[run_one(b,G,x,delay=1) for x in L4];T1,_=table(b,L4,R1);T['1分遅れ計']=T1.計
    pd.set_option('display.width',240);pd.set_option('display.unicode.east_asian_width',True);print(T.sort_values('計',ascending=False)[['売買','仮説','回数','y23','y24','y25','計','1分遅れ計','マイナス月','隣り合う','最大下落','勝率','勝pips','負pips','保有h','引け決済']].round(1).to_string(index=False))
    print('本数',len(T),'黒字',(T.計>0).sum(),'3年とも',((T.y23>0)&(T.y24>0)&(T.y25>0)).sum(),'30回未満',(T.回数<30).sum(),'隣り合いなし(30回以上)',T[(T.回数>=30)&(T.隣り合う==0)].仮説.tolist());print(T.groupby('売買')[['y23','y24','y25','計','回数']].sum().round(1).to_string());print(T.groupby('考え方').size().to_dict())
