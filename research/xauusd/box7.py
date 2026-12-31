"""T021 個別の仮説(logics7.py)を1つずつ動かす(R29)。XAU_TF=60。"""
import box6b
from box6b import *
from logics7 import L7
from feat7 import feats7
CAP=10.   # 日足の形は損切りの位置が遠いので、上限を4ATRから10ATRへ(損益はR=損切り幅で割る)
def G7(fake=0):
    b,G=G6();return b,{**G,**feats7(b.A,b.F,G,fake)}
if __name__=='__main__':
    L2.extend(L3+L4+L5+L6+L7);skel();b,G=G7();T4,_=table(b,L7,[run_one(b,G,x) for x in L7]);R=[run_one(b,G,x,cap=CAP) for x in L7];T,D_=table(b,L7,R);D_.to_pickle(S+'box7h_day.pkl');pickle.dump(R,open(S+'box7h_tr.pkl','wb'));T1,_=table(b,L7,[run_one(b,G,x,delay=1,cap=CAP) for x in L7]);T['上限4の計'],T['上限4の回数']=T4.計,T4.回数;T['1分遅れ計']=T1.計;T.round(2).to_csv('box7_list.csv',index=False)
    pd.set_option('display.width',240);pd.set_option('display.unicode.east_asian_width',True);print(T.sort_values('計',ascending=False)[['売買','仮説','合図','回数','y23','y24','y25','計','上限4の計','上限4の回数','1分遅れ計','マイナス月','隣り合う','最大下落','勝率','勝pips','負pips','保有h','引け決済']].round(1).to_string(index=False))
    print('本数',len(T),'黒字',(T.計>0).sum(),'3年とも',((T.y23>0)&(T.y24>0)&(T.y25>0)).sum(),'30回未満',(T.回数<30).sum(),'隣り合いなし(30回以上)',T[(T.回数>=30)&(T.隣り合う==0)].仮説.tolist());print(T.groupby('売買')[['y23','y24','y25','計','回数']].sum().round(1).to_string());print(T.groupby(['考え方','売買'])[['y23','y24','y25','計','回数']].sum().round(1).to_string(),T.groupby('考え方').size().to_dict(),'1分遅れ合計',round(T1.計.sum(),1))
