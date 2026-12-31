"""T022 個別の仮説(logics8.py)を1つずつ動かす(R29)。XAU_TF=60。"""
from box7 import *
from logics8 import L8
from feat8 import trades8,feats8
def G8(fake=0,base=None):
    b,G=base or G7();T=np.load(S+'tr8.npy');X=feats8(b.F,T,fake);assert not [k for k in X if k in G],[k for k in X if k in G];return b,{**G,**X}
if __name__=='__main__':
    L2.extend(L3+L4+L5+L6+L7+L8);skel();b,G=G8();R=[run_one(b,G,x,cap=CAP) for x in L8];T,D_=table(b,L8,R);D_.to_pickle(S+'box8h_day.pkl');pickle.dump(R,open(S+'box8h_tr.pkl','wb'));T1,_=table(b,L8,[run_one(b,G,x,delay=1,cap=CAP) for x in L8]);T['1分遅れ計']=T1.計;T.round(2).to_csv('box8_list.csv',index=False)
    pd.set_option('display.width',240);pd.set_option('display.unicode.east_asian_width',True);T['約定率']=T.回数/T.合図;q=T[(T.合図<15)|(T.合図>450)|(T.約定率<.8)];print('先に見る',q[['売買','仮説','合図','回数']].to_string(index=False) if len(q) else 'なし')
    print(T.sort_values('計',ascending=False)[['売買','仮説','合図','回数','y23','y24','y25','計','1分遅れ計','マイナス月','隣り合う','最大下落','勝率','勝pips','負pips','保有h','引け決済']].round(1).to_string(index=False))
    print('本数',len(T),'黒字',(T.計>0).sum(),'3年とも',((T.y23>0)&(T.y24>0)&(T.y25>0)).sum(),'30回未満',(T.回数<30).sum());print(T.groupby('売買')[['y23','y24','y25','計','回数']].sum().round(1).to_string());print(T.groupby(['考え方','売買'])[['y23','y24','y25','計','回数']].sum().round(1).to_string(),T.groupby('考え方').size().to_dict(),'1分遅れ合計',round(T1.計.sum(),1))
