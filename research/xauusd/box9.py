"""T023 個別の仮説(logics9.py)を1つずつ動かす(R29)。XAU_TF=60。"""
from box8 import *
from logics9 import L9
from feat9 import feats9
def G9(fake=0,base=None):
    b,G=base or G8();G={**G,'day_':pd.DatetimeIndex(b.F['day']).day.values.astype(float)} if 'day_' not in G else G;X=feats9(b.A,b.F,G,fake);return b,{**G,**X}
def run9(b,G,x,delay=0):
    """指値の仮説は、条件が続く間は毎時置き直して待つ(最初の1時間だけで取り消すと、待つという仮説にならない)。1日1回は同じ。"""
    if not x[5].startswith('L'): return run_one(b,G,x,delay=delay,cap=CAP)
    F=b.F;f=lambda e:np.asarray(ev(e,G),float);en=(np.nan_to_num(f(x[4]))>0)&b.ok;sg=np.flatnonzero(en);r=sim(b.A.o,b.A.h,b.A.l,F['bar'],F['i0']+delay,sg,1,f(x[5][2:]),f(x[6]),f(x[7]) if x[7] else b.nan,np.nan_to_num(f(x[8]))>0,1 if x[0]=='B' else -1,b.last1,F['a'],CAP);r=np.array(r,float).reshape(-1,8)
    d=F['day'][r[:,0].astype(int)];return r[np.r_[True,d[1:]!=d[:-1]]] if len(r) else r,len(np.unique(F['day'][sg]))
if __name__=='__main__':
    L2.extend(L3+L4+L5+L6+L7+L8+L9);skel();b,G=G9();R=[run9(b,G,x) for x in L9];n0=[(x[0]+x[2],r[1]) for x,r in zip(L9,R) if r[1]<15 or r[1]>450];print('合図の数が極端',n0)
    if '--count' in sys.argv: print([(x[0]+x[2][:18],r[1],len(r[0])) for x,r in zip(L9,R) if len(r[0])<.8*r[1]]);sys.exit()
    T,D_=table(b,L9,R);D_.to_pickle(S+'box9h_day.pkl');pickle.dump(R,open(S+'box9h_tr.pkl','wb'));T1,_=table(b,L9,[run9(b,G,x,1) for x in L9]);T['1分遅れ計']=T1.計;T.round(2).to_csv('box9_list.csv',index=False)
    pd.set_option('display.width',240);pd.set_option('display.unicode.east_asian_width',True)
    print(T.sort_values('計',ascending=False)[['売買','仮説','合図','回数','y23','y24','y25','計','1分遅れ計','マイナス月','隣り合う','最大下落','勝率','勝pips','負pips','保有h','引け決済']].round(1).to_string(index=False))
    print('本数',len(T),'黒字',(T.計>0).sum(),'3年とも',((T.y23>0)&(T.y24>0)&(T.y25>0)).sum(),'30回未満',(T.回数<30).sum());print(T.groupby('売買')[['y23','y24','y25','計','回数']].sum().round(1).to_string());print(T.groupby(['考え方','売買'])[['y23','y24','y25','計','回数']].sum().round(1).to_string(),'1分遅れ合計',round(T1.計.sum(),1))
