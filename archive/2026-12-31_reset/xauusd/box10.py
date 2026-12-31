"""T029 logics10.py(1分足用)を、共通の制限なし(R35)で動かす。XAU_TF=1。 --count は損益を見ず合図と約定だけ。"""
from free import *
from logics10 import L10
import why
if __name__=='__main__':
    from logics4 import L4;from logics5 import L5;from logics6 import L6;from logics7 import L7;from logics8 import L8;from logics9 import L9
    L2.extend(L3+L4+L5+L6+L7+L8+L9+L10);skel();M=Free();R=[M.one(x) for x in L10]
    if '--count' in sys.argv:
        for x,(r,_,n) in zip(L10,R): print(x[0],x[2][:22],'合図',n,'約定',len(r))
        sys.exit()
    rows=[];U={'買':0,'売':0}
    for x,(r,d,n) in zip(L10,R):
        d1=M.one(x,1)[1];s=pd.Series(d,M.ds);y=s.groupby(s.index.year).sum();mo=s.groupby(s.index.to_period('M')).sum()<0;w=r[:,3]>0;U['買' if x[0]=='B' else '売']+=d;dd=M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]
        rows.append((x[0],x[2],n,len(r),y[2023],y[2024],y[2025],s.sum(),d1.sum(),(s.sum()+(.4/r[:,4]).sum()),int(mo.sum()),w.mean()*100,r[w,3].mean()*10,r[~w,3].mean()*10,np.median(r[:,2]-r[:,1]),dd.mean()*100,(.4/r[:,4]).mean()))
    T=pd.DataFrame(rows,columns='売買 仮説 合図 回数 y23 y24 y25 計 遅れ計 費用0 マイナス月 勝率 勝pips 負pips 保有分 日またぎ 費用R'.split());T.round(3).to_csv('box10_list.csv',index=False);pickle.dump((M.ds,{(10,x[0],x[2]):d for x,(_,d,_) in zip(L10,R)}),open(S+'free10.pkl','wb'))
    pd.set_option('display.width',250);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[:16];print(T.sort_values('計',ascending=False).round(2).to_string(index=False));print(T.groupby('売買')[['回数','y23','y24','y25','計','遅れ計','費用0']].sum().round(1).to_string())
    O={f'1分足用の仮説 {a}':why.norm_(pd.Series(v,M.ds)).loc['2023-07-01':] for a,v in U.items()}
    for k,s in O.items(): print(k,why.brief(s),why.gate(s))
    why.write('box10',[why.report(k,s) for k,s in O.items()],' logics10.py を均等に持った口座。')
