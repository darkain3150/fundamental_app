"""T031 logics11.py(寿命から書いた24本)を life.py の形B(水準を固定)で動かす。形Aは同じ仮説で水準を固定しない場合。XAU_TF=15。 --count は損益を見ない。"""
from life import *
from logics11 import L11
import why
if __name__=='__main__':
    from logics4 import L4;from logics5 import L5;from logics6 import L6;from logics7 import L7;from logics8 import L8;from logics9 import L9;from logics10 import L10
    L2.extend(L3+L4+L5+L6+L7+L8+L9+L10+L11);skel();M=Free();L=Life(M)
    if '--count' in sys.argv:
        for x in L11: r,_=L.one(x,'B');en=np.nan_to_num(M.f(x[4]))>0;print(x[0],x[2][:24],'合図',int((en&~(np.nan_to_num(P(en))>0)&M.ok).sum()),'約定',len(r),'1本で終わる%',round(float((r[:,2]-r[:,1]<=15).mean()*100)) if len(r) else '','終わり方',{int(k):int((r[:,5]==k).sum()) for k in np.unique(r[:,5])} if len(r) else '')
        sys.exit()
    W=[];U={}
    for x in L11:
        r,d=L.one(x,'B');dA=L.one(x,'A')[1];d1=L.one(x,'B',1)[1];y=pd.Series(d,M.ds).groupby(M.ds.year).sum();w=r[:,3]>0;h=r[:,2]-r[:,1];U[x[0]]=U.get(x[0],0)+d;U[x[0],x[2]]=d
        W.append((x[0],x[2],len(r),y[2023],y[2024],y[2025],d.sum(),d1.sum(),d.sum()+(.4/r[:,4]).sum(),dA.sum(),w.mean()*100,r[w,3].mean()*10,r[~w,3].mean()*10,np.median(h),np.percentile(h,95),(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]).mean()*100,(r[:,5]==1).mean()*100))
    T=pd.DataFrame(W,columns='売買 仮説 回数 y23 y24 y25 計 遅れ計 費用0 固定なし 勝率 勝pips 負pips 保有中央 保有95 日またぎ 損切り率'.split());T.round(3).to_csv('box11_list.csv',index=False);pickle.dump((M.ds,U),open(S+'life11.pkl','wb'))
    pd.set_option('display.width',260);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[:14];print(T.sort_values('計').round(1).to_string(index=False));print(T.groupby('売買')[['回数','y23','y24','y25','計','遅れ計','費用0','固定なし']].sum().round(1).to_string())
    O={f'寿命から書いた仮説 {a}':why.norm_(pd.Series(U[a],M.ds)).loc['2023-07-01':] for a in 'BS'}
    for k,s in O.items(): print(k,why.brief(s),why.gate(s))
    why.write('box11',[why.report(k,s) for k,s in O.items()],' logics11.py を均等に持った口座。')
