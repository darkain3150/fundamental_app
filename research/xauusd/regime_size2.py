"""T052の2: 後から見つけた逆向き(材料・ドル・合計点がそろうほど薄く)と、厚さの幅・目標到達後の半分との重ね合わせ。後から選んだ形なので候補にしない。"""
from regime_size import *
X=states();H2=mk('.5 if B>=m0*1.02 else 1.');RR=np.arange(.006,.0201,.0005)
def okk(F,T,u):
    U=T.copy();U['R']=T.R/u;o=[]
    for r in RR:
        d=jd(F,U,r)
        if not d['失格'] and d['マイナス連続']==0 and d['小月連続']==0 and (d['月平均']>=2 or d['達成']>=85) and d['落込']<=7 and d['日次']<=3.5: o.append(round(float(r)*100,2))
    return o
for nm,R in(('T046',lambda **a:user_h4.run(**a)[0]),('T047',lambda **a:DC.run('2R',side='買い',**a)[0])):
    Z=[R(off=k) for k in range(4)];T=Z[0];print(nm,'一定 区切り0〜3h 安定',[round(norm(z,np.ones(len(z)))[0],3) for z in Z],'マイナス月',[norm(z,np.ones(len(z)))[1] for z in Z])
    for k in('材料: 長中短の合計が買い寄り','ドル: 50日平均より安い','合計点(7つの平均)'):
        for hi,lo in((1.25,.75),(1.5,.5)):
            a=[norm(z,mult(X[k],z,lo,hi)) for z in Z];ns=np.array([norm(T,mult(X[k],T,lo,hi,sh))[0] for sh in range(20,741,20)])
            print(' 逆',k,f'{lo}/{hi} 安定',[round(x[0],3) for x in a],'マイナス月',[x[1] for x in a],'連続',[x[2] for x in a],'ずらし37中 実際以上',int((ns>=a[0][0]).sum()),'| 基準内',okk(ONE,T,mult(X[k],T,lo,hi)))
    for k in X: print(' 正の向き(1.25/0.75)',k,'安定',round(norm(T,mult(X[k],T,1.25,.75))[0],3),'到達後半分と重ねた基準内',okk(H2,T,mult(X[k],T,1.25,.75)))
    print(' 到達後半分だけ',okk(H2,T,np.ones(len(T))))
