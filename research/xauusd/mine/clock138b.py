"""138巡目の点検: 残り方がどの長さ・どの時刻から来るか(見た後の分解。候補にしない)"""
import numpy as np,pandas as pd,rb_path
(A0,_),(B0,_)=pd.read_pickle(rb_path.M+'clock138.pkl');cl=list(A0.columns);n0=(A0!=0).sum().values;n1=(B0!=0).sum().values;ok=(n0>=300)&(n1>=300);c=lambda u,v:np.corrcoef(u,v)[0,1];rng=np.random.default_rng(1381)
def run(nm,sel):
    ix=[i for i,x in enumerate(cl) if x[0]%2==0 and ok[i] and sel(x)];G=np.array([cl[i][0]*100+cl[i][2] for i in ix]);Z=[]
    for Y in(A0,B0):
        Y=Y.values[:,ix].copy()
        for q in np.unique(G): Y[:,G==q]-=Y[:,G==q].mean(1,keepdims=True)
        Z.append(Y)
    a,b=Z;v=c(a.mean(0)/a.std(0),b.mean(0)/b.std(0));U=np.array([c((rng.choice([-1.,1.],len(a))@a)/a.std(0),(rng.choice([-1.,1.],len(b))@b)/b.std(0)) for _ in range(1000)]);print(nm,'形',len(ix),'残り方',round(v,3),'95%点',np.percentile(U,95).round(3),'位置%',(U<v).mean()*100)
    return ix,a,b
ix,a,b=run('両方で建つ形だけ',lambda x:True)
for h in(2,6,12,24,46): run(f'長さ{h/2}時間',lambda x:x[2]==h)
run('15:30〜19:00に始まる形を除く',lambda x:not 31<=x[1]<=38);run('さらに1時間の形を除く',lambda x:not 31<=x[1]<=38 and x[2]>2)
s=lambda y:y.mean(0)/y.std(0)*252**.5;m=np.minimum(np.abs(s(a)),np.abs(s(b)))*(np.sign(s(a))==np.sign(s(b)));o=np.argsort(-m)[:14];print([(['買い','同じ長さ','24時間','5日'][cl[ix[i]][0]//2],f'{cl[ix[i]][1]//2:02d}:{cl[ix[i]][1]%2*30:02d}',cl[ix[i]][2]/2,round(s(a)[i],2),round(s(b)[i],2)) for i in o]);print('今の20通りの形での残り方に使った形の向きの一致%',round((np.sign(s(a))==np.sign(s(b))).mean()*100,1))
