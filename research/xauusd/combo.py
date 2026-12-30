"""R14適用後の A・B と、E5 を加えた組み合わせ(2023〜2025年)。E5 は port の空き枠 C2 を使う。"""
from port import *
from newsig import gen
from events import events,blocked
from crit import *
A=Data('2025-12-31 23:59');E=events();e=signals(A);e=e[e.s!='C2'];x=pd.DataFrame(gen(A)['E5'],columns=['ei','d','sl','tp','tr','xi']).drop(columns='tp');x['s']='C2'
e=pd.concat([e,x]).sort_values('ei',kind='stable').reset_index(drop=True);e=e[~blocked(A.t[e.ei],E)].reset_index(drop=True)
X=dict(A=((1,1,1,0,0),(1,1,1,1,1)),B=((1,1,1,.5,0),(1,2,1,1,1)));X['A+E5']=((1,1,1,0,2),(1,1,1,1,1));X['B+E5']=((1,1,1,.5,2),(1,2,1,1,1));X['E5のみ']=((0,0,0,0,2),(1,1,1,1,1))
N=0
for nm,(mix,mp) in X.items():
    for lk in(0.,.021):
        for sc in(.004,.005,.0075,.01):
            r=go(A,e,[sc*v for v in mix],maxpos=mp,dlim=.03,tlim=.065,lock=lk);N+=1
            print(f"{nm:5s} 停止{lk*100:.1f} {sc*100:.2f}% | {txt(r['m'])} | DD{r['mdd']*100:.1f} 最低{r['mintot']*100:.1f} 内部停止{r['nhalt']} 失格{r['ndis']}")
print('組み合わせ数',N);print('E5 のスワップ感度(A+E5 0.5%)')
for sw in(0,.25,.5,1.): r=go(A,e,[.005*v for v in X['A+E5'][0]],dlim=.03,tlim=.065,swap=sw);t=r['T'];print(f"  -{sw}$/oz/日: {txt(r['m'])} E5損益 {int(t.pnl[t.s==4].sum()-0)}円(スワップ控除前)")
s0=signals(A);p=dict(risk=(.004,.004,.004,.002,0),maxpos=(1,2,1,1,1),lock=.021,dlim=.03,tlim=.065)
a=go(A,s0,**p);b=go(A,s0[~blocked(A.t[s0.ei],E)],**p);print('候補B 指標停止なし/あり 月別%とリセット');q=pd.DataFrame(dict(なし=a['m']*100,あり=b['m']*100)).round(2);print(q.T.to_string());
for n,r in(('なし',a),('あり',b)): i=int(np.argmin(r['w'][1:]))+1;print(n,'リセット',r['resets'],'出金',int(r['wd']),'最低時刻',A.t[i])
