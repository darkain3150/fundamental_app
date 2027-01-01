"""点検: Claude の案の名前が部品に当たるか、合図の回数、向き、案を足しても今までの探し方の結果が変わらないか"""
import numpy as np,json,loop;loop.setup();I=loop.ideas()
for k,(g,c) in I.items(): print(k,c['系統'],c['向き'],[(loop.J['T'][x['t']//2][0],'下' if x['t']%2 else '上',[len(S.spots(x)) for S in(loop.A,loop.B)]) for x in g])
r=np.random.default_rng(0)
for k,(g,c) in I.items(): [loop.child(r,c,x) for x in g for _ in range(300)]     # 子を作れるか(作れないと、ループが5回落ちて止まる。I016 で実際に起きた)
print('子を作れる',len(I));T=[n for n,_ in loop.J['T']];S=loop.A
for n in('前日の高値を抜ける','前日の安値を抜ける','4時間 ゼロラグ平均の向き'):
    i=2*T.index(n)
    for d in(0,1): z=np.flatnonzero(S.T[i+d]&(S.N>0));z=z[z>=8];print(n,'上下'[d],len(z),'直前8節目の動き(N)',round(float(((S.x[z]-S.x[z-8])/S.N[z]).mean()),3))
L=[o for o in loop.jl(loop.W+'ledger.jsonl') if o['how']!='idea' and o['cfg']['試す数']==300][-2:]
for o in L:
    q,_,_=loop.study((o['id'],o['cfg'],o['seed'],o['flip'],()));print('前の記録と一致',o['id'],q['r']==o['r'] or (q['r'],o['r']),q['d']==o['d'])
