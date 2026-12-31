"""最新の探索(選択に使っていない24か月)を逆算し、why/hunt.md を書き直す(R33)。"""
import why,pickle
O={}
for n in('全部の流れ','既存の当日の流れだけ'): O.update({f'取り出し {n} {r}':s for r,s in pickle.load(open(why.S+f'pick_{n}.pkl','rb')).items()})
O=dict(sorted(O.items(),key=lambda x:-why.sh(x[1]))[:4]);why.write('hunt',[why.report(r,s,start='2024-01') for r,s in O.items()],' pick_hunt.py の判定のうち、シャープの高い4つ。')
