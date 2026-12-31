"""T028 手書きの仮説を、共通の決まりなし(R35)で口座に入れた時の判定と逆算。足ごと・売買ごとに均等。選別はしない。"""
import pickle,pandas as pd,why
U={}
for t in(1,5,15,60):
    ds,D=pickle.load(open(why.S+f'free{t}.pkl','rb'))
    for a,n in(('B','買'),('S','売')): U[f'{t}分足 {n} 均等']=why.norm_(pd.Series(sum(v for k,v in D.items() if k[1]==a),ds))
U={k:v[v.index>='2023-07-01'] for k,v in U.items()}
for k,s in U.items(): b=why.brief(s);print(f"{k} シャープ{b['シャープ']:.2f} マイナス月{b['マイナス月']}/30 隣{b['隣り合う']} 候補{why.gate(s)['候補']}")
why.write('free_port',[why.report(k,U[k]) for k in sorted(U,key=lambda k:-why.sh(U[k]))[:3]],' free.py の仮説を均等に持った口座のうち、シャープの高い3つ。')
