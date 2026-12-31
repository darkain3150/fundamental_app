"""T031 水準を固定した決済(形B)の合成。60分足4〜9巡目、15分足1〜3巡目、寿命から書いた24本、手書きを足ごとに均等。組み方は結果を見る前に固定。"""
import pickle,pandas as pd,why
S=why.S;d60,A=pickle.load(open(S+'life60.pkl','rb'));_,F=pickle.load(open(S+'life15.pkl','rb'));_,N=pickle.load(open(S+'life11.pkl','rb'))
g=lambda D,f,sd:why.norm_(pd.Series(sum(v for k,v in D.items() if k[0]==f and k[2]==sd),d60));U={}
for sd,n in(('B','買い'),('S','売り')):
    a,b,c=g(A,'B',sd),g(F,'B',sd),why.norm_(pd.Series(N[sd],d60));U[n+' 60分足+寿命']=a+c;U[n+' 3つ']=a+b+c
U['買い+売り 60分足+寿命']=U['買い 60分足+寿命']+U['売り 60分足+寿命'];U={k:why.norm_(v).loc['2023-07-01':] for k,v in U.items()}
for k,s in U.items(): b=why.brief(s);print(k,round(b['シャープ'],2),'マイナス月',b['マイナス月'],'隣',b['隣り合う'],why.gate(s))
why.write('life',[why.report(k,s) for k,s in U.items()],' life_port.py。決済の水準を入った日の値に固定した仮説の合成。')
