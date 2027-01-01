"""115巡目の逆算: どの部品で負けるか。無作為に選んだ組の、上げ下げの分を引いた損益を、費用の前と後に分ける。選ぶためには使わない"""
import json,numpy as np,pandas as pd,rb_path,cells,lexrun as m
from concurrent.futures import ProcessPoolExecutor
from score import Box
def f(q):
    r=m.one(q,m.B.dO);d=m.DD;g,k=r;sd=[g[x].std() for x in d];a=252**.5;return [g[x].mean()/s*a for x,s in zip(d,sd)]+[k[x].mean()/s*a for x,s in zip(d,sd)]
if __name__=='__main__':
    M=rb_path.M;B=m.B=cells.B=Box(M+'lex_tmp.npz');L=len(B.x);B.Q=np.unpackbits(np.load(M+'lex_select.npz')['Q'],axis=1,count=L).astype(bool);m.NQ=len(B.Q)//2;m.NO=np.zeros(L,bool);m.W_=np.zeros(L);q=np.load(M+'lex_eff.npz')['q'];i=np.random.default_rng(3).choice(len(q),30000,False);q=q[i];db=B.db[B.wk];m.DD=[np.flatnonzero(db==p) for p in range(3)];J=json.load(open(rb_path.HERE+'/lex_parts.json'))
    with ProcessPoolExecutor(3) as P: R=np.array(list(P.map(f,q,chunksize=200)))
    en=J['Q']+[x[0] for x in m.PX];D=pd.DataFrame(R,columns=['前1','前2','前3','費1','費2','費3']);D['終わり方']=[en[e] for e in q[:,3]];D['種類']=[J['T'][t//2][1] for t in q[:,0]];D['足']=[(lambda w:w if w in('30分','2時間','4時間','1日') else 'その他')(J['T'][t//2][0].split(' ')[0]) for t in q[:,0]];D['向き']=np.where(q[:,1]==1,'売り','買い');D['出来事の側']=np.where((q[:,0]%2)==q[:,1],'同じ向き','逆向き');pd.set_option('display.width',200,'display.max_rows',200,'display.unicode.east_asian_width',True);num=list(D.columns[:6])
    print('全体',D[num].mean().round(3).to_dict())
    for c in('足','種類','終わり方','出来事の側','向き'): a=D.groupby(c)[num].mean();a['数']=D.groupby(c).size();a['前の平均']=a[num[:3]].mean(axis=1);a['費の平均']=a[num[3:]].mean(axis=1);print(a.sort_values('費の平均').round(2).to_string())
