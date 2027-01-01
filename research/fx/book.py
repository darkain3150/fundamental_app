"""金の候補2と、FXの考え方を1つの口座にまとめた損益。決めごとは README.md の判定3・4。使い方: book.py"""
import sys,os,numpy as np,fx
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))+'/../xauusd/'+d for d in('loop','mine','')]
YR=fx.YR
def gold(side):
    """候補2の、費用後の日ごとの損益(20日の値幅を1とする単位)。日の並びは fx.Box と同じ"""
    p=fx.W+f'fxd/gold_{side}.npz'
    if os.path.exists(p): return np.load(p)['y']
    import rb_path,judge,engine;M=rb_path.M;Z=np.load(M+('lex_past.npz' if side=='A' else 'lex_select.npz'));L=len(Z['x'])
    if side=='A': P=np.load(M+'past_05.npz');c=P['W'][np.searchsorted(P['ms'],Z['ms'])]
    else:
        from score import Box;t={k:Z[k] for k in Z.files if k!='Q'};[t.__setitem__(k,np.zeros((1,L),'u1')) for k in('T','F')];q=fx.W+'fxd/tmp.npz';np.savez(q,**t);c=judge.cand2(Box(q));os.remove(q)
    N=np.nan_to_num(Z['N']);b=Z['b'];O=Z['O'];cf=Z['cf'];s=np.r_[b[1:]==b[:-1],False];ud,di=np.unique(Z['day'],return_inverse=True);y=np.zeros(len(ud))
    engine.pay(c,N,b,np.where(s,np.r_[O[1:],0]-O,0.),np.where(s,np.r_[cf[1:],0]-cf,0.),di,y);np.savez(p,y=y,day=ud);return y
sr=lambda y:float(y.mean()/(y.std()+1e-15)*YR)
def main():
    R={};NULL=400
    for s in 'AB':
        Z=np.load(fx.W+f'fxd/r1_{s}.npz');wk=Z['wk'];g=gold(s);assert len(g)==len(wk);R[s]=dict(Y=Z['Y'][:,wk],G=Z['G'][:,wk],db=Z['db'][wk],g=g[wk],K=list(Z['K']));print(s,'金の候補2',[round(sr(g[wk&(Z['db']==i)]),2) for i in range(3)],round(sr(g[wk]),2))
    K=R['A']['K'];print('考え方ごとの費用後 前半・後半・候補2との相関');[print(k,[round(sr(R[s]['Y'][i]),2) for s in 'AB'],[round(float(np.corrcoef(R[s]['Y'][i],R[s]['g'])[0,1]),2) for s in 'AB']) for i,k in enumerate(K)]
    rng=np.random.default_rng(7);mx={s:[max(sr((y-y.mean())*f) for y in R[s]['Y']) for f in (rng.choice([-1.,1.],R[s]['Y'].shape[1]) for _ in range(NULL))] for s in 'AB'};print('無作為の世界の最大 95%点',{s:round(float(np.quantile(v,.95)),2) for s,v in mx.items()})
    for nm,pick in(('片側で費用後プラス',lambda y:sr(y)>0),('全部',lambda y:True)):
        D=[]
        for a,b in('AB','BA'):
            I=[i for i in range(len(K)) if pick(R[a]['Y'][i])];sd=[R[a]['Y'][i].std() for i in I];m=lambda s,q='Y':sum(R[s][q][i]/v for i,v in zip(I,sd));e,ea,g=m(b),m(a),R[b]['g'];kg=R[a]['g'].std();d=[sr(g/kg+h*e/ea.std())-sr(g) for h in(.25,.5,1)];D.append(d[1]);print(nm,a+'で選び'+b+'で測る',''.join(K[i] for i in I),'選ぶ側',round(sr(ea),2),'→費用前',round(sr(m(b,'G')),2),'費用後',round(sr(e),2),[round(sr(e[R[b]['db']==j]),2) for j in range(3)],'金との相関',round(float(np.corrcoef(e,g)[0,1]),2),'足した差(重さ0.25・0.5・1)',np.round(d,3))
        print(nm,'重さ0.5の差の平均',round(float(np.mean(D)),3))
if __name__=='__main__': main()
