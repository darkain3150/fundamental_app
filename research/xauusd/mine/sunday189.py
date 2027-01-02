"""193巡目の付録: 189・190巡目の結果を、日曜の損益込みで読み直す(W222)。保存済みの結果だけを使う"""
import pickle,numpy as np,rb_path,sunday192 as s9
G,D=s9.S,s9.D;f=lambda v:[round(float(a),2) for a in v]
te=lambda ys:round(float((lambda v:v.mean()/(v.std()+1e-12)*len(v)**.5)(np.concatenate([y[g.wk] for y,g in zip(ys,G)]))),2)
gain=lambda ys:[round(G[k].gain(ys[k],(G[1-k].c[G[1-k].wk].std(),ys[1-k][G[1-k].wk].std()+1e-12)),2) for k in(0,1)]
if __name__=='__main__':
    for p in('valley189','valley189fx','poc190','poc190fx'):
        R=pickle.load(open(rb_path.M+p+'.pkl','rb'));J=sorted({j for _,j in R});n=0
        for k in R['A',J[0]]:
            x=R['A',J[0]][k];x=x[0] if isinstance(x,tuple) else x
            if not(isinstance(x,np.ndarray) and x.ndim==1 and len(x)==len(D[0])): print(p,k,'読み飛ばし',type(R['A',J[0]][k]).__name__);continue
            y=[sum((lambda v:v[0] if isinstance(v,tuple) else v)(R[s,j][k]) for j in J)/len(J) for s in'AB'];z=[s9.fold(a,d) for a,d in zip(y,D)];a,b=te(y),te(z);w=[g.whole(v) for v,g in zip(z,G)];q=gain(z);n+=1;ok=min(w)>0 and b>=2 and min(q)>=.2
            print(p,k,'÷誤差',a,'→',b,'年率',f(w),'差',q,'★条件を満たす' if ok else '')
