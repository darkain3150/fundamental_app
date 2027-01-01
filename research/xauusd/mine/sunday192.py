"""192巡目の付録: 固定した採点が数えていない UTC の日曜の損益(週明けの窓)の大きさを測る。採点は変えない。見るのは A・B だけ"""
import sys,os
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/..',H+'/../loop']
import numpy as np,json,glob,pickle,rb_path,engine
W=engine.W;S=[engine.Side(W+s+'.npz') for s in'AB'];D=[np.unique(s.day) for s in S];YR=engine.YR
def fold(y,d): z=y.copy();i=np.flatnonzero((d+3)%7==6);i=i[i+1<len(y)];z[i+1]+=z[i];z[i]=0;return z
wh=lambda y,s:float(y[s.wk].mean()/(y[s.wk].std()+1e-12)*YR)
if __name__=='__main__':
    R=pickle.load(open(rb_path.M+'week192.pkl','rb'))
    for i,s in enumerate('AB'):
        g,d=S[i],D[i];assert len(d)==len(R[s,-1]['ヘ'][0]);a=[wh(fold(R[s,-1][k][0],d),g) for k in('ヘ','上')];q=[wh(fold(x[0][0],d),g) for x in R[s,-1]['枠']];print(s,'192巡目 日曜込みの年率 ヘ・上',np.round(a,2),'ヘの位置',round(np.mean(np.array(q)<a[0])*100))
    F=sorted(glob.glob(W+'forms/*.json'),key=lambda p:int(os.path.basename(p)[:-5]));F=[F[i] for i in np.random.default_rng(0).choice(len(F),300,replace=False)];o=[]
    for p in F:
        K=json.load(open(p));v=[]
        for d,(a,b) in enumerate(((0,1),(1,0))):
            fm,sd,m,be=K[d][:4];z=S[b];w=np.zeros(len(z.x))
            for g,x in zip(fm,sd): z.run(g,True);w+=z.w_/x
            y=z.resid(z.net(engine.band(w/len(fm),z.N,z.st,z.b,m)),be);v.append((wh(y,z),wh(fold(y,D[b]),z)))
        o.append(np.mean(v,0))
    L={x['id']:x['r'] for x in map(json.loads,open(W+'ledger.jsonl'))};r=np.array([L[int(os.path.basename(p)[:-5])] for p in F]);o=np.array(o);print('記録の点との最大の差(計算の照合)',abs(o[:,0]-r).max().round(4))
    print('良かった研究から無作為に300件: 今の点と日曜込みの点の相関',round(np.corrcoef(o.T)[0,1],3),'平均',o.mean(0).round(3),'差の絶対値の中央・90%点・最大',np.percentile(abs(o[:,1]-o[:,0]),[50,90,100]).round(3),'上位30の重なり',len(set(np.argsort(-o[:,0])[:30])&set(np.argsort(-o[:,1])[:30])),'日曜込みで0以下',int((o[:,1]<=0).sum()))
