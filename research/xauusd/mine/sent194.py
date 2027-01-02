"""194巡目の付録: 関門1を越えた組を、A・B だけで日曜の損益込みに読み直す(W222)。封印・伏せた期間は開かない"""
import sys,os,json
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../loop',H,H+'/..']
import numpy as np,loop,gate,engine,sunday192 as s9
if __name__=='__main__':
    loop.setup();A,B,BL=loop.A,loop.B,loop.BL;D={id(A):s9.D[0],id(B):s9.D[1],id(BL):s9.D[1]};s=json.loads(open(loop.LED+'sent.jsonl').readline())
    K=[json.load(open(f"{loop.LED}forms/{i}.json")) for i in s['ids']];wh=lambda v,S:float(v[S.wk].mean()/(v[S.wk].std()+1e-12)*engine.YR);out=[]
    for d,(S,Z) in enumerate(((A,B),(B,A))):
        S.world(0);Z.world(0);bk=dict(members=[(k[d][0],k[d][1],1/len(k[d][0])) for k in K],m=0.);w=gate.position(S,bk);bk['m']=m=engine.BAND*float(np.abs(w*S.N).mean());y=S.net(engine.band(w,S.N,S.st,S.b,m));u=gate.position(Z,bk)
        for nm,T in((('後半',B),('後半 5分遅れ',BL)) if d==0 else (('前半',A),)):
            n=T.net(u);r=[]
            for F in(lambda v,X:v,lambda v,X:s9.fold(v,D[id(X)])):
                sd=[F(S.c,S)[S.wk].std(),F(y,S)[S.wk].std()];c,z=F(T.c,T),F(n,T);r+=[wh(c/sd[0]+.5*z/sd[1],T)-wh(c,T),wh(z,T)]
            out.append(r[0]);print(nm,'足した差',round(r[0],3),'→日曜込み',round(r[2],3),'組だけの年率',round(r[1],2),'→',round(r[3],2),'日曜の分の割合',round(float((n[(D[id(T)]+3)%7==6]).sum()/n.sum()),3))
    print('記録との差',np.round(np.array(out)-np.array(s['g']),4))
