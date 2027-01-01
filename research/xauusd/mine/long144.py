"""144巡目: 広げた語彙の組を 2006〜2014年で順位付けし、2015〜2024年で確かめる。決めごとは TICK_RESULTS.md。使い方: long144.py 60000 1"""
import os
p_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'gate127.py');s_=open(p_,encoding='utf-8').read();i_0=s_.index("REL=[0,1,2");exec(compile(s_[:i_0].replace('lex127_tmp','lex144_tmp'),p_,'exec'))
def switch():
    global B,W_,NO,Q_
    Z=np.load(M+'lex_past.npz');L=len(Z['x']);un=lambda a:np.unpackbits(a,axis=1,count=L).astype('u1');t={k:Z[k] for k in Z.files};t['T']=un(t['T']);t['F']=un(t['F']);Q_=un(t.pop('Q')).astype(bool);np.savez(M+'lex144_tmp.npz',**t);B=cells.B=Box(M+'lex144_tmp.npz');B.Q=Q_;W_=np.zeros(L);NO=np.zeros(L,bool);os.remove(M+'lex144_tmp.npz')
def base_(B):
    o=[]
    for sd in(1.,-1.): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(np.where(B.N>0,sd/np.where(B.N>0,B.N,1),0.),B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,g,k);o.append((g-k)[B.wk])
    return np.array(o)
if __name__=='__main__':
    t1=time.time();dbB=B.db[B.wk];A=A[ID];GB=np.array(G[ID],'f4');KB=np.array(K[ID],'f4');bB=base_(B);switch();dbA=B.db[B.wk];nd=int(B.wk.sum());G=share((len(A),nd),'f2');K=share((len(A),nd),'f2');OK=share((len(A),),'u1')
    with ProcessPoolExecutor(4) as P: list(P.map(job,range(0,len(A),SZ)))
    k=np.flatnonzero(OK);GA=np.array(G[k],'f4');KA=np.array(K[k],'f4');GB,KB,A=GB[k],KB[k],A[k];bA=base_(B);np.savez(M+'long144.npz',A=A,GA=GA,KA=KA,GB=GB,KB=KB,dbA=dbA,dbB=dbB,bA=bA,bB=bB);print('両方で回数が足りる組',len(k),'買い・売り',np.bincount(A[:,1]),'有限',np.isfinite(GA).all(),np.isfinite(GB).all(),'秒',round(time.time()-t1),flush=True)
