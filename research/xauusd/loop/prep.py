"""ループのデータを作る。A=2006〜2014年、B=2015〜2021年(考える役が見る)、C=2023〜2024年(伏せる。gate.py だけが開く)。使い方: prep.py"""
import os,sys,json,hashlib,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../mine',H+'/..']
import rb_path,judge,engine
from score import Box
M=rb_path.M;W=engine.W;os.makedirs(W,exist_ok=True)
def small(p):
    Z=np.load(M+p);t={k:Z[k] for k in Z.files if k!='Q'};L=len(Z['x']);[t.__setitem__(k,np.zeros((1,L),'u1')) for k in('T','F')];np.savez(W+'tmp.npz',**t);b=Box(W+'tmp.npz');os.remove(W+'tmp.npz');return b
def save(name,p,keep,c2,late,drop):
    Z=dict(np.load(M+p));E=np.load(M+'addfx_'+p);Z['T'],Z['F']=np.r_[Z['T'],E['T']],np.r_[Z['F'],E['F'],np.load(M+'addcal_'+p)['F']]   # 部品の追加1(addfx.py)・2(addcal.py)
    L=len(Z['x']);m=np.isin(Z['b'],keep);o={k:Z[k][m] for k in('ms','O','x','N','st','cf','day')};o['b']=Z['b'][m]-min(keep);o['c2']=c2[m]
    if late is not None: o['late']=late[m]
    for k in('T','F','Q'): u=np.unpackbits(Z[k],axis=1,count=L)[:,m];o[k]=np.packbits(u,axis=1);o['n'+k]=np.array([[u[i,o['b']==j].mean() for j in range(len(keep))] for i in range(len(u))])
    np.savez_compressed(W+name,**o);print(name,int(m.sum()),'期間',len(keep))
if __name__=='__main__':
    P5=np.load(M+'past_05.npz');A=np.load(M+'lex_past.npz')['ms'];i=np.searchsorted(P5['ms'],A);assert (P5['ms'][i]==A).all()
    save('A.npz','lex_past.npz',[0,1,2],P5['W'][i],None,0);c=judge.cand2(small('lex_select.npz'));LO=np.load(M+'late.npy').astype(float);save('B.npz','lex_select.npz',[0,1],c,LO,0);save('C.npz','lex_select.npz',[2],c,LO,0)
    engine.lock(True)
