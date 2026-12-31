"""T025 残し方の比較の材料。育てずに無作為に組んだ「入る条件」1つにつき、損切り・決済を8通り。XAU_TF=60。 python sel_gen.py <番号> <入る条件の数>
日ごとの損益をそのまま残す。選ぶ時に使う範囲は sel_an.py が期間ごとに切る。"""
from hunt import *
if __name__=='__main__':
    w,N=int(sys.argv[1]),int(sys.argv[2]);p=Parts();g=np.random.default_rng([25,w]);D=[];I=[];t0=time.time();i=0
    while i<N:
        a,E,_,_,_=make(p,g,[]);q=p.side[a];o,h,l,bar,i0,l1,at=p.a;sg=edge(q['EA'],np.array(E,np.int64),p.b.ok,p.dn,p.n)
        if len(sg)<100: continue
        for v in range(8):
            st=int(g.integers(len(q['ST'])));X=tuple(sorted(set(g.choice(len(q['X']),g.integers(1,4),replace=False).tolist())))
            s,n=play(o,h,l,bar,i0,sg,q['STA'][st],q['TRA'][0],q['XA'][np.array(X,np.int64)].any(0),1 if a=='B' else -1,l1,at,CAP,p.dn,len(p.ds),p.b.nan);D.append(s.astype(np.float16));I.append((w*10**6+i,a=='B',E,st,X,n))
        i+=1
    np.save(S+f'sel_{w}.npy',np.array(D));pickle.dump((p.ds,I),open(S+f'sel_{w}.pkl','wb'));print(w,len(D),round(time.time()-t0),'秒')
