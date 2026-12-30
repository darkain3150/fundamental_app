"""Round 3: wide pool of unrelated concepts, greedy search for complementary books, judged (a) in sample, (b) month hidden from the whole selection, (c) same search on coin-flip books."""
import sys;from pool import *
def bigpool():
    B=pool()[:2]
    for n in HY['fundamental']:
        s=vs(n)
        if (np.nan_to_num(s).std(1)>1e-12).mean()>.1:B.append(vb('V:'+n,s,stop=1.,trail=2.,mx=2176))
    b=Bars(240);fam={}
    for nm,(f,fn,t) in REG.items():
        if 'c' in t or not set(t)<=set('abc'):fam[f]=fam.get(f,0)+pd.DataFrame(np.sign(np.nan_to_num(np.asarray(fn(b),float)))).ewm(halflife=6).mean().to_numpy()
    for f,s in fam.items():
        for sg_,nm in((1,'follow'),(-1,'fade')):
            Q,P,D=[],[],[]
            for m in(125,600):
                q=at_clock(m)
                for x in q:
                    i=np.searchsorted(b.e,x-1,side='right')-1
                    if i<30:continue
                    o=np.argsort(-np.abs(s[i])+99*(costA>.12))[:3];Q+=[x]*3;P+=list(o);D+=list((sg_*np.sign(s[i][o])).astype(int))
            B.append(Book(f'T:{f} {nm}',Q,P,D,stop=.7,trail=1.5,mx=816))
    for L,nm in((24,'2h'),(48,'4h'),(96,'8h'),(272,'1d')):
        for m,cn in((125,'Asia'),(600,'London'),(960,'NY'),(1260,'late NY')):
            for sg_,w in((1,'follow'),(-1,'fade')):q=at_clock(m);B.append(Book(f'C:{cn} {nm} {w}',*pick(sg_*ret8(q,L),q),stop=.7,trail=1.5,mx=816))
    return B
def coins(n,seed):
    "books with the clock, size and exits of real ones but random pairs and sides that persist like a slow view"
    r=np.random.default_rng(seed);B=[]
    for k in range(n):
        s=pd.DataFrame(r.normal(size=(c.nD,8))).ewm(halflife=r.choice([1,3,8])).mean().to_numpy();B.append(vb(f'coin{k}',s,m=int(r.choice([125,600,960,1260])),stop=r.choice([.7,1.]),trail=r.choice([1.5,2.]),mx=int(r.choice([816,2176]))))
    return B
RS=[(a,b_) for a,b_ in ROLL]
def util(x):r=x[:,0];return (r>=.0399).mean()+4*np.clip(r,-.07,.043).mean()
def greedy(B,starts,k=6,rk=.007,cand=None):
    sel=[];best=-9
    for _ in range(k):
        r=[(util(play(merge([B[j] for j in sel]+[B[i]],[rk]*(len(sel)+1)),target=.043,starts=starts)),i) for i in (cand if cand is not None else range(len(B))) if i not in sel]
        u,i=max(r)
        if u<=best+.004:break
        best=u;sel.append(i)
    return sel,best
def exper(B,tag):
    pre=lambda st:[i for _,i in sorted([(-util(play(merge([b],[.007]),target=.043,starts=st)),i) for i,b in enumerate(B)])[:35]]
    sel,u=greedy(B,RS,cand=pre(RS));T=merge([B[i] for i in sel],[.007]*len(sel));m=play(T,target=.043);r=play(T,target=.043,starts=RS);o=[]
    for k in range(9):
        a,z=MB[k],MB[k+1];st=[x for x in RS if x[1]<=a or x[0]>=z];s2,_=greedy(B,st,cand=pre(st));o.append(play(merge([B[i] for i in s2],[.007]*len(s2)),target=.043,starts=[(a,z)])[0,0])
    o=np.array(o);print(tag,'IN-SAMPLE',np.round(m[:,0]*100,1),'>=4:',(m[:,0]>=.0399).sum(),'any start %.0f%%'%((r[:,0]>=.0399).mean()*100),'| HIDDEN MONTH',np.round(o*100,1),'>=4:',(o>=.0399).sum(),'mean %.2f'%(o.mean()*100),[B[i].name for i in sel] if 'coin' not in tag else len(sel),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='real':B=bigpool();print('books',len(B));t=table(B);print(t.head(25).round(2).to_string(index=False));exper(B,'real')
    else:
        for s in map(int,sys.argv[2:]):exper(coins(125,s),f'coin{s}')
