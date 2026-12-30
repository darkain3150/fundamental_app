"""Round 5: aim straight at the minimum line (every month >=4%, no breach) with the same search on real concepts and on coin-flip books. A pass only counts if coins cannot do it."""
import sys;from r3 import *
MS=list(zip(MB[:-1],MB[1:]))
def score(T):
    m=play(T,target=.043,starts=MS)[:,0];r=play(T,target=.043,starts=RS)[:,0];return (m>=.0399).sum()+3*(r>=.0399).mean()+10*np.clip(m,-.07,.043).mean(),(m>=.0399).sum(),(r>=.0399).mean(),m
def hunt(B,tag,names=False):
    rk=(.004,.007,.0105);c1=sorted([(-score(merge([b],[.007]))[0],i) for i,b in enumerate(B) if len(b.q)>30])[:28];sel=[];best=(-9,)
    for _ in range(5):
        z=max(((score(merge([B[j] for j,_ in sel]+[B[i]],[w for _,w in sel]+[w])),i,w) for _,i in c1 for w in rk if i not in [j for j,_ in sel]),key=lambda x:x[0][0])
        if z[0][0]<=best[0]+.01:break
        best=z[0];sel.append((z[1],z[2]))
    print(f'{tag:7s} months>=4: {best[1]}  any start {best[2]*100:.0f}%',np.round(best[3]*100,1),[(B[i].name,w) for i,w in sel] if names else len(sel),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='real':
        import r4;hunt(bigpool()+r4.B,'real',True)
    else:
        for s in map(int,sys.argv[2:]):hunt(coins(150,s),f'coin{s}')
