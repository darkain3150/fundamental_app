"""The 15 logics one by one, together, and with the judged month hidden."""
import sys;import acc15 as Z;from acc15 import *
sh=int(sys.argv[1]);X,II=K.load(sh);Z.II=II;Z.A={(x[0],x[1]):x[2:] for x in sum([pd.read_pickle(f'{S}/sig{i}.pkl') for i in range(4)],[])};VV=pd.read_pickle(S+'/sig4.pkl');Z.VN=list(VV);Z.VW=[v[1] for v in VV.values()]
RK=.004
def solo(b,ms_):
    r=abc([b],[RK],[.021],show_=False);return r,r[0][[m-1 for m in ms_],-1].mean()
def pick1(keep):
    "go down the ranking of all candidates; each must make 1% a month alone in the account in the months it may see, be unlike those already taken (daily correlation < .3), 3 per family, 2 per permission"
    keep=list(keep);d=np.isin(MON,keep);Y=X[:,d];t=Y.mean(1)/(Y.std(1)+1e-9);out=[];rs=[];C=[];ui=set();fam={};gt={}
    for i in np.argsort(-t)[:20000]:
        n,f,sg,ex,u,_=II[i];lim=6 if f=='B' else 3
        if n in ui or fam.get(f,0)>=lim or (u and gt.get(u,0)>=2) or any(np.corrcoef(Y[i],c)[0,1]>.3 for c in C):continue
        if Y[i].sum()*RK/len(keep)<.008:continue
        b=books([i],sh)[0];r,v=solo(b,keep)
        if v>=.01 and r[2]>.9 and r[1]>-.05:out.append(b);rs.append((r,v));C.append(Y[i]);ui.add(n);fam[f]=fam.get(f,0)+1;gt[u]=gt.get(u,0)+1
        if len(out)==15:break
    return out,rs
F,rs=pick1(range(1,10));print('shift',sh,'found',len(F));T=[]
for b,(r,v) in zip(F,rs):
    k=b.pips[r[7]>0];T.append((b.name,v*100,(r[0][:,-1]>=.01).sum(),(r[0][:,-1]>0).sum(),k[k>0].mean(),k[k<=0].mean(),len(k)/9,(k>0).mean()*100,r[1]*100,r[2]*100,r[3]*100))
T=pd.DataFrame(T,columns='logic mean m>=1 m>0 W L n win day low float'.split())
if sh==0:pd.set_option('display.width',250,'display.max_colwidth',110);print(T.round(1).to_string());T.to_csv('results/final15.csv',index=False)
H=[]
for m in range(1,10):
    G,_=pick1([k for k in range(1,10) if k!=m]);H+=[cut(b,lv.mon[b.q]==m) for b in G]
H=[b for b in H if len(b.q)]
for rk in(.0025,.004):
    for tg in(0.,.043):
        for nm,Q in(('SEEN',F),('HIDDEN',H)):abc(Q,[rk]*len(Q),[.021]*len(Q),target=tg,tag=f'{sh} {nm} r{rk*100:.2f} tg{tg}')
