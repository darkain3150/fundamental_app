"""T036 logics15.py: 含み益の時だけ建玉を足す形。XAU_TF=15。mode 0=足さない 1=仮説の理由で足す 2=1R伸びるたびに足す(比較用)。 --count は損益を見ない。 --cut は先読み検査。
足す決まり: 直前の建玉の入り値より有利な時だけ、最大3回。新しい損切りで全部切られても合計の損失は1R以内(超える分は量を減らし、最初の2割未満なら足さない)。足すのも新規なのでR14の停止中は建てない。"""
from life import *
from logics15 import L15
import why,box
@njit(cache=True)
def simp(o,h,l,c,bar,i0,dy,sig,sd,add,nsl,ex,sgn,dm,nd,no,mode,dl):
    T=[];free=0;n=len(o);D=np.zeros(nd);KK=len(ex)-1;q=np.zeros(4);p=np.zeros(4);F=.35 if sgn>0 else -.05;X=-.05 if sgn>0 else .35;ask=0. if sgn>0 else .3
    for z in range(len(sig)):
        b=sig[z]
        if b+1>=len(i0): break
        i=i0[b+1]+dl
        if i<free or i>=n: continue
        st=sd[b];e=o[i]+F;R=sgn*(e-st)+.05
        if not (st==st) or (sgn>0 and st>=o[i]) or (sgn<0 and st<=o[i]+.3): continue
        s0=st;m=1;q[0]=1.;p[0]=e;k=i;mk=e;x=0.;w=0;pend=-1;wq=1.;big=0.;tot=0.;ns=np.nan
        while True:
            if k>=n: k=n-1;x=c[k]+X;w=5;break
            if k>i and bar[k]!=bar[k-1]:
                g=bar[k]-1;a=min(KK,dy[g]-dy[b])
                if g>b and ex[a,g]: x=o[k]+X;w=2;break
                if g>b and mode>0 and m<4 and pend<0:
                    f=sgn*(c[k-1]+ask-p[m-1])
                    if mode==1 and add[a,g] and f>0: pend=k+dl;ns=nsl[a,g]
                    if mode==2 and f>=R: pend=k+dl;ns=p[m-1]
            if pend>=0 and k>=pend:
                pend=-1;e2=o[k]+F;v=st
                if ns==ns and sgn*(ns-st)>0: v=ns
                d2=sgn*(e2-v)+.05
                if not no[k] and sgn*(e2-p[m-1])>0 and sgn*(o[k]+ask-v)>0:
                    lk=0.
                    for j in range(m): lk+=q[j]*(sgn*(v-p[j])-.05)
                    y=min(1.,(R+lk)/d2)
                    if y>=.2:
                        old=wq;q[m]=y;p[m]=e2;m+=1;wq+=y;mk=(mk*old+e2*y)/wq;st=v
            if sgn>0 and l[k]<=st: x=(min(o[k],st) if k>i else st)-.05;w=1 if st==s0 else 4;break
            if sgn<0 and h[k]+.3>=st: x=(max(o[k]+.3,st) if k>i else st)+.05;w=1 if st==s0 else 4;break
            if k+1<n and dm[k+1]!=dm[k]:
                y=c[k]+ask
                if dm[k]>=0: D[dm[k]]+=sgn*(y-mk)*wq/R
                mk=y
            k+=1
        if dm[k]>=0: D[dm[k]]+=sgn*(x-mk)*wq/R
        for j in range(m): tot+=q[j]*sgn*(x-p[j])
        T.append((b,i,k,tot,R,w,m-1,wq));free=k+1
    return T,D
def prep15(M): M.G['vwn']=np.asarray(M.G['vw'],float).copy();return M
def go(L,x,mode,delay=0):
    M=L.M;f=lambda e:np.asarray(np.broadcast_to(ev(e,M.G),M.n),float).copy();en=np.nan_to_num(f(x[4]))>0;en=en&~(np.nan_to_num(P(en))>0)&M.ok;V=lambda e:np.array([np.asarray(np.broadcast_to(ev(e,s),M.n),float) for s in L.G])
    ad=np.array([L.e(x[6],k) for k in range(K+1)]);ex=np.array([L.e(x[9],k) for k in range(K+1)])
    T,D=simp(*M.raw,M.i0,L.dy,np.flatnonzero(en),f(x[5]),ad,V(x[8]),ex,1 if x[0]=='B' else -1,M.dm,len(M.ds),M.no,mode,delay);return np.array(T,float).reshape(-1,8),D,int(en.sum())
if __name__=='__main__':
    M=prep15(Free());L=Life(M);R=[go(L,x,1) for x in L15]
    if '--count' in sys.argv:
        for x,(r,_,n) in zip(L15,R):
            y=pd.DatetimeIndex(M.b.F['day'])[r[:,0].astype(int)].year.value_counts().sort_index().tolist();print(x[0],x[2][:22],'合図',n,'約定',len(r),y,'足した取引%',round((r[:,6]>0).mean()*100),'平均の足した回数',round(r[:,6].mean(),2),'1本で終わる%',round((r[:,2]-r[:,1]<=15).mean()*100),'保有中央h',round(np.median(r[:,2]-r[:,1])/60,1),'最長日',round((r[:,2]-r[:,1]).max()/1380,1),'5日超',int((r[:,2]-r[:,1]>6900).sum()))
        sys.exit()
    if '--cut' in sys.argv:
        i_=box.Box.__init__
        def cut(s,end=None): i_(s,'2024-06-28 23:59')
        box.Box.__init__=cut;Box.__init__=cut;N=prep15(Free());L_=Life(N);n=len(N.b.A.o);bad=k=0
        for x,(r,_,_) in zip(L15,R):
            q=go(L_,x,1)[0];u=r[r[:,2]<n-3000];v=q[q[:,2]<n-3000];k+=len(u);z=len(u)!=len(v) or not np.allclose(u,v,atol=1e-6);bad+=z
            if z: print('食い違い',x[2],len(u),len(v))
        print('先読み検査 取引',k,'食い違う仮説',bad);sys.exit()
    W=[];U={(a,m):0 for a in 'BS' for m in(0,1,2,'遅')};PT={}
    for x,(r,D,_) in zip(L15,R):
        r0,D0,_=go(L,x,0);r2,D2,_=go(L,x,2);d1=go(L,x,1,1)[1];y=pd.Series(D,M.ds).groupby(M.ds.year).sum();w=r[:,3]>0;PT[x[0],x[2]]=(D0,D,D2)
        for m,d in((0,D0),(1,D),(2,D2),('遅',d1)): U[x[0],m]=U[x[0],m]+d
        assert (r[r[:,5]==1][:,3]/r[r[:,5]==1][:,4]).max()<0
        W.append((x[0],x[2],len(r),y[2023],y[2024],y[2025],D.sum(),d1.sum(),D0.sum(),D2.sum(),(r[:,6]>0).mean()*100,w.mean()*100,r[w,3].mean()*10,r[~w,3].mean()*10,(r[:,3]/r[:,4]).min(),np.median(r[:,2]-r[:,1])/60,(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]).mean()*100))
    T=pd.DataFrame(W,columns='売買 仮説 回数 y23 y24 y25 計 遅れ計 足さない 1Rで足す 足した% 勝率 勝pips 負pips 最悪R 保有h 日またぎ'.split());T.round(3).to_csv('box15_list.csv',index=False);pickle.dump((M.ds,PT),open(S+'box15.pkl','wb'))
    pd.set_option('display.width',260);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[:14];print(T.sort_values('計').round(1).to_string(index=False));print(T.groupby('売買')[['回数','y23','y24','y25','計','遅れ計','足さない','1Rで足す']].sum().round(1).to_string())
    O={}
    for (a,m),d in U.items(): s=why.norm_(pd.Series(d,M.ds)).loc['2023-07-01':];O[a,m]=s;print(a,m,why.brief(s),why.gate(s))
    why.write('box15',[why.report(f'含み益で足す形 {a}',O[a,1]) for a in 'BS'],' logics15.py を均等に持った口座。')
