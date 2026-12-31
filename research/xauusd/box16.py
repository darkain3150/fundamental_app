"""T037 logics16.py: 半分降りる・入り直す。XAU_TF=15。mode 0=どちらもしない 1=両方 2=入り直しだけ 3=減らすだけ 4=理由を見ない入り直し(損切りの次の足)。
入り直しは、最初の損切りに当たった時だけ、最大2回、96本以内で、終わりの条件が一度も成り立っていない間。1回ごとに損切り幅を1とする。 --count は損益を見ない。 --cut は先読み検査。"""
from life import *
from logics16 import L16
import why,box
@njit(cache=True)
def simr(o,h,l,c,bar,i0,dy,sig,sd,rd,re_,rs,ex,sgn,dm,nd,no,mode,dl):
    T=[];free=0;n=len(o);D=np.zeros(nd);KK=len(ex)-1;F=.35 if sgn>0 else -.05;X=-.05 if sgn>0 else .35;ask=0. if sgn>0 else .3
    for z in range(len(sig)):
        b=sig[z]
        if b+1>=len(i0): break
        i=i0[b+1]+dl;st=sd[b];tri=0
        if i<free: continue
        while True:
            if i>=n or no[i]: break
            e=o[i]+F;R=sgn*(e-st)+.05
            if not (st==st) or (sgn>0 and st>=o[i]) or (sgn<0 and st<=o[i]+.3): break
            q=1.;k=i;mk=e;x=0.;w=0;got=0.;pend=-1
            while True:
                if k>=n: k=n-1;x=c[k]+X;w=5;break
                if k>i and bar[k]!=bar[k-1]:
                    g=bar[k]-1;a=min(KK,dy[g]-dy[b])
                    if g>b and ex[a,g]: x=o[k]+X;w=2;break
                    if g>b and q==1. and (mode==1 or mode==3) and rd[a,g] and pend<0: pend=k+dl
                if sgn>0 and l[k]<=st: x=(min(o[k],st) if k>i else st)-.05;w=1;break
                if sgn<0 and h[k]+.3>=st: x=(max(o[k]+.3,st) if k>i else st)+.05;w=1;break
                if pend>=0 and k==pend:
                    y=o[k]+X;got=.5*sgn*(y-e)
                    if dm[k]>=0: D[dm[k]]+=.5*sgn*(y-mk)/R
                    q=.5
                if k+1<n and dm[k+1]!=dm[k]:
                    y=c[k]+ask
                    if dm[k]>=0: D[dm[k]]+=q*sgn*(y-mk)/R
                    mk=y
                k+=1
            if dm[k]>=0: D[dm[k]]+=q*sgn*(x-mk)/R
            T.append((b,i,k,got+q*sgn*(x-e),R,w,tri,q));free=k+1
            if w!=1 or mode in (0,3) or tri==2: break
            tri+=1;g=bar[k];end=g+96;i=n
            while g<min(end,len(i0)-1):
                a=min(KK,dy[g]-dy[b])
                if ex[a,g]: break
                if mode==4 or re_[a,g]: i=i0[g+1]+dl;st=rs[a,g];break
                g+=1
            if i<free: break
    return T,D
def prep16(M): M.G['vwn']=np.asarray(M.G['vw'],float).copy();return M
def go(L,x,mode,delay=0):
    M=L.M;f=lambda e:np.asarray(np.broadcast_to(ev(e,M.G),M.n),float).copy();en=np.nan_to_num(f(x[4]))>0;en=en&~(np.nan_to_num(P(en))>0)&M.ok;A=lambda e:np.array([L.e(e,k) for k in range(K+1)])
    T,D=simr(*M.raw[:4],M.raw[4],M.i0,L.dy,np.flatnonzero(en),f(x[5]),A(x[6]),A(x[8]),np.array([np.asarray(np.broadcast_to(ev(x[10],s),M.n),float) for s in L.G]),A(x[11]),1 if x[0]=='B' else -1,M.dm,len(M.ds),M.no,mode,delay);return np.array(T,float).reshape(-1,8),D,int(en.sum())
if __name__=='__main__':
    M=prep16(Free());L=Life(M);R=[go(L,x,1) for x in L16]
    if '--count' in sys.argv:
        for x,(r,_,n) in zip(L16,R):
            
            if not len(r): print(x[0],x[2][:20],'合図',n,'約定なし');continue
            q=r[r[:,6]==0];h=r[:,2]-r[:,1];y=pd.DatetimeIndex(M.b.F['day'])[q[:,0].astype(int)].year.value_counts().sort_index().tolist();print(x[0],x[2][:20],'合図',n,'最初',len(q),y,'入り直し',int((r[:,6]>0).sum()),'半分降りた%',round((r[:,7]<1).mean()*100),'1本で終わる%',round((h<=15).mean()*100),'保有中央h',round(np.median(h)/60,1),'最長日',round(h.max()/1380,1),'5日超',int((h>6900).sum()))
        import importlib
        sk=lambda e:re.sub(r'[-+]?\.?\d+\.?\d*(?![a-z0-9])','#',re.sub(r'\s','',e)).replace('-','').replace('+','');old=set()
        for k in ['']+list(range(2,16)):
            m=importlib.import_module(f'logics{k}')
            for q in dir(m):
                v=getattr(m,q)
                if q[0] in 'LT' and isinstance(v,list): old|={sk(s) for x in v if isinstance(x,tuple) for s in x if isinstance(s,str) and len(s)>12}
        print('本数',len(L16),'既存と同じ形 入口',[x[2] for x in L16 if sk(x[4]) in old],'決済',[x[2] for x in L16 if sk(x[11]) in old],'互いに別',len({sk(x[4]) for x in L16}),len({sk(x[11]) for x in L16}));sys.exit()
    if '--cut' in sys.argv:
        i_=box.Box.__init__
        def cut(s,end=None): i_(s,'2024-06-28 23:59')
        box.Box.__init__=cut;Box.__init__=cut;N=prep16(Free());L_=Life(N);n=len(N.b.A.o);bad=k=0
        for x,(r,_,_) in zip(L16,R):
            q=go(L_,x,1)[0];u=r[r[:,2]<n-3000];v=q[q[:,2]<n-3000];k+=len(u);z=len(u)!=len(v) or not np.allclose(u,v,atol=1e-6);bad+=z
            if z: print('食い違い',x[2],len(u),len(v))
        print('先読み検査 取引',k,'食い違う仮説',bad);sys.exit()
    W=[];U={}
    for x,(r,D,_) in zip(L16,R):
        E={m:go(L,x,m) for m in(0,2,3,4)};E[1]=(r,D,0);E['遅']=go(L,x,1,1);y=pd.Series(D,M.ds).groupby(M.ds.year).sum();w=r[:,3]>0;h=r[:,2]-r[:,1]
        for m,q in E.items():
            U[x[0],m]=U.get((x[0],m),0)+q[1];assert abs((q[0][:,3]/q[0][:,4]).sum()-q[1].sum())<8,(x[2],m)
        W.append((x[0],x[2],len(r),y[2023],y[2024],y[2025],D.sum(),E['遅'][1].sum(),E[0][1].sum(),E[2][1].sum(),E[3][1].sum(),E[4][1].sum(),w.mean()*100,r[w,3].mean()*10,r[~w,3].mean()*10,np.median(h)/60,(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]).mean()*100))
    T=pd.DataFrame(W,columns='売買 仮説 回数 y23 y24 y25 計 遅れ計 どちらもなし 入り直しだけ 減らすだけ 理由なし入り直し 勝率 勝pips 負pips 保有h 日またぎ'.split());T.round(3).to_csv('box16_list.csv',index=False);pickle.dump((M.ds,U),open(S+'box16.pkl','wb'))
    pd.set_option('display.width',260);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[:14];print(T.sort_values('計').round(1).to_string(index=False));print(T.groupby('売買').sum(numeric_only=True).iloc[:,:10].round(1).to_string())
    O={k:why.norm_(pd.Series(d,M.ds)).loc['2023-07-01':] for k,d in U.items()}
    for k,s in O.items(): print(k,why.brief(s),why.gate(s))
    why.write('box16',[why.report(f'半分降りる・入り直す {a}',O[a,1]) for a in 'BS'],' logics16.py を均等に持った口座。')
