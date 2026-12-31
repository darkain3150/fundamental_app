"""T040 logics17.py: 間違いと分かった所で向きを入れ替える。XAU_TF=15。mode 0=入れ替えない 1=理由を見て 2=理由を見ず次の足で必ず。
入れ替えは、最初の建玉が損切りか「崩れた」で終わった時だけ、1回、32本以内。入れ替え後も損切り幅を1とする(大きくしない)。 --count は損益を見ない。 --cut は先読み検査。"""
from life import *
from logics17 import L17
import why,box
@njit(cache=True)
def leg(o,h,l,c,bar,dy,b0,b,i,st,e1,e2,sg,dm,D,KK):
    """b0=最初の合図の足(水準の固定の基準)、b=この建玉の合図の足"""
    n=len(o);F=.35 if sg>0 else -.05;X=-.05 if sg>0 else .35;ask=0. if sg>0 else .3;e=o[i]+F;R=sg*(e-st)+.05;k=i;mk=e;x=0.;w=0
    while True:
        if k>=n: k=n-1;x=c[k]+X;w=5;break
        if k>i and bar[k]!=bar[k-1]:
            g=bar[k]-1;a=min(KK,dy[g]-dy[b0])
            if g>b:
                if e1[a,g]: x=o[k]+X;w=2;break
                if e2[a,g]: x=o[k]+X;w=3;break
        if sg>0 and l[k]<=st: x=(min(o[k],st) if k>i else st)-.05;w=1;break
        if sg<0 and h[k]+.3>=st: x=(max(o[k]+.3,st) if k>i else st)+.05;w=1;break
        if k+1<n and dm[k+1]!=dm[k]:
            y=c[k]+ask
            if dm[k]>=0: D[dm[k]]+=sg*(y-mk)/R
            mk=y
        k+=1
    if dm[k]>=0: D[dm[k]]+=sg*(x-mk)/R
    return k,sg*(x-e),R,w
@njit(cache=True)
def simf(o,h,l,c,bar,i0,dy,sig,sd,e1,e2,fc,sd2,ef,sgn,dm,nd,no,mode,dl):
    T=[];free=0;n=len(o);D=np.zeros(nd);D2=np.zeros(nd);KK=len(e1)-1;nx=np.zeros_like(ef)
    good=lambda st,i,s: st==st and (st<o[i] if s>0 else st>o[i]+.3)
    for z in range(len(sig)):
        b=sig[z]
        if b+1>=len(i0): break
        i=i0[b+1]+dl
        if i<free or i>=n or no[i] or not good(sd[b],i,sgn): continue
        k,p,R,w=leg(o,h,l,c,bar,dy,b,b,i,sd[b],e1,e2,sgn,dm,D,KK);T.append((b,i,k,p,R,w,0));free=k+1
        if mode==0 or w not in (1,3): continue
        g=bar[k]-(1 if w==3 else 0);end=g+32
        while g<min(end,len(i0)-1):
            a=min(KK,dy[g]-dy[b])
            if (mode==2 or fc[a,g]) and not ef[a,g]:
                j=i0[g+1]+dl;st=sd2[a,g]
                if j<n and j>=k and not no[j] and good(st,j,-sgn):
                    k,p,R,w=leg(o,h,l,c,bar,dy,b,g,j,st,ef,nx,-sgn,dm,D2,KK);T.append((g,j,k,p,R,w,1));free=k+1
                break
            g+=1
    return T,D,D2
def prep17(M): M.G['vwn']=np.asarray(M.G['vw'],float).copy();return M
def go(L,x,mode,delay=0):
    M=L.M;f=lambda e:np.asarray(np.broadcast_to(ev(e,M.G),M.n),float).copy();en=np.nan_to_num(f(x[4]))>0;en=en&~(np.nan_to_num(P(en))>0)&M.ok;A=lambda e:np.array([L.e(e,k) for k in range(K+1)])
    T,D,D2=simf(*M.raw[:4],M.raw[4],M.i0,L.dy,np.flatnonzero(en),f(x[5]),A(x[6]),A(x[7]),A(x[8]),np.array([np.asarray(np.broadcast_to(ev(x[10],s),M.n),float) for s in L.G]),A(x[11]),1 if x[0]=='B' else -1,M.dm,len(M.ds),M.no,mode,delay);return np.array(T,float).reshape(-1,7),D,int(en.sum()),D2
if __name__=='__main__':
    M=prep17(Free());L=Life(M);R=[go(L,x,1) for x in L17]
    if '--count' in sys.argv:
        for x,q0 in zip(L17,R):
            r,_,n,_=q0
            if not len(r): print(x[0],x[2][:20],'合図',n,'約定なし');continue
            q=r[r[:,6]==0];s=r[r[:,6]==1];h=q[:,2]-q[:,1];g=s[:,2]-s[:,1];y=pd.DatetimeIndex(M.b.F['day'])[q[:,0].astype(int)].year.value_counts().sort_index().tolist()
            print(x[0],x[2][:18],'合図',n,'約定',len(q),y,'崩れ+損切%',round(np.isin(q[:,5],(1,3)).mean()*100),'入替',len(s),'1本%',round((h<=15).mean()*100),round((g<=15).mean()*100) if len(s) else '-','保有h',round(np.median(h)/60,1),round(np.median(g)/60,1) if len(s) else '-','最長日',round((r[:,2]-r[:,1]).max()/1380,1),'5日超',int(((r[:,2]-r[:,1])>6900).sum()))
        import importlib
        sk=lambda e:re.sub(r'[-+]?\.?\d+\.?\d*(?![a-z0-9])','#',re.sub(r'\s','',e)).replace('-','').replace('+','');old=set()
        for k in ['']+list(range(2,17)):
            m=importlib.import_module(f'logics{k}')
            for q in dir(m):
                v=getattr(m,q)
                if q[0] in 'LT' and isinstance(v,list): old|={sk(s) for x in v if isinstance(x,tuple) for s in x if isinstance(s,str) and len(s)>12}
        print('本数',len(L17),'既存と同じ形 入口',[x[2] for x in L17 if sk(x[4]) in old],'決済',[x[2] for x in L17 if sk(x[6]) in old or sk(x[11]) in old],'互いに別',len({sk(x[4]) for x in L17}),len({sk(x[11]) for x in L17}));sys.exit()
    if '--cut' in sys.argv:
        i_=box.Box.__init__
        def cut(s,end=None): i_(s,'2024-06-28 23:59')
        box.Box.__init__=cut;Box.__init__=cut;N=prep17(Free());L_=Life(N);n=len(N.b.A.o);bad=k=0
        for x,q0 in zip(L17,R):
            r=q0[0];q=go(L_,x,1)[0];u=r[r[:,2]<n-3000];v=q[q[:,2]<n-3000];k+=len(u);z=len(u)!=len(v) or not np.allclose(u,v,atol=1e-6);bad+=z
            if z: print('食い違い',x[2],len(u),len(v))
        print('先読み検査 取引',k,'食い違う仮説',bad);sys.exit()
    W=[];U={}
    for x,q1 in zip(L17,R):
        E={1:q1,0:go(L,x,0),2:go(L,x,2),'遅':go(L,x,1,1)};r=q1[0];t=q1[1]+q1[3];y=pd.Series(t,M.ds).groupby(M.ds.year).sum();s=r[r[:,6]==1];w=r[:,3]>0
        for m,q in E.items():
            U[x[0],m]=U.get((x[0],m),0)+q[1]+q[3];assert abs((q[0][:,3]/q[0][:,4]).sum()-(q[1]+q[3]).sum())<8,(x[2],m)
        U[x[0],'入替分']=U.get((x[0],'入替分'),0)+q1[3]
        W.append((x[0],x[2],len(r),y[2023],y[2024],y[2025],t.sum(),(E['遅'][1]+E['遅'][3]).sum(),E[0][1].sum(),len(s),q1[3].sum(),(E[2][1]+E[2][3]).sum(),w.mean()*100,r[w,3].mean()*10,r[~w,3].mean()*10,np.median(r[:,2]-r[:,1])/60,(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]).mean()*100,(.4/r[:,4]).sum()))
    T=pd.DataFrame(W,columns='最初 仮説 回数 y23 y24 y25 計 遅れ計 入替なし 入替回数 入替分 必ず入替 勝率 勝pips 負pips 保有h 日またぎ 費用R'.split());T.round(3).to_csv('box17_list.csv',index=False)
    for m in (0,1,2,'遅','入替分'): U['両',m]=U['B',m]+U['S',m]
    pickle.dump((M.ds,U),open(S+'box17.pkl','wb'))
    pd.set_option('display.width',260);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[:14];print(T.sort_values('計').round(1).to_string(index=False));print(T.groupby('最初').sum(numeric_only=True).round(1).to_string())
    O={k:why.norm_(pd.Series(d,M.ds)).loc['2023-07-01':] for k,d in U.items()}
    for k,s in O.items(): print(k,why.brief(s),why.gate(s)['候補'])
    why.write('box17',[why.report(f'向きを入れ替える 最初={a}',O[a,1]) for a in ('B','S','両')],' logics17.py を均等に持った口座。')
