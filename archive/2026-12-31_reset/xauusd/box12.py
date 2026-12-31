"""T032 logics12.py を、発注時のTP・SL固定で動かす。XAU_TF=15。 --count は損益を見ない。 --cut は先読み検査(2024-06-28で切ったデータと比べる)。"""
from wall import *
from logics12 import L12
import why,box
def prep(M):
    G=dict(M.G);b,p,t=piv(M);c,a=G['c'],G['a'];G['WU'],G['WL']=near(np.asarray(c,float),np.asarray(a,float),b,p,t,*[np.asarray(G[k],float) for k in('ph','pl','pwh','pwl')],0.);n=M.n
    A=M.b.A;S0=A.d.srv;end=(pd.DatetimeIndex(S0.values[M.b.F['i0'].astype(int)]).floor(f'{TF}min')+pd.Timedelta(f'{TF}min')).values
    for f,(u,v) in (('4h',('SH','SL')),('1D',('DH','DL'))):
        q=A.d.groupby(S0.dt.floor(f)).agg(h=('h','max'),l=('l','min'));e=(q.index+pd.Timedelta(f)).values
        for nm,s in zip((u,v),(q.h,q.l)):
            x=s.values;R=s.rolling(5,center=True);k=np.flatnonzero(x==(R.max() if nm[1]=='H' else R.min()).values);k=k[k+2<len(x)];j=np.searchsorted(e[k+2],end,side='right')
            for z in(1,2): G[f'{nm}{z}']=np.where(j>=z,x[k][np.maximum(j-z,0)],np.nan)
    return G
def play(M,G,x,delay=0,free=False):
    E=lambda e:np.asarray(np.broadcast_to(ev(e,G),M.n),float);sd=1 if x[0]=='B' else -1;en=np.nan_to_num(E(x[4]))>0;sg=np.flatnonzero(en&~(np.nan_to_num(P(en))>0)&M.ok);s,t,c,a=E(x[5]),E(x[6]),E('c'),E('a')
    d=sd*(c-s);ok=(d>0)&(sd*(t-c)>0)&(np.ones(M.n,bool) if free else (sd*(t-c)-.4)/(d+.4)>=x[7]);T,D=brk(*M.raw[:4],M.no,M.i0+delay,sg[ok[sg]],s,t,sd,M.dm,len(M.ds));return np.array(T,float).reshape(-1,5),D,len(sg)
if __name__=='__main__':
    M=Free();G=prep(M);R=[play(M,G,x) for x in L12]
    if '--count' in sys.argv:
        for x,(r,_,n) in zip(L12,R): print(x[0],x[2][:24],'合図',n,'余地あり約定',len(r),'見送らない約定',len(play(M,G,x,0,True)[0]))
        sys.exit()
    if '--cut' in sys.argv:
        i_=box.Box.__init__
        def cut(s,end=None): i_(s,'2024-06-28 23:59')
        box.Box.__init__=cut;Box.__init__=cut;N=Free();H=prep(N);n=len(N.b.A.o);bad=k=0
        for x,(r,_,_) in zip(L12,R):
            q=play(N,H,x)[0];u=r[r[:,2]<n-3000];v=q[q[:,2]<n-3000];k+=len(u);bad+=len(u)!=len(v) or not np.allclose(u,v,atol=1e-6)
        w=np.nanmax(np.abs(np.nan_to_num(G['WU'][:N.n-200])-np.nan_to_num(H['WU'][:N.n-200])));print('先読み検査 取引',k,'食い違う仮説',bad,'壁の差の最大',w);sys.exit()
    W=[];U={'B':0,'S':0};V={'B':0,'S':0}
    for x,(r,D,n) in zip(L12,R):
        f,Df,_=play(M,G,x,0,True);d1=play(M,G,x,1)[1];y=pd.Series(D,M.ds).groupby(M.ds.year).sum();U[x[0]]+=D;V[x[0]]+=Df;w=r[:,3]>0
        W.append((x[0],x[2],n,len(r),y[2023],y[2024],y[2025],D.sum(),d1.sum(),D.sum()/max(len(r),1),len(f),Df.sum()/max(len(f),1),w.mean()*100,(r[w,3].mean()-.4)*10,(r[~w,3].mean()-.4)*10,np.median(r[:,2]-r[:,1])/60))
    T=pd.DataFrame(W,columns='売買 仮説 合図 回数 y23 y24 y25 計 遅れ計 1回R 見送らない回数 見送らない1回R 勝率 勝pips 負pips 保有h'.split());T.round(3).to_csv('box12_list.csv',index=False);pd.set_option('display.width',250);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[:16];print(T.round(2).to_string(index=False));print(T.groupby('売買')[['回数','y23','y24','y25','計','遅れ計']].sum().round(1))
    O={f'構造の仮説 {a}':why.norm_(pd.Series(U[a],M.ds)).loc['2023-07-01':] for a in 'BS'}
    for k,s in O.items(): print(k,why.brief(s),why.gate(s))
    why.write('box12',[why.report(k,s) for k,s in O.items()],' logics12.py を均等に持った口座。')
