"""Every logic a candidate, every way of combining, three cost levels: before cost / after internal netting (measured ratios) / full."""
import sys;from port9 import *;from port7 import posn,pnl,day_
def cube(B):
    B=[b for b in B if len(b.q)>40];G=[]
    for b in B:g,c,s=pnl(posn(b));G.append((day_(g),day_(c),day_(s)))
    return [b.name for b in B],np.array(G).transpose(1,2,0)
def lev(X,k):Y=X[0]-(0,.67,1)[k]*X[1]-(0,.31,1)[k]*X[2];return Y/(X[0].std(0)+1e-12)
if __name__=='__main__':
    if sys.argv[1]=='make':
        import r1,r6,r7;A=bigpool()+r1.B+r6.B0+r6.B+r7.B;n,X=cube(A);pd.to_pickle((np.array(n),X,len(A)),S+'/cube_real.pkl');print(len(A),len(n))
    elif sys.argv[1]=='coin':
        for s in map(int,sys.argv[2:]):pd.to_pickle((None,cube(coins(210,s))[1],210),f'{S}/cube_c{s}.pkl')
    else:
        for k in map(int,sys.argv[2]):
            nm,X,tot=pd.read_pickle(f'{S}/cube_{sys.argv[1]}.pkl')
            if nm is not None and k==0:enforce_portfolio(len(nm),tot,NM,True);print('candidates',len(nm),'of',tot,'(rest have under 41 trades)')
            r=go(lev(X,k),f'{sys.argv[1]} cost level {k}',nm);pd.to_pickle(r,f'{S}/p10_{sys.argv[1]}_{k}.pkl')
