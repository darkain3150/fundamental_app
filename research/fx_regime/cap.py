from port import *
M,F,E,X=ctx();s=sig(M,F,E,X,'unwind',1.8,'none','dip','more')
for k,rm,cap,cc in((.05,.0105,.021,.021),(.075,.0158,.0315,.021),(.1,.021,.042,.021),(.15,.021,.063,.021)):
    m,l=run(M,[s],[MG['tight']],k=k,rmax=rm,cap=cap,ccap=cc);print(f'total cap {cap:.1%} one-currency cap {cc:.1%}: mean {m.ret.mean():+.2%}',np.round(100*m.ret.to_numpy(),1),f'>=4% {(m.ret>=.04).sum()} worst day {m.wd.min():.2%} min eq {m.min_eq.min():.3f}')
