"""Three years together, all tried settings counted. A control is one random view with the same choice of settings (best of its settings), as the real one had."""
import numpy as np,pandas as pd,itertools
S='/tmp/claude-0/s/676557179081/scratchpad';DR=(S+'/y24',S+'/y25',S);R=[pd.read_pickle(d+'/ac27.pkl') for d in DR];C=[{**pd.read_pickle(d+'/coin27_0.pkl'),**pd.read_pickle(d+'/coin27_70.pkl')} for d in DR]
seeds=sorted({k[0] for k in C[0]});st=[(e,r,t) for e in('wide','trail') for r in(.0025,.005,.007) for t in(0.,.022)];co={(s,)+x:np.concatenate([c[(s,)+x] for c in C]) for s in seeds for x in st}
f=dict(hits=lambda a:(a>=1.99).sum(),mean=lambda a:a.mean());print(len(seeds),'random views, 33 months')
for n in('20d + carry','20d alone','carry alone','20d + carry + yield gap'):
    for e,r in itertools.product(('wide','trail'),(.0025,.005,.007)):
        for j,t in enumerate((0.,.022)):
            a=np.concatenate([x[n,e,r][j] for x in R]);c=[co[(s,e,r,t)] for s in seeds];p={k:np.mean([g(x)>=g(a) for x in c]) for k,g in f.items()};
            if t or n.endswith('gap'):print(f"{n:24s} {e:5s} r{r*100:.2f} lock{t} mean {a.mean():+.2f}% t {a.mean()/a.std()*33**.5:+.2f} months>=2 {f['hits'](a)}/33 losing {(a<0).sum()} worst {a.min():.1f} | share of random as good: hits {p['hits']:.3f} mean {p['mean']:.3f} (random hits avg {np.mean([f['hits'](x) for x in c]):.0f})")
Z={k:[(np.mean([g(co[(s,)+x]) for s in seeds]),np.std([g(co[(s,)+x]) for s in seeds])) for x in st] for k,g in f.items()}
for k,g in f.items():
    sc=lambda get:max((g(get(x))-m)/sd for x,(m,sd) in zip(st,Z[k]));b=np.array([sc(lambda x:co[(s,)+x]) for s in seeds]);real={n:sc(lambda x:np.concatenate([q[n,x[0],x[1]][0 if x[2]==0 else 1] for q in R])) for n in('20d + carry','20d alone','carry alone','20d + carry + yield gap')};top=max(real.values())
    p1=(b>=top).mean();rng=np.random.default_rng(0);p4=np.mean([b[rng.integers(0,len(b),4)].max()>=top for _ in range(5000)]);print(k,'best setting, in sd above random',{n:round(v,2) for n,v in real.items()},'chance with one random view %.3f, with four %.3f'%(p1,p4))
