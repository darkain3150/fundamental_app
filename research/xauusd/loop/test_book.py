"""点検: 組の線(力がない時の位置が偏らないか、力がある時に越えるか)、組の測り方、振り返りが最後まで動くか"""
import os,json,time,numpy as np,loop
r=np.random.default_rng(5);nA,nB=2250,1630;fam=[loop.FT[i%20] for i in range(300)]
p=[loop.bookline(r.standard_normal((300,nA+nB)).astype('f4'),fam,nA,200)[2] for _ in range(25)];print('力なしの位置 平均',np.mean(p).round(1),'95以上の割合',np.mean(np.array(p)>=95))
C=r.standard_normal((25,nA+nB));q=[]
for k in(.4,.8): X=r.standard_normal((300,nA+nB));X[:30]+=k/252**.5;q.append([round(v,2) for v in loop.bookline(X.astype('f4'),fam,nA,200)[1:]])
print('30本に力0.4・0.8',q)
loop.setup();ids=[int(f[:-5]) for f in os.listdir(loop.W+'forms')][:4];t=time.time();g,b=loop.book(ids);print('組',ids,g,'形',sum(len(m[0]) for m in b['members']),'秒',round(time.time()-t,1));json.dumps(b)
L=loop.jl(loop.W+'ledger.jsonl');M=loop.Mind();[M.add(o) for o in L if not o['flip']];D=os.environ['XAU_WORK']+'/looptest/';os.makedirs(D,exist_ok=True);loop.LED=D;nA=int(loop.A.wk.sum());X=np.fromfile(loop.W+'daily.f2','f2').reshape(-1,nA+int(loop.B.wk.sum()))[:len(L)];c=M.choose(r);print('選んだ探し方',c);loop.reflect(L,X,nA,M,print)
