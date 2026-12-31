"""手で答えが分かる並びで、約定・6秒の決まり・費用・停止・先読みを確かめる。"""
import numpy as np,tk,pandas as pd
A=np.array;f=lambda *x:A(x,dtype=np.int64)
def go(ts,m,d,S,P,X,delay=300,hold=6000,s=600):
    t=f(*ts);m=f(*m);return tk.run(t,m+s//2,m-s//2,f(0),f(d),A([S*1.]),A([P*1.]),f(X),delay,hold,300,50,False,True)[0]
ts=[0,200,400,3000,6399,6400,9000,20000]
r=go(ts,[100000,100000,101000,90000,90000,100500,103000,99000],1,2000,1500,60000)
assert r[0]==400 and r[1]==9000 and r[3]==2 and r[2]==103000-101000-400 and r[4]==90000-101000-400,r   # 6秒以内の急落では決済しない。逆行は残る
r=go(ts,[100000,100000,101000,90000,90000,90500,103000,99000],1,2000,1500,60000);assert r[1]==6400 and r[3]==1 and r[2]==90500-101000-400,r  # 6秒後の値のまま損切り
r=go(ts,[100000,100000,101000,101000,101000,101000,101000,99000],-1,5000,0,8000);assert r[3]==3 and r[1]==9000 and r[2]==-400,r
assert len(tk.run(f(0,9000),f(1,1),f(0,0),f(100),f(1),A([1.]),A([1.]),f(1),300,6000,300,50,False,True))==0  # 気配が5秒以上来なければ建てない
e=pd.Timestamp('2026-01-28 19:00').value//10**6  # FOMC 14:00 NY
q=lambda m:bool(tk.stops(f(e+m*60000))[0]);assert q(-60) and q(0) and q(30) and not q(-61) and not q(31)
assert tk.stops(f(86400000*20500+180000))[0] and not tk.stops(f(86400000*20500+181000))[0]
x=tk.load(tk.weeks()[1]);x=[v[:300000] for v in x];s=tk.secs(*x)
for c in(100,5000,20000):      # 途中で切っても、それまでの行は変わらない
    T=s['sec'][c]*1000;k=np.searchsorted(x[0],T,side='right');u=tk.secs(*[v[:k] for v in x])
    for n in('m','hi','lo','sp','spx','cnt','au','bv','last','sec','i'): assert np.array_equal(u[n][:c],s[n][:c]),(c,n)
    assert x[0][s['last'][c]]<=T
import r1,r2
for f in tk.weeks()[:6]:       # 休場の行がなく、週末明けは数え直し、損切り幅が値幅の物差しとして極端に狭くない
    s=tk.secs(*tk.load(f));assert s['age'].max()<=60000 and (s['i'][np.where(np.diff(s['sec'],prepend=s['sec'][0])>5400)[0]]==0).all()
    v=np.abs(s['m']-r1.lag(s['m'],3600));w=r1.rs(v,14400)/14400;assert w[s['i']>=18000].min()>500,(f,w[s['i']>=18000].min())
    v=np.abs(s['m']-r1.lag(s['m'],60));w=r1.rs(v,1800)/1800;print(f[-14:-4],'V 最小',round(w[s['i']>=3600].min()),'中央',round(np.median(w)))
print('失敗 0')
