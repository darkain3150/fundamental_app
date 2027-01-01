"""173巡目の後半: 候補2(R47に近い費用、値幅の0.86%)に、月末と仲値を足した差。使い方: add173.py"""
import month173 as m,numpy as np,pandas as pd,os,sys
import prep,judge,cells
M=prep.M
def c2(s):
    import engine
    if s=='A': g=engine.Side(engine.W+'A.npz');y=g.net(g.c2);d=np.unique(g.day)
    else: B=prep.small('lex_select.npz');w=judge.cand2(B);g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);y=g-k;d=np.unique(B.day)
    x=pd.Series(y,index=pd.to_datetime(d,unit='D'));return x[x.index.dayofweek<5]
def main():
    m.stops('lex_past.npz','lex_select.npz');R={}
    for s,(a,b,yr) in m.PER.items():
        C=c2(s);P=[m.Px(j,yr) for j in range(7)];f=lambda t:m.daily(t,a,b).reindex(C.index).fillna(0.);e3,e7,fx_=f(m.month([P[0],P[1],P[3]],a,b)),f(m.month(P,a,b)),f(m.fix(P[1],a,b));R[s]=(C,e3,e7,fx_);print(s,'候補2',round(m.sr(C),3),'月末3',round(m.sr(e3),2),'月末7',round(m.sr(e7),2),'仲値',round(m.sr(fx_),2),'候補2との相関',[round(float(np.corrcoef(C,x)[0,1]),3) for x in(e3,e7,fx_)],flush=True)
    for n,g in(('月末7+仲値',lambda r,k:r[2]/k[2]+r[3]/k[3]),('月末3+仲値',lambda r,k:r[1]/k[1]+r[3]/k[3]),('月末7だけ',lambda r,k:r[2]/k[2]),('月末3だけ',lambda r,k:r[1]/k[1]),('仲値だけ',lambda r,k:r[3]/k[3])):
        o=[]
        for s,q in('AB','BA'):                                                             # 揺れは反対側の期間だけで決める
            k=[x.std() for x in R[q]];g0=g(R[q],k).std();r=R[s];c=r[0]/k[0];e=g(r,k)/g0;y=c+.5*e;rng=np.random.default_rng(1);D=[];n_=len(y)
            for _ in range(1000): i=(rng.integers(0,n_,n_//20+1)[:,None]+np.arange(20)).ravel()[:n_]%n_;D.append(m.sr(y.values[i])-m.sr(c.values[i]))
            o.append(m.sr(y)-m.sr(c));print(n,s,'組',round(m.sr(y),3),'足した差',round(o[-1],3),'誤差',round(float(np.std(D)),3),'0以下',round(float(np.mean(np.array(D)<=0)*100),1),'重さ別(0.25・0.5・0.75・1)',[round(m.sr(c+w*e)-m.sr(c),3) for w in(.25,.5,.75,1)],'足す側の最悪日(候補2の1日の揺れの倍数)',round(float(.5*e.min()),1),'候補2の最悪日',round(float(c.min()),1),flush=True)
        print(n,'ならした差',round(float(np.mean(o)),3))
if __name__=='__main__': main()
