"""203巡目: 案2を候補2へ半分の揺れで足した1つの持ち高を、ティックの口座と R47 の費用で動かす。決めごとは TICK_RESULTS.md。使い方: acct203.py sig / acct203.py 費用(neg|spec|real) / acct203.py start"""
import sys,os;ARG=sys.argv[1:] or['neg'];sys.argv=sys.argv[:1];sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'mine')]
import numpy as np,pandas as pd,rb_acct as R_,judge58 as J
W=R_.R;NM=('候補2','案2','組');F=lambda i:W+f'a203_{i}.npz'
def sig():
    import recent as r;r.P=W+'mine/HIDDEN203.pkl';r.RG['X']=('2018-01-01','2023-01-03','2026-12-01');r.all_();m=r.patch();import case188 as k8
    def pos(S):
        d=m.bars(S);g=m.engine.Side(m.engine.W+S+'.npz');B=k8.Base(S,d,g);q=k8.go(B,k8.sig(B,2,5))[1];w=np.zeros(len(d))
        for D,E,X,why in zip(q.D,q.E,q.X,q.w): w[int(E):int(X)+(0 if why in(2,5) else 1)]=D     # 足の中で損切り・利確に届いたら、次の足の始値で閉じる
        return d,g,np.where(B.N>0,w/np.where(B.N>0,B.N,1),0.),k8.go(B,k8.sig(B,2,5))[0]
    def net(g,d,w): e=np.zeros(g.nd);i=np.searchsorted(g.ud,d.ms.values//86400000);ok=(i<g.nd);ok[ok]&=g.ud[i[ok]]==d.ms.values[ok]//86400000;v=np.r_[np.diff(d.o.values),0]*w-np.abs(np.diff(w,prepend=0))*.0086*d.N.values-np.where(w>0,w*d.fin.values,0);np.add.at(e,i[ok],v[ok]);return e
    c=[];y=[];h=r.all_()
    for S in'AB':
        d,g,w,y0=pos(S);a=net(g,d,w);print(S,'案2の年率 足の中で閉じる',round(g.whole(y0),2),'次の足で閉じる',round(g.whole(a),2));c2=h[h.ms.isin(d.ms)].c2.values*1e3;b=net(g,d,c2);c.append(b[g.wk]);y.append(a[g.wk])
    c,y=np.concatenate(c),np.concatenate(y);a=.5*c.std()/y.std();k=(c+a*y).std()/c.std();o=np.load(W+'r101_sig.npz');d,g,w,_=pos('X');t=pd.Series(w,index=d.ms.values).reindex(o['ms']).fillna(0.).values;cr=h.set_index('ms').c2.reindex(o['ms']).values*1e3;ok=np.isfinite(cr)&(np.abs(o['w'])>0);s=np.median(cr[ok]/o['w'][ok]);print('尺度の一致',float(np.abs(cr[ok]/o['w'][ok]/s-1).max()),'案2の重み',round(a,3),'割る数',round(k,3),'合図のない足',int((~np.isfinite(cr)).sum()),'年率 組 候補2',round((c+a*y).mean()/(c+a*y).std()*252**.5,2),round(c.mean()/c.std()*252**.5,2))
    for i,v in enumerate((o['w'],2*a*t/s,(o['w']+a*t/s)/k)): np.savez(F(i),ms=o['ms'],w=v,st=o['st'])
P90={'2023':377.,'2024':447.,'2025':777.,'2026':890.};_l=R_.load
def neg(f): t,a,b=_l(f);y=f.split('/')[-1][:4];m=(a+b)/2;h=np.maximum(a-b,P90[y])/2;return t,m+h,m-h
def show(i,cfg,Z,S,yr):
    for k,c in enumerate(cfg):
        j,m=J.judge(Z[k],S[k],R_.run.DE[k],R_.run.days,yr);print(NM[i],'揺れ',c[0],'+8%で戻す' if c[4]==0 else '月初+10%で戻す',j,flush=True)
        if c[0]==18: print('   年ごとの月平均',{int(y):round(float(v.mean()),2) for y,v in m.groupby(m.index.year)},'上位3か月',m.nlargest(3).round(1).to_dict())
if __name__=='__main__':
    if ARG[0]=='sig': sig();sys.exit()
    R_.load=neg if ARG[0] in('neg','start') else _l;real=0 if ARG[0]=='spec' else 1;yr=(pd.Timestamp('2026-12-01')-pd.Timestamp('2023-01-31')).days/365.25;I=[int(x) for x in ARG[1:]] or [0,1,2]
    for i in I:
        if ARG[0]=='start':
            b=pd.date_range('2023-01-31','2026-06-01',freq='14D');cfg=[(18.,1,0.,0.,0,(x-pd.Timestamp(0)).days) for x in b];Z,T,cT,mins,S=R_.run(cfg,F(i),3000);f=[mins[k,0,0] for k in range(len(b))];n=np.array([(x/864e5-c[5])/30.44 if x>0 else np.nan for x,c in zip(f,cfg)]);print(NM[i],'開始日',len(b),'失格の出た口座',int((Z[:,1]>0).sum()),'最初の+8%まで 月 中央・90%・最長',np.nanpercentile(n,[50,90,100]).round(1),'届いていない',int(np.isnan(n).sum()),'最低の最悪',round(Z[:,4].min()-100,2),'最悪日',round(Z[:,3].min()*100,2),'4か月以内',round(float((n<=4).mean()),2),flush=True);continue
        BEG=(pd.Timestamp('2023-01-31')-pd.Timestamp(0)).days;cfg=[(v,real,0.,0.,md,BEG) for md in(0,1) for v in(16.,18.,20.)];Z,T,cT,mins,S=R_.run(cfg,F(i));np.savez(W+f'a203_{ARG[0]}_{i}.npz',Z=Z,T=T[:,:cT.max()],cT=cT,mins=mins,cfg=np.array(cfg),S=S,DE=R_.run.DE);show(i,cfg,Z,S,yr)
