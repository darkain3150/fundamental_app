"""202巡目: 以前の巡のスクリプトを、直近の期間(A=2021-10〜2023-12、B=2024〜2025年)で動かす。2026年は読み込まない。
使い方: recent.py check / recent.py スクリプト名 [引数…]。元のスクリプトの保存(pickle)は上書きしない"""
import os,sys,runpy,pickle,numpy as np,pandas as pd
ARG=sys.argv[1:];H=os.path.dirname(os.path.abspath(__file__));sys.argv=['x'];sys.path[:0]=[H,H+'/..',H+'/../loop',H+'/../../fx']
T=lambda s:int(np.datetime64(s,'ms').astype('int64'));RG=dict(A=('2018-01-01','2021-10-01','2024-01-01'),B=('2018-01-01','2024-01-01','2026-01-01'));P=os.environ['XAU_WORK']+'/mine/recent202.pkl'
def build():
    """base.py の値段の表と、5分足の高安・持ち越しの金利・候補2の持ち高を1本につなぐ。2026年は切り捨てる"""
    import base,r59,r63,r100;from r64 import pnl
    dff,D,U,V,W=base.get();X=r100.make(D);cs=1/pnl(D['old'],X['old'],dff,base.A0,base.A2,.0053,True).std();o=[]
    for k in D:
        F=r63.load(k)[0].sort_values('k').drop_duplicates('k').set_index('k');d=D[k];i=F.reindex(d['ms']//300000);nt,rt,_=r59.nights(d['ms'],dff);O=d['O']/1e3;C=i.mc.values/1e3
        fin=np.r_[np.nan_to_num((d['C']*rt)[:-1]*nt[1:] if len(nt)==len(d['ms']) else (d['C']*rt)[:-1]*nt)/36500,0]/1e3
        o.append(pd.DataFrame(dict(ms=d['ms'],o=O,h=np.fmax(np.fmax(i.mh.values/1e3,O),C),l=np.fmin(np.fmin(i.ml.values/1e3,O),C),c=C,N=np.nan_to_num(d['N'])/1e3,st=d['st'],fin=fin,c2=W[k]+cs*X[k]*1.)))
    d=pd.concat(o).drop_duplicates('ms').sort_values('ms').reset_index(drop=True);d[d.ms<T('2026-01-01')].to_pickle(P)
def all_():
    if not os.path.exists(P): build()
    return pd.read_pickle(P)
def bars(S): a,_,z=RG[S];d=all_();return d[(d.ms>=T(a))&(d.ms<T(z))].drop(columns='c2').reset_index(drop=True)
import engine
E0=engine.Side
class G:
    """採点に使う分だけの片側。whole・gain は engine.Side と同じ式"""
    def __init__(s,path):
        S=os.path.basename(path)[0];_,a,z=RG[S];d=all_();ms=d.ms.values;b=ms//1800000;j=np.flatnonzero(np.r_[True,b[1:]!=b[:-1]]);cf=np.r_[0,np.cumsum(d.fin.values)[:-1]][j];k=(ms[j]>=T(a))&(ms[j]<T(z));j=j[k];cf=cf[k];s.ms=ms[j];s.day=ms[j]//86400000;s.N=d.N.values[j];s.O=d.o.values[j];s.b=np.zeros(len(j),int);s.st=d.st.values[j]
        ud,s.di=np.unique(s.day,return_inverse=True);s.ud=ud;s.nd=len(ud);s.wk=(ud+3)%7<5;s.db=np.zeros(s.nd,int);s.P=[s.wk];s.dO=np.r_[np.diff(s.O),0.];s.fin=np.r_[np.diff(cf),0.];s.cf=cf;s.c=s.net(d.c2.values[j]*1e3);s.h=s.net(np.where(s.N>0,1/np.where(s.N>0,s.N,1),0.))
    def net(s,w): y=np.zeros(s.nd);engine.pay(np.asarray(w,float),s.N,s.b,s.dO,s.fin,s.di,y);return y
    whole=E0.whole;gain=E0.gain
def patch():
    os.environ['XAU_END']=RG['B'][2]   # case188.py を主プログラムとして動かす時も期間を替える
    import mtf182 as m
    import case188 as k8
    i0=k8.Base.__init__
    def init(s,S,d,g,*a,**k): i0(s,S,d,g,*a,**k);s.lo,s.hi=T(RG[S][1]),T(RG[S][2])   # 元の終わりは 2021-07-01 に固定されている
    k8.Base.__init__=init
    m.END=RG['B'][2];m.bars=bars;engine.Side=G;m.engine.Side=G;pickle.dump=lambda *a,**k:None;return m
if __name__=='__main__':
    if ARG==['check']:
        import mtf182 as m;d=all_();x=m.bars('B');q=d.merge(x,on='ms',suffixes=('','_0'));q=q[q.N_0>0];print('以前の足との最大の差(2020〜2021年6月)',len(q),{k:float((q[k].astype(float)-q[k+'_0'].astype(float)).abs()[q.ms>=T('2020-01-01')].max()) for k in('o','h','l','c','N','st')},'金利',float(q.fin.sum()),float(q.fin_0.sum()),'最後',pd.to_datetime(d.ms.iloc[-1],unit='ms'))
        W=os.environ['XAU_WORK']+'/loop_now/'
        for S in'AB':
            g,e=G(S+'.npz'),E0(W+S+'.npz');u=np.unique(e.day);i=np.intersect1d(u,g.ud);a=g.c[np.searchsorted(g.ud,i)];b=e.c[np.searchsorted(u,i)];print(S,'候補2の日ごとの相関',round(float(np.corrcoef(a,b)[0,1]),5),'揺れの比',float(a.std()/b.std()),'年率',round(g.whole(g.c),2),'日',len(i),g.nd)
    else: patch();sys.argv=[ARG[0]]+ARG[1:];runpy.run_path(H+'/'+ARG[0] if os.path.exists(H+'/'+ARG[0]) else H+'/../../fx/'+ARG[0],run_name='__main__')
