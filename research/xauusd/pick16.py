"""T037 入る瞬間の場面での取り出し(15分足の箱: logics11・12・14・15・16)。場面は合図の足で分かる値だけ。
決まり: 月ごとに、それより前に終わった取引だけで、場面の升ごとに(仮説をまとめた)1回あたりの損益を出し、プラスの升に入る合図だけを取る。最初の6か月は選ばない。
比較: 常に全部/場面の列を日付ごとずらした11通り(同じ時刻の別の日の場面)。損益は取引ごとに毎日の終値で付け替える。"""
from box16 import *
import box14,box12,box15,logics11
M=prep16(Free());box14.prep14(M);G12=box12.prep(M);G=M.G;L=Life(M);c1=M.raw[3];B0=pd.DatetimeIndex(M.ds)
X=[]
def add(x,r,src):
    for q in r: X.append((x[0],src,x[2],int(q[0]),int(q[1]),int(q[2]),q[3],q[4]))
if __name__=='__main__':
    for x in logics11.L11: add(x,L.one(x,'B',0)[0],11)
    for x in box12.L12: q=box12.play(M,G12,x)[0];add(x,q,12)
    for x in box14.L14: add(x,L.one(x,'B',0)[0],14)
    for x in box14.T14: q=box12.play(M,G,x)[0];add(x,q,14)
    for x in box15.L15: add(x,box15.go(L,x,0)[0],15)
    for x in L16: add(x,go(L,x,0)[0],16)
    T=pd.DataFrame(X,columns='側 巻 仮説 b i j 損益 R'.split());print('取引',len(T),'仮説',T.仮説.nunique(),T.groupby('側').size().to_dict())
    nd=len(M.ds);n=len(c1);last=np.full(nd,-1);ok=M.dm>=0;last[M.dm[ok]]=np.flatnonzero(ok);W=np.zeros((len(T),nd),np.float32)
    for k,(sd,i,j,p,R) in enumerate(zip(T.側,T.i,T.j,T.損益,T.R)):
        a,z=M.dm[i],M.dm[j]
        if a<0 or z<0: continue
        s=1 if sd=='B' else -1;e=c1[last[a:z]];m=np.r_[M.raw[0][i],e];cum=np.r_[s*(e-M.raw[0][i]),p];W[k,a:z+1]=np.diff(np.r_[0,cum])/R
    m_=np.asarray(G['m']);f=lambda e:np.asarray(M.f(e),float)
    use=np.nan_to_num(f('(dH-dL)/da'));loc=np.nan_to_num(f('(c-dL)/maximum(dH-dL,.01)'));trd=np.nan_to_num(f('(c-Qe20)/a'));spd=np.nan_to_num(f('rm(tr,8)/a'))
    S_={'値幅の使い具合×当日の位置':np.digitize(use,[.5,.9])*3+np.digitize(loc,[.33,.67]),'4時間平均からの離れ×速さ':np.digitize(trd,[-1.5,0,1.5])*3+np.digitize(spd,[.8,1.3]),
        '時間帯×当日の位置':np.digitize(m_,[420,870,1200])*3+np.digitize(loc,[.33,.67]),'時間帯×速さ':np.digitize(m_,[420,870,1200])*3+np.digitize(spd,[.8,1.3])}
    dd=np.asarray(L.dy);key=pd.Series(np.arange(M.n),pd.MultiIndex.from_arrays([dd,m_]));key=key[~key.index.duplicated()]
    mo=B0.to_period('M');ms=mo.unique();ed=M.dm[T.j.values];sd_=M.dm[T.i.values];pr=(T.損益/T.R).values;bb=T.b.values
    def pick(cell,side):
        z=np.where((T.側==side).values)[0];out=np.zeros(nd);v=cell[bb[z]]
        for q in ms[6:]:
            i0_=np.flatnonzero(mo==q);past=ed[z]<i0_[0];past&=ed[z]>=0;mu=pd.Series(pr[z][past]).groupby(v[past]).agg(['mean','size']);good=mu.index[(mu['mean']>0)&(mu['size']>=30)]
            t=z[(sd_[z]>=i0_[0])&(sd_[z]<=i0_[-1])&np.isin(v,good)];out+=W[t].sum(0)
        return out
    def shift(cell,k):
        s=key.reindex(pd.MultiIndex.from_arrays([(dd-k*20)%(dd.max()+1),m_])).values;return np.where(np.isfinite(s),cell[np.nan_to_num(s).astype(int)],-1)
    st='2023-07-01';sh=lambda d:why.brief(why.norm_(pd.Series(d,M.ds)).loc[st:]);O={}
    for a in 'BS':
        al=W[((T.側==a).values)&(sd_>=np.flatnonzero(mo==ms[6])[0])].sum(0);O[a,'全部']=al;print(a,'常に全部',sh(al),'合計R',al.sum().round(1))
        for nm,cell in S_.items():
            d=pick(cell,a);O[a,nm]=d;b=sh(d);F=[pick(shift(cell,k),a) for k in range(1,12)];fs=[sh(q)['シャープ'] for q in F];print(a,nm,b,'合計R',d.sum().round(1),'ずらしたシャープ',np.round([min(fs),np.median(fs),max(fs)],2),'実際以上',sum(q>=b['シャープ'] for q in fs),'/11')
    for a in 'BS':
        for nm in S_: print(a,nm,why.gate(why.norm_(pd.Series(O[a,nm],M.ds)).loc[st:]))
    why.write('pick16',[why.report(f'{a} {nm}',why.norm_(pd.Series(O[a,nm],M.ds)).loc[st:]) for a in 'B' for nm in ('全部',*S_)],' pick16.py 入る瞬間の場面での取り出し(買い)。')
