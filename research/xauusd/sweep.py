"""L: 急な動きで水平線を抜けた後の反転(アルプス、raテク)。1分足。"""
from eng import *
from events import events,blocked
A=Data('2025-12-31 23:59');E=events();n=len(A.t);s=A.d.set_index('srv')
rg=pd.Series(A.h).rolling(15).max().values-pd.Series(A.l).rolling(15).min().values
P=pd.Series(rg).to_frame('r').assign(d=A.day,m=A.m).pivot(index='d',columns='m',values='r');M=P.rolling(20,min_periods=10).median().shift();ST=M.stack();ST=ST.reindex(pd.MultiIndex.from_arrays([A.day,A.m])).values;sp=rg/ST
h1=s.resample('1h').agg({'h':'max','l':'min'}).dropna();k=(h1.h-h1.l).rolling(24).mean().shift();up=lambda x:x.reindex(s.index.floor('1h')).values
a1=up(k);H20=up(h1.h.rolling(20).max().shift());L20=up(h1.l.rolling(20).min().shift());dd=pd.DatetimeIndex(A.day);PH=A.D.h.shift().reindex(dd).values;PL=A.D.l.shift().reindex(dd).values
hh=pd.Series(A.h).rolling(15).max().values;ll=pd.Series(A.l).rolling(15).min().values
@njit(cache=True)
def scan(o,h,l,c,m,day,up_,lo_,rnd,a1,sp,hh,ll):
    out=[];n=len(o);i=30
    while i<n-20:
        hit=False
        if 130<=m[i]<=1320 and a1[i]==a1[i] and sp[i]==sp[i]:
            for d in(1,-1):
                if rnd: L=np.floor(c[i-1]/10)*10 if d>0 else np.ceil(c[i-1]/10)*10
                else: L=lo_[i] if d>0 else up_[i]
                if L!=L: continue
                br=(l[i]<L and c[i-1]>=L) if d>0 else (h[i]>L and c[i-1]<=L)
                if not br: continue
                tip=l[i] if d>0 else h[i];base=hh[i] if d>0 else ll[i]
                for j in range(i,i+15):
                    tip=min(tip,l[j]) if d>0 else max(tip,h[j])
                    if (c[j]>L if d>0 else c[j]<L):
                        out.append((j+1,d,abs(o[j+1]-tip)+.1*a1[i]+.3,abs(base-tip)/2-abs(o[j+1]-tip),sp[i],i));i=j;hit=True;break
                if not hit: i=i+14
                break
        i+=1
    return out
print('検査: 水平線 × 速さ × 4時間足の更新 × 決済 = 36通り');N=0;ok=0
for ln,U,Lw,rn in(('前日高安',PH,PL,False),('1時間足20本',H20,L20,False),('10$節目',PH,PL,True)):
    q=pd.DataFrame(scan(A.o,A.h,A.l,A.c,A.m,A.day.astype('datetime64[D]').astype(np.int64),U,Lw,rn,a1,sp,hh,ll),columns=['ei','d','sl','half','sp','i']);q=q[~blocked(A.t[q.ei],E)];m=A.m[q.ei]
    eod=np.searchsorted(A.t,(A.day[q.ei]+np.timedelta64(1410,'m')).astype(A.t.dtype));q['eod']=np.maximum(eod,q.ei+1)
    for sn,sm in(('速い',q.sp>=3),('遅い',q.sp<1.5)):
        for tn,tk in(('全時刻',np.ones(len(q),bool)),('4h更新15分内',m%240<=15)):
            z=q[sm&tk]
            for en in('1R','半値','60分'):
                N+=1;w=z[z.half>.4] if en=='半値' else z
                r=A.bt(w.ei,w.d,w.sl,tp=w.sl if en=='1R' else(w.half if en=='半値' else 0),xi=np.minimum(w.ei+60,w.eod) if en=='60分' else w.eod)
                if len(r)<20: print(f'{ln} {sn} {tn} {en} n{len(r)} 件数不足');continue
                y=pd.DatetimeIndex(r.t).year;D=r[y<2025];t=D.R.mean()/D.R.std()*len(D)**.5;Y=[r.R[y==v].mean() for v in(2023,2024,2025)];g=(D.pnl+.4)/D.sl
                p=min(Y)>0 and t>=2;ok+=p
                print(f"{ln} {sn} {tn} {en:3s} n{len(r)} 設計{D.R.mean():+.3f}(t{t:+.1f}) 最小差{2.8*D.R.std()/len(D)**.5:.2f} 年別{Y[0]:+.3f}/{Y[1]:+.3f}/{Y[2]:+.3f} 勝率{(r.pnl>0).mean()*100:.0f}% 買{r.R[r.d>0].mean():+.3f} 売{r.R[r.d<0].mean():+.3f} コスト前(設計){g.mean():+.3f} 保有中央{np.median(r.x-r.ei):.0f}分 {'★通過' if p else ''}",flush=True)
print('検査',N,'通過',ok)
