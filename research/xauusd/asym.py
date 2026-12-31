"""T010 上げと下げの違いの実測(設計期間 2023〜2024年だけ)。15分足。値幅はその時のH1相当ATRで割る。"""
from eng import *
A=Data('2024-12-31 23:59');d=A.d
g=d.groupby(d.srv.dt.floor('15min')).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'),utc=('utc','first'))
tr=np.maximum(g.h,g.c.shift())-np.minimum(g.l,g.c.shift());a=(tr.rolling(56).mean()*2).shift().values   # 15分→H1へ√4倍
h,l,c=g.h.values,g.l.values,g.c.values;n=len(g);t=g.index
def legs(k):
    """k×ATR の逆行で折り返しを確定するジグザグ。"""
    L=[];s=60;hi=lo=s;dr=0
    for i in range(s,n):
        if np.isnan(a[i]): continue
        if dr>=0 and h[i]>h[hi]: hi=i
        if dr<=0 and l[i]<l[lo]: lo=i
        if dr>=0 and h[hi]-l[i]>=k*a[i] and i>hi:
            if dr>0: L.append((1,lo,hi,(h[hi]-l[lo])/a[hi]))
            dr=-1;lo=i
        elif dr<=0 and h[i]-l[lo]>=k*a[i] and i>lo:
            if dr<0: L.append((-1,hi,lo,(h[hi]-l[lo])/a[lo]))
            dr=1;hi=i
    return pd.DataFrame(L,columns=['d','i','j','w'])
print('■1区間の幅・時間・速度(幅はATR倍)')
for k in(2,4,8):
    q=legs(k);q['n']=(q.j-q.i)/4;q['v']=q.w/q.n.clip(lower=.25)
    for s,z in q.groupby('d'): print(f" 折返し{k}ATR {'上げ' if s>0 else '下げ'} n{len(z)} 幅 平均{z.w.mean():.2f} 中央{z.w.median():.2f} 90%点{z.w.quantile(.9):.1f} | 時間h 平均{z.n.mean():.1f} 中央{z.n.median():.1f} | 速度ATR/h 平均{z.v.mean():.2f} 中央{z.v.median():.2f}")
r=np.r_[0,np.diff(c)]/a;ok=~np.isnan(a)
def fw(ix,m): ix=ix[ix+m<n];x=(c[ix+m]-c[ix])/a[ix];return x
def show(nm,k,dr):
    ix=np.flatnonzero(k&ok);ix=ix[np.r_[True,np.diff(ix)>8]] if len(ix) else ix;o=f' {nm:26s} n{len(ix):4d} その後(同じ向き+)'
    for m in(4,16,48): x=dr*fw(ix,m);o+=f' {m//4}h {x.mean():+.3f}(t{x.mean()/x.std()*len(x)**.5:+.1f})'
    print(o)
C=pd.Series(c);print('■動いた後')
for w,m in((4,1.5),(4,2.5),(16,3.),(48,5.)):
    v=((C-C.shift(w))/a).values;show(f'{w/4:.0f}hで{m}ATR上げ',v>=m,1);show(f'{w/4:.0f}hで{m}ATR下げ',v<=-m,-1)
D=A.D;day=t.normalize();ph=D.h.shift().reindex(day).values;pl=D.l.shift().reindex(day).values;show('前日高値の上で確定',(c>ph)&(np.r_[0,c[:-1]]<=ph),1);show('前日安値の下で確定',(c<pl)&(np.r_[9e9,c[:-1]]>=pl),-1)
H20=C.rolling(480).max().shift().values;L20=C.rolling(480).min().shift().values;show('約5日高値を更新',c>H20,1);show('約5日安値を更新',c<L20,-1)
print('■急な15分足(1.2ATR以上)の直後の戻り: 次の4時間で半分以上戻す割合')
for s in(1,-1):
    ix=np.flatnonzero(ok&(s*r>=1.2));ix=ix[ix+16<n];b=[(s*(c[i]-(l[i+1:i+17].min() if s>0 else h[i+1:i+17].max()))/abs(c[i]-c[i-1]))>=.5 for i in ix];print('  上げ' if s>0 else '  下げ',len(ix),f'{np.mean(b)*100:.0f}%')
print('■市場時間別の15分足(平均bps / 上昇の足と下落の足の大きさの比)')
nl=g.utc.dt.tz_localize('UTC').dt.tz_convert('Europe/London');ny=g.utc.dt.tz_localize('UTC').dt.tz_convert('America/New_York');cn=g.utc.dt.tz_localize('UTC').dt.tz_convert('Asia/Shanghai')
R=pd.Series(np.r_[np.nan,np.diff(np.log(c))]*1e4,g.index);O=np.log(g.c/g.o)*1e4
def w(z,a_,b_): m=z.dt.hour*60+z.dt.minute;f=lambda x:int(x[:2])*60+int(x[3:]);return ((m>=f(a_))&(m<f(b_))).values
for nm,z,x,y in(('東京開始 9:00JST',cn,'08:00','09:00'),('上海開始',cn,'09:00','10:15'),('上海午後',cn,'13:30','15:30'),('ロンドン開始前',nl,'07:00','08:00'),('ロンドン開始',nl,'08:00','09:30'),('LBMA午前値決め前',nl,'09:30','10:30'),('LBMA午前値決め後',nl,'10:30','11:30'),('COMEX開始 8:20',ny,'08:15','08:30'),('米指標 8:30',ny,'08:30','09:30'),('NYSE開始',ny,'09:30','10:00'),('LBMA午後値決め前',nl,'14:00','15:00'),('LBMA午後値決め後',nl,'15:00','16:00'),('ロンドン引け',nl,'16:00','17:00'),('COMEX清算 13:30',ny,'12:30','13:30'),('清算後',ny,'13:30','15:00'),('NY引け前',ny,'15:00','16:45')):
    k=w(z,x,y);s=O[k].groupby(day[k]).sum();print(f' {nm:16s} 日数{len(s)} 平均{s.mean():+.2f}bps t{s.mean()/s.std()*len(s)**.5:+.1f} 上昇日{(s>0).mean()*100:.0f}% 上げ幅平均{s[s>0].mean():.1f} 下げ幅平均{-s[s<0].mean():.1f}')
