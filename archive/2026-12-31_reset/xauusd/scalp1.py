"""T058 スキャルピングの個別の仮説20本(1分足、買い10・売り10、別の理由)。発注時に損切り・利確を決め、理由が尽きたら時間または状態で降りる。--count は損益を見ない。
変数: a=直近60分の1分足の平均の値幅、tv=ティック数÷直近3時間の平均、vw=当日の平均コスト、m=サーバー時間の分(NY+7h)、do=当日始値"""
import sys
from user_h4_chk import *
import user_h4
V=user_ch.dd.v.values.astype(float);P=lambda x,k:pd.Series(x).shift(k).values;MX=lambda x,k:pd.Series(x).rolling(k).max().values;MN=lambda x,k:pd.Series(x).rolling(k).min().values;AV=lambda x,k:pd.Series(x).rolling(k).mean().values
dy=t.normalize();gd=pd.factorize(dy)[0];cs=lambda x:pd.Series(x).groupby(gd).cumsum().values
F=dict(o=o,h=h,l=l,c=c,a=AV(h-l,60),tv=V/P(AV(V,180),1),vw=cs((h+l+c)/3*V)/cs(V),m=np.asarray(t.hour*60+t.minute),do=pd.Series(o).groupby(gd).transform('first').values,P=P,MX=MX,MN=MN,AV=AV,np=np,abs=np.abs,b=c-o)
F['e20']=pd.Series(c).ewm(span=20,adjust=False).mean().values;F['e200']=pd.Series(c).ewm(span=200,adjust=False).mean().values;F['dh']=pd.Series(h).groupby(gd).cummax().values;F['dl']=pd.Series(l).groupby(gd).cummin().values
X=[]
def B(*x): X.append(('B',)+x)
def S(*x): X.append(('S',)+x)
# (仮説, なぜ, 合図, 損切り, 利確, 尽きた, 最長の分, 決済の理由)
B('5分で8本分落ち、最後の足が大きな下ひげと最大の出来高','投げの成行が一度に出て、下に売り物が残らない','(P(c,5)-l>8*a)&(c-l>.6*(h-l))&(h-l>2*a)&(tv>=MX(tv,15))','l-.5*a','c+.4*(P(c,5)-l)','',15,'落ちの4割戻し=届いた。安値割れ=崩れた。15分で戻らなければ投げの後の空白が尽きた')
B('欧州の開始30分の高値を、出来高を伴って抜ける','開始の様子見が終わり、待っていた買いが一斉に出る','(m>=630)&(m<720)&(c>P(MX(h,30),1))&(tv>1.8)&(b>1.2*a)','l-1.5*a','c+8*a','c<P(MN(l,5),1)',40,'8本分=届いた。足の下=崩れた。5分の安値割れで勢いが尽きた')
B('米国株の開始直後の下げが、当日の平均コストで止まる','平均コストで買う注文が、開始の売りを受け止める','(m>=992)&(m<1050)&(MN(l,3)<vw+.5*a)&(MN(c,5)>vw-.5*a)&(MX(h,20)-MN(l,3)>5*a)&(c>P(h,1))','vw-2.5*a','MX(h,20)','c<vw-a',30,'開始前の高値=届いた。平均コスト割れ=崩れた')
B('3分続けて安値を切り上げながら、出来高が増える','売り板が薄くなり、成行の買いが値段を上げ始めた','(l>P(l,1)+.2*a)&(P(l,1)>P(l,2)+.2*a)&(tv>P(tv,1))&(P(tv,1)>P(tv,2))&(tv>1.5)&(c>=MX(h,20)-.2*a)','P(l,2)-.2*a','c+5*a','(tv<1)&(c<o)',12,'5本分=届いた。始まりの安値割れ=崩れた。出来高が普段に戻り陰線なら買いが尽きた')
B('当日安値を一瞬割り、同じ足で中へ戻る','安値の下の損切りだけが約定し、続く売りがいない','(l<P(dl,1))&(c>P(dl,1)+.3*a)&(P(dl,1)==P(dl,40))&(c>o)','l-.4*a','c+6*a','c<P(dl,1)',25,'6本分=届いた。下抜け=崩れた。安値の下で終われば本物の割れ')
B('値決め(17時)の直前に押され、決まった後の3分で取り戻す','値決めに合わせた売りは決まれば消える','(m>=1021)&(m<1032)&(P(c,8)-MN(l,8)>2.5*a)&(c>P(MX(h,3),1))','MN(l,10)-.4*a','MX(h,30)','',25,'押される前の高値=届いた。安値割れ=崩れた。25分で値決めの影響が尽きる')
B('急騰の後、3分の休みが上3割の中で済む','利確の売りを吸収しても下げない','(P(c,3)-P(c,8)>6*a)&(MN(l,3)>P(c,3)-.3*(P(c,3)-P(c,8)))&(MX(h,3)-MN(l,3)<2.5*a)&(c>P(c,1))','MN(l,3)-.6*a','c+.8*(P(c,3)-P(c,8))','',10,'同じ幅の8割=届いた。休みの安値割れ=崩れた。10分で次の買いが来なければ尽きた')
B('10$刻みの値段の上で、5分間下げ止まる','丸い値段に置いた買い指値がまだ残る','(P(c,20)>np.round(c/10)*10+4*a)&(MN(l,5)>np.round(c/10)*10-.6*a)&(c-np.round(c/10)*10<1.5*a)&(c>o)&(MN(l,5)<np.round(c/10)*10+.8*a)','np.round(c/10)*10-1.5*a','np.round(c/10)*10+5*a','',20,'5本分上=届いた。丸い値段の下=崩れた。20分で指値が食われる')
B('1分の値幅が3時間で最小になった後、上へ動き出す','注文が両側に薄くなり、最初の成行で飛ぶ','(P(AV(h-l,10),1)<=P(MN(AV(h-l,10),180),1)*1.05)&(b>2*AV(h-l,10))&(c>P(MX(h,15),1))&(c>e200)','P(MN(l,10),1)','c+5*a','c<P(MN(l,8),1)',30,'5本分=届いた。静かだった範囲の下=崩れた。8分の安値割れなら空振り')
B('東京の朝の下げが、前の1時間の安値の手前で切り返す','現地の実需が安い所を拾う','(m>=180)&(m<330)&(MN(l,10)>P(MN(l,60),10))&(P(MX(h,30),1)-MN(l,10)>5*a)&(c>P(MX(h,5),1))','P(MN(l,60),10)-.3*a','P(MX(h,30),1)','',40,'下げる前の高値=届いた。1時間の安値割れ=崩れた')
S('2分で5本分上げた後、次の足が半分以上を消す','成行の買いが終わり、上で買った人が最初に損になる','(P(c,1)-P(c,3)>5*a)&(c<P(c,1)-.5*(P(c,1)-P(c,3)))','P(MX(h,2),0)+.3*a','P(c,3)-1*a','c>P(c,2)+3*a',12,'上げる前の値段の下=届いた。高値超え=崩れた')
S('当日高値の更新が3回続けて1本分以下で終わる','上で待つ売りが厚く、買い手が疲れる','(dh-P(dh,45)>0)&(dh-P(dh,45)<1.2*a)&(AV((h>=dh)*1.,45)>.06)&(c<P(MN(l,8),1))','dh+.5*a','c-5*a','',30,'5本分=届いた。高値超え=崩れた。30分で買い手が戻る')
S('米国の指標の時間帯(15:30台)に、上げが始値まで戻される','発表で飛び乗った買いが全員含み損になる','(m>=935)&(m<960)&(MX(h,12)-P(o,12)>6*a)&(c<P(o,12))','c+4*a','c-6*a','c>P(MX(h,4),1)',20,'6本分=届いた。4本分戻れば崩れた。4分の高値超えで投げが終わった')
S('平均コストを上から割り、3分間戻れない','朝からの買い手の平均が損に変わる','(MX(c,3)<vw)&(P(c,3)>=P(vw,3))&(P(MN(c-vw,60),4)>-.5*a)&(tv>1.2)','vw+1.5*a','c-6*a','c>vw+.5*a',30,'6本分=届いた。平均コストの上=崩れた')
S('下げの途中の戻りが3分で終わり、出来高が細い','買い戻しだけで、新しい買い手がいない','(P(c,3)<P(c,15)-7*a)&(c<P(l,1))&(MX(h,4)-P(c,3)>1.2*a)&(MX(h,4)-P(c,3)<3*a)&(AV(tv,3)<P(AV(tv,10),3))','MX(h,4)+.4*a','MN(l,15)-2*a','',12,'安値の下2本分=届いた。戻りの高値超え=崩れた。12分で投げが尽きる')
S('欧州の昼(13〜15時)に、朝の上げの支えを割る','欧州の買い手が米国を前に降りる','(m>=780)&(m<900)&(c>do+8*a)&(c<P(MN(l,45),1))&(P(MN(l,45),1)>P(MN(l,45),46))','P(MN(l,45),1)+2.5*a','c-7*a','c>P(MX(h,6),1)',45,'7本分=届いた。支えの上=崩れた')
S('大きな出来高の陽線の後、出来高が半分以下で高値を更新する','最後の買いが済み、続く人がいない','(MX(tv,10)>3)&(tv<.5*MX(tv,10))&(h>=MX(h,30))&(c<h-.6*(h-l))&(h-l>a)','h+.5*a','c-4*a','c>P(h,1)',15,'4本分=届いた。高値超え=崩れた')
S('急落の後の持ち合いが、5分で下に抜ける','底で買った人の損切りが一段目の下に並ぶ','(P(c,6)<P(c,12)-6*a)&(P(MX(h,5),1)-P(MN(l,5),1)<3*a)&(c<P(MN(l,5),1)-.2*a)','P(MX(h,5),1)','c-5*a','',12,'5本分=届いた。持ち合いの上=崩れた。12分で損切りが出尽くす')
S('米国株の引け前(22時台)に、当日の上げを1時間の安値割れで失う','日中の買い手が持ち越しを避ける','(m>=1290)&(m<1370)&(c>do)&(c<P(MN(l,60),1))','c+4*a','c-6*a','c>P(MX(h,10),1)',40,'6本分=届いた。4本分戻れば崩れた')
S('10$刻みの値段を上へ抜けた後、5分で下へ戻る','節目の上で買った人が一度に捕まる','(P(MX(h,5),1)>np.round(c/10)*10+1.5*a)&(c<np.round(c/10)*10-.3*a)&(P(c,8)<np.round(c/10)*10)&(P(MX(h,60),6)<np.round(c/10)*10+a)','np.round(c/10)*10+2*a','c-5*a','',20,'5本分=届いた。節目の上=崩れた')
@njit(cache=True)
def play(o,h,l,c,sg,g,ST,TP,FL,mx,dm,nd,no,z4,dl,sp,sl_):
    T=[];D=np.zeros(nd);free=0;n=len(o);cn=np.zeros(4)
    for j in range(len(sg)):
        if not sg[j]: continue
        cn[0]+=1;i=j+1+dl
        if i>=n-1: continue
        if i<free: cn[1]+=1;continue
        if no[i] or z4[i]: cn[2]+=1;continue
        e=o[i]+sp+sl_ if g>0 else o[i]-sl_;st=ST[j]+(0. if g>0 else sp);tp=TP[j]+(0. if g>0 else sp);R=g*(e-st)
        if not(R>.1) or not(g*(tp-e)>0): cn[3]+=1;continue
        k=i
        while True:
            if k>i and (FL[k-1] or k-i>=mx): x=o[k]+(-sl_ if g>0 else sp+sl_);w=3.;break
            if (l[k]<=st if g>0 else h[k]+sp>=st): x=((min(o[k],st) if g>0 else max(o[k]+sp,st)) if k>i else st)-g*sl_;w=1.;break
            if (h[k]>=tp if g>0 else l[k]+sp<=tp): x=tp;w=4.;break
            if k==n-1: x=c[k];w=5.;break
            k+=1
        if dm[k]>=0: D[dm[k]]+=g*(x-e)/R
        T.append((float(g),i,k,e,x,R,w,g*(tp-e)));free=k+1
    return T,D,cn
Z4=np.asarray(user_ch.u.hour*60+user_ch.u.minute)<4
W=[]
for x in X:
    v=lambda s:np.zeros(n) if s=='' else np.asarray(np.broadcast_to(eval(s,dict(F)),n),float)
    W.append((np.nan_to_num(v(x[3]))>0,v(x[4]),v(x[5]),np.nan_to_num(v(x[6]))>0,x[7]))
tv_=t.values
def shf(j,d):
    """合図の日だけをd日後の同じ時刻へ移す。損切り・利確は終値からの距離を値幅の比で移す"""
    sg,st,tp,fl,mx=W[j];q=np.flatnonzero(sg);k=np.searchsorted(tv_,tv_[q]+np.timedelta64(d,'D'));ok=(k<n);q,k=q[ok],k[ok];ok=tv_[k]==tv_[q]+np.timedelta64(d,'D');q,k=q[ok],k[ok];s2=np.zeros(n,bool);s2[k]=True;S2=np.full(n,np.nan);T2=S2.copy();r=F['a'][k]/F['a'][q];S2[k]=c[k]+(st[q]-c[q])*r;T2[k]=c[k]+(tp[q]-c[q])*r;return s2,S2,T2,fl,mx
def one(j,dl=0,sp=.3,sl_=.05,w=None):
    sg,st,tp,fl,mx=w or W[j];T,D,cn=play(o,h,l,c,sg,1 if X[j][0]=='B' else -1,st,tp,fl,mx,dm,ND,no,Z4,dl,sp,sl_);T=pd.DataFrame(T,columns='側 i k 入 出 R 理由 幅'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D,cn
if __name__=='__main__':
    if '--count' in sys.argv:
        for j,x in enumerate(X): T,_,cn=one(j);print(x[0],x[1][:30],cn.astype(int).tolist(),'約定',len(T),'年',T.groupby(t[T.i].year).size().tolist(),'保有分 中央',(T.k-T.i).median(),'最長',(T.k-T.i).max(),'同じ1分%',round(((T.k==T.i).mean())*100),'損切り/利確$',round(T.R.median(),2),round(T.幅.median(),2),T.理由.value_counts().sort_index().to_dict())
        sys.exit()
    A=[one(j) for j in range(len(X))];Z=[one(j,0,0.,0.) for j in range(len(X))];C2=[one(j,0,.1,.05) for j in range(len(X))];A1=[one(j,1) for j in range(len(X))];Zs=[[one(j,0,0.,0.,shf(j,7*k))[0].損益.mean() for k in range(1,12)] for j in range(len(X))]
    H=user_h4.run()[1];mon=lambda D:pd.Series(D,DS).loc['2023-03-01':].groupby(lambda q:q.to_period('M')).sum();bad=mon(H)<0;yr=lambda T,f:[round(float(f(T[t[T.i].year==y])),2) for y in(2023,2024,2025)]
    for j,x in enumerate(X):
        T,Z0=A[j][0],Z[j][0];w=T.損益>0;z=Z0.損益.mean()
        print(x[0],x[1],f'| {len(T)}回 勝率{w.mean()*100:.0f}% pips {T.損益[w].mean()*10:+.0f}/{T.損益[~w].mean()*10:+.0f} 1回$ 費用0.4 {T.損益.mean():+.2f} 0.2 {C2[j][0].損益.mean():+.2f} 0 {z:+.2f} 1分遅れ費用0 {one(j,1,0.,0.)[0].損益.mean():+.2f}','年別 費用0$',yr(Z0,lambda q:q.損益.mean()),'費用0.4$',yr(T,lambda q:q.損益.mean()),'日ずらし11中 費用0が実際以上',sum(q>=z for q in Zs[j]))
    nz=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':]
    for c_,nm in(('B','買い'),('S','売り'),('BS','全部')):
        J=[j for j,x in enumerate(X) if x[0] in c_];
        for G,gn in((A,'費用0.4$'),(C2,'費用0.2$'),(Z,'費用0')):
            D=sum(G[j][1] for j in J);T=pd.concat([G[j][0] for j in J]);m=mon(D);b=why.brief(nz(D));print(nm,gn,f'合計R {D.sum():+.0f} 1回$ {T.損益.mean():+.3f} 年別$',yr(T,lambda q:q.損益.mean()),'シャープ',round(float(b['シャープ']),2),'マイナス月',int((m<0).sum()),'/',len(m),'| H4の抜けが負けた月の1か月平均R',round(m[bad].mean(),1),'他の月',round(m[~bad].mean(),1))
        print('  gate',why.gate(nz(sum(A[j][1] for j in J)),nz(sum(A1[j][1] for j in J)))['候補'])
    r_=pd.Series(h-l);yy=np.asarray(t.year);print('1分の平均値幅÷往復0.4$',{y:round(float(r_[yy==y].mean()/.4),2) for y in(2023,2024,2025)})
    q=pd.concat([A[j][0].assign(向き='買' if x[0]=='B' else '売',考え方=x[1][:16]) for j,x in enumerate(X)]);q['d']=t[q.i].normalize();q['時']=t[q.i].hour;q['pips']=q.損益*10;q['費用']=.4/q.R;q['決済']=q.理由.map({1.:1,3.:2,4.:2,5.:3}).astype(int);q['R']=q.損益/q.R
    Q=pd.DataFrame({f'{x[0]}{j}':A[j][1] for j,x in enumerate(X)},DS);g=lambda s:Q[[k for k in Q if k[0] in s]]
    why.write('scalp1',[why.report(a_,why.norm_(g(b_).sum(axis=1)),g(b_),q[q.向き.isin(d_)]) for a_,b_,d_ in(('スキャルピング買い10本','B',['買']),('売り10本','S',['売']),('全部','BS',['買','売']))],' scalp1.py。1分足、往復0.4$。')
