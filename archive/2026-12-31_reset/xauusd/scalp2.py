"""T059 指値で待つスキャルピングの個別の仮説20本(1分足、買い10・売り10)。--count は損益を見ない。
約定: 買いは安値+0.3(Ask)が指値以下、売りは高値(Bid)が指値以上。thr だけ突き抜けた時だけ約定とする読みも測る。約定した分は損切りだけを判定し、利確は次の分から(分の中の順番が分からないため)。
注文は合図の次の分から wait 分だけ有効で、取り消し条件が成立したら次の分から無効。損切り・利確は指値の値段から a(直近60分の1分足の平均値幅)で決める。"""
import sys
from scalp1 import *
Y=[]
def B(*x): Y.append(('B',)+x)
def S(*x): Y.append(('S',)+x)
# (仮説, なぜ, 合図, 指値, 損切り, 利確, 取り消し, 待つ分, 尽きた, 最長の分, 決済の理由)
B('15分で10本分落ちている途中、さらに3本分下で待つ','投げの最後の成行は、板の薄い所まで一気に届く','(P(c,15)-c>10*a)&(P(P(c,15)-c,1)<=P(10*a,1))','c-3*a','c-7*a','c+a','c>P(MX(h,5),1)',6,'',12,'落ちる前の速さに戻る所=届いた。さらに4本分落ちれば崩れた。5分の高値を超えたら投げは済んでいる')
B('当日安値の少し下で待つ(安値が2時間守られた後)','損切りの売りが出る場所で受ける','(dl==P(dl,120))&(l<dl+4*a)&(P(l,1)>=P(dl+4*a,1))&(m>240)','dl-1.2*a','dl-4.5*a','dl+3*a','c>dl+9*a',30,'',20,'安値の内側3本分=届いた。4.5本分下=本物の割れ')
B('欧州開始の上抜けの後、開始前の範囲の上端で待つ','抜けを見送った人の買い指値が同じ所に並ぶ','(m>=605)&(m<690)&(c>P(MX(h,120),5)+2*a)&(P(c,5)<=P(MX(h,120),5))','P(MX(h,120),5)+.3*a','P(MX(h,120),5)-3*a','c+a','c>P(MX(h,120),5)+9*a',25,'',30,'抜けの高さ=届いた。範囲の中へ3本分=崩れた')
B('上げの3波目で、2波目の頂点で待つ','前の頂点で利確した人が買い直す','(c>P(MX(h,40),8)+2*a)&(P(MX(h,40),8)>P(MX(h,40),50)+2*a)&(P(c,8)<=P(MX(h,40),8))','P(MX(h,40),8)','P(MX(h,40),8)-3.5*a','c','c<P(MN(l,20),1)',20,'c<e200',25,'出た時の高さ=届いた。頂点の3.5本分下=崩れた')
B('平均コストから上へ離れた後、平均コストで待つ','当日の買い手が同じ値段で買い増す','(MN(c-vw,45)>3*a)&(c-vw<6*a)&(P(c-vw,1)>=P(6*a,1))','vw+.3*a','vw-3*a','vw+4.5*a','c<vw-a',30,'',30,'4.5本分上=届いた。平均コストの3本分下=崩れた')
B('米国株の開始の5分で下へ振れた時、開始値の6本分下で待つ','開始の注文の偏りは一度きり','(m==991)&(c<P(o,1))','P(o,1)-6*a','P(o,1)-11*a','P(o,1)-1.5*a','c>P(o,1)+4*a',12,'',20,'開始値の近く=届いた。11本分下=偏りではない')
B('ロンドン値決めの3分前、売りが続く中で2.5本分下に待つ','値決めの成行は時刻が決まっている','(m==1017)&(c<P(c,10)-1.5*a)','c-2.5*a','c-6.5*a','c+.5*a','',7,'',20,'売りの始まりの近く=届いた。6.5本分下=別の売り')
B('10$刻みの0.2$上で待つ(10分前より下げて近づく)','丸い値段の買い指値の一番前に並ぶ','(c-np.floor(c/10)*10<3*a)&(c-np.floor(c/10)*10>.8*a)&(P(c,10)>c+3*a)','np.floor(c/10)*10+.2','np.floor(c/10)*10-3*a','np.floor(c/10)*10+3.5*a','c>np.floor(c/10)*10+7*a',15,'',20,'3.5本分上=届いた。3本分下=崩れた')
B('大きな陽線の後、その足の半分で待つ','陽線に乗れなかった人が半値で買う','(b>3.5*a)&(tv>2)&(c>h-.25*(h-l))','(o+c)/2','o-.4*a','h','c<o',8,'',15,'足の高値=届いた。始値の下=買いが全部消えた')
B('東京の昼(静かな時間)に、1時間の下端で待つ','参加者が少なく、範囲の外へ押す人がいない','(m>=330)&(m<480)&(MX(h,60)-MN(l,60)<8*a)&(c<MN(l,60)+2.5*a)&(c>MN(l,60)+a)','MN(l,60)+.4','MN(l,60)-2.5*a','(MX(h,60)+MN(l,60))/2','m>=560',20,'',40,'範囲の真ん中=届いた。下端の外=崩れた')
S('8分で9本分上げた途中、さらに3.5本分上で待つ','最後に飛び乗る成行買いの相手をする','(c-P(c,8)>9*a)&(P(c-P(c,8),1)<=P(9*a,1))','c+3.5*a','c+8*a','c-1.5*a','c<P(MN(l,4),1)',5,'',10,'飛び乗った人の損が始まる所=届いた。さらに伸びれば崩れた')
S('前日から見た当日高値の1.5本分上で待つ(高値が90分守られた後)','高値の上の買い戻しは一度で終わる','(dh==P(dh,90))&(h>dh-4*a)&(P(h,1)<=P(dh-4*a,1))&(m>300)','dh+1.5*a','dh+5*a','dh-3*a','c<dh-9*a',25,'',18,'高値の内側=届いた。5本分上=本物の抜け')
S('当日の平均コストの下で2時間続いた後、平均コストで待つ','捕まった買い手が、損のない値段で手放す','(MX(c-vw,120)<-1.5*a)&(vw-c<5*a)&(P(vw-c,1)>=P(5*a,1))','vw-.3','vw+3*a','vw-5*a','c<vw-12*a',30,'',35,'5本分下=届いた。平均コストの3本分上=買い手が手放さない')
S('下げの戻りが、落ち始めの足の始値へ来るのを待つ','そこで買って捕まった人が最も多い','(P(b,6)<-3*a)&(P(tv,6)>2)&(c<P(o,6)-2.5*a)&(MX(h,5)<P(o,6)-a)','P(o,6)-.4*a','P(h,6)+1.5*a','P(o,6)-5*a','c<P(o,6)-10*a',25,'',25,'5本分下=届いた。始まりの足の高値超え=崩れた')
S('米国の引け前1時間、当日高値の1本分下で待つ','日計りの買い手が引けまでに高い所で降りる','(m>=1260)&(m<1330)&(dh-c<6*a)&(dh-c>2.5*a)&(dh==P(dh,30))','dh-a','dh+2.5*a','dh-6*a','m>=1375',30,'',40,'5本分下=届いた。高値の上=崩れた')
S('急落の後、落ち幅の4割の戻りで待つ','半値まで待てない人から先に売る','(P(MX(h,12),1)-l>9*a)&(l<=MN(l,30))&(c<l+2*a)','l+.4*(P(MX(h,12),1)-l)','l+.75*(P(MX(h,12),1)-l)','l','c<l-4*a',15,'',20,'安値=届いた。7割5分の戻り=急落が取り消された')
S('50$刻みの0.5$下で待つ','大きな節目には利確の売りが前もって並ぶ','(np.ceil(c/50)*50-c<5*a)&(np.ceil(c/50)*50-c>1.5*a)&(P(np.ceil(c/50)*50-c,30)>8*a)','np.ceil(c/50)*50-.5','np.ceil(c/50)*50+3.5*a','np.ceil(c/50)*50-5*a','c<np.ceil(c/50)*50-12*a',30,'',30,'5本分下=届いた。節目の3.5本分上=売りが食われた')
S('中国の開始30分の上げの後、その高値で待つ','実需の開始の買いは続かない','(m==270)&(c>P(o,30)+2*a)&(c<MX(h,30)-.5*a)','MX(h,30)','MX(h,30)+3*a','(MX(h,30)+P(o,30))/2','c<P(o,30)',40,'',45,'上げの半分=届いた。高値の3本分上=買いが続いた')
S('出来高が細る中でじりじり上げた時、2本分上で待つ','売り板が薄いだけの上げは、最後に跳ねて終わる','(c-P(c,30)>4*a)&(AV(tv,30)<.8)&(MX(h-l,30)<2.2*a)&(h>=MX(h,30))','c+2*a','c+5.5*a','c-3*a','c<P(MN(l,10),1)',15,'',30,'跳ねる前の下=届いた。5.5本分上=本物の買い')
S('欧州の引け(18:30)前、欧州時間の高値の手前で待つ','欧州の買い手が引けの前に利確の売りを並べる','(m>=1065)&(m<1105)&(c>do+5*a)&(MX(h,400)-c<5*a)&(MX(h,400)-c>1.5*a)','MX(h,400)-.7*a','MX(h,400)+2.8*a','MX(h,400)-6*a','m>=1115',25,'',40,'5本分下=届いた。高値の上=崩れた')
@njit(cache=True)
def playl(o,h,l,c,sg,g,LP,ST,TP,CX,wait,FL,mx,dm,nd,no,z4,dl,sp,sl_,thr,fe):
    T=[];D=np.zeros(nd);free=0;n=len(o);cn=np.zeros(4)
    for j in range(len(sg)):
        if not sg[j]: continue
        cn[0]+=1
        if j+1+dl<free: cn[1]+=1;continue
        L=LP[j];R=g*(L-ST[j])
        if not(R>.1) or not(g*(TP[j]-L)>0) or g*(c[j]-L)<=0: cn[3]+=1;continue
        i=-1
        for q in range(j+1+dl,min(j+1+dl+wait,n-1)):
            if q>j+1 and CX[q-1]: break
            if no[q] or z4[q]: continue
            if (l[q]+sp<=L-thr if g>0 else h[q]>=L+thr): i=q;break
        if i<0: cn[2]+=1;free=min(q+1,n);continue
        e=min(L,o[i]+sp) if g>0 else max(L,o[i]);st=ST[j];tp=TP[j];k=i;R=g*(e-st)
        if R<=.05: e=st+g*.05;R=.05
        while True:
            if k>i and (FL[k-1] or k-i>=mx): x=o[k]+(-sl_ if g>0 else sp+sl_);w=3.;break
            if (l[k]<=st if g>0 else h[k]+sp>=st): x=((min(o[k],st) if g>0 else max(o[k]+sp,st)) if k>i else st)-g*sl_;w=1.;break
            if k>i and (h[k]>=tp if g>0 else l[k]+sp<=tp): x=tp;w=4.;break
            if k==n-1: x=c[k];w=5.;break
            k+=1
        R0=g*(L-ST[j])
        if dm[k]>=0: D[dm[k]]+=g*(x-e)/R0
        T.append((float(g),i,k,e,x,R0,w,g*(tp-e)));free=k+1
    return T,D,cn
W2=[]
for x in Y:
    v=lambda s:np.zeros(n) if s=='' else np.asarray(np.broadcast_to(eval(s,dict(F)),n),float);q=lambda s:np.nan_to_num(v(s))>0
    W2.append((q(x[3]),v(x[4]),v(x[5]),v(x[6]),q(x[7]),x[8],q(x[9]),x[10]))
def shl(j,d):
    sg,L,st,tp,cx,wt,fl,mx=W2[j];q=np.flatnonzero(sg);tg=tv_[q]+np.timedelta64(d,'D');k=np.searchsorted(tv_,tg);ok=k<n;q,k,tg=q[ok],k[ok],tg[ok];ok=tv_[k]==tg;q,k=q[ok],k[ok];s2=np.zeros(n,bool);s2[k]=True;r=F['a'][k]/F['a'][q];out=[s2]
    for z in(L,st,tp): a_=np.full(n,np.nan);a_[k]=c[k]+(z[q]-c[q])*r;out.append(a_)
    return (*out,np.zeros(n,bool),wt,fl,mx)   # 取り消しは水準を使うので、ずらしでは外す
def oneL(j,dl=0,sp=.3,sl_=.05,thr=0.,w=None):
    sg,L,st,tp,cx,wt,fl,mx=w or W2[j];T,D,cn=playl(o,h,l,c,sg,1 if Y[j][0]=='B' else -1,L,st,tp,cx,wt,fl,mx,dm,ND,no,Z4,dl,sp,sl_,thr,0);T=pd.DataFrame(T,columns='側 i k 入 出 R 理由 幅'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D,cn
if __name__=='__main__':
    if '--count' in sys.argv:
        for j,x in enumerate(Y): T,_,cn=oneL(j);print(x[0],x[1][:34],'合図/保有中/約定せず/不成立',cn.astype(int).tolist(),'約定',len(T),'年',T.groupby(t[T.i].year).size().tolist(),'保有分 中央',(T.k-T.i).median(),'最長',(T.k-T.i).max(),'同じ1分%',round((T.k==T.i).mean()*100),'損切り/利確$',round(T.R.median(),2),round(T.幅.median(),2),T.理由.value_counts().sort_index().to_dict())
        sys.exit()
    NJ=range(len(Y));A=[oneL(j) for j in NJ];Z=[oneL(j,0,0.,0.) for j in NJ];TH=[oneL(j,0,.3,.05,.1) for j in NJ];A1=[oneL(j,1) for j in NJ];SH=[[oneL(j,w=shl(j,7*k))[0].損益.mean() for k in range(1,12)] for j in NJ]
    H=user_h4.run()[1];mon=lambda D:pd.Series(D,DS).loc['2023-03-01':].groupby(lambda q:q.to_period('M')).sum();bad=mon(H)<0;yr=lambda T:[round(float(T.損益[t[T.i].year==y].mean()),2) for y in(2023,2024,2025)]
    for j,x in enumerate(Y):
        T=A[j][0];w=T.損益>0;a=T.損益.mean();print(x[0],x[1],f'| {len(T)}回 勝率{w.mean()*100:.0f}% pips {T.損益[w].mean()*10:+.0f}/{T.損益[~w].mean()*10:+.0f} 1回$ {a:+.2f} 費用0 {Z[j][0].損益.mean():+.2f} 突き抜け0.1$ {TH[j][0].損益.mean():+.2f} 1分遅れ {A1[j][0].損益.mean():+.2f} 年別',yr(T),'合計R',round(A[j][1].sum(),1),'日ずらし11中 実際以上',sum(q>=a for q in SH[j]))
    nz=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':]
    for c_,nm in(('B','買い'),('S','売り'),('BS','全部')):
        J=[j for j,x in enumerate(Y) if x[0] in c_]
        for G,gn in((A,'指定の費用'),(TH,'突き抜け0.1$'),(Z,'費用0')):
            D=sum(G[j][1] for j in J);T=pd.concat([G[j][0] for j in J]);m_=mon(D);b_=why.brief(nz(D));w=T.損益>0;print(nm,gn,f'{len(T)}回 勝率{w.mean()*100:.1f}% 合計R {D.sum():+.0f} 1回$ {T.損益.mean():+.3f}',yr(T),'シャープ',round(float(b_['シャープ']),2),'マイナス月',int((m_<0).sum()),'/',len(m_),'| H4が負けた月の平均R',round(m_[bad].mean(),1),'他の月',round(m_[~bad].mean(),1))
        print('  gate',why.gate(nz(sum(A[j][1] for j in J)),nz(sum(A1[j][1] for j in J)))['候補'])
    q=pd.concat([A[j][0].assign(向き='買' if x[0]=='B' else '売',考え方=x[1][:16]) for j,x in enumerate(Y)]);q['d']=t[q.i].normalize();q['時']=t[q.i].hour;q['pips']=q.損益*10;q['費用']=.35/q.R;q['決済']=q.理由.map({1.:1,3.:2,4.:2,5.:3}).astype(int);q['R']=q.損益/q.R
    Q=pd.DataFrame({f'{x[0]}{j}':A[j][1] for j,x in enumerate(Y)},DS);g=lambda s:Q[[k for k in Q if k[0] in s]]
    why.write('scalp2',[why.report(a_,why.norm_(g(b_).sum(axis=1)),g(b_),q[q.向き.isin(d_)]) for a_,b_,d_ in(('指値のスキャルピング買い10本','B',['買']),('売り10本','S',['売']),('全部','BS',['買','売']))],' scalp2.py。1分足、指値で入る。')
