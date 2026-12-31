"""T048 ユーザー提示: 陽線の後に買い、陰線の後に売り。前回の建値から間隔ぶん動いた時だけ追加。買いと売りは独立。平均利確か、最も不利な建玉の一部決済。日次目標、含み損で新規停止。--count は損益を見ない。
指定がなくClaudeが置いた値: M15、間隔5$、利確5$、等ロット、日次目標=資金0.5%(届いたら次のUTC0時まで休む)、含み損の停止=資金3%。損切りは指定にない(cut は指定外の比較用)。足すのは R14 と N16 だけ。
約定: 買い 始値+.35、利確はBidが届いた値、成行決済 -.05/売り 始値-.05、利確はAskが届いた値、成行決済 Ask+.05。1分の中では、含み損の最悪を先に見てから利確を見る。"""
from user_ch import *
V=15000.;C0=1e7;i0=int(np.flatnonzero(dm>=0)[0]);iz=int(np.flatnonzero(dm>=0)[-1])+1
@njit(cache=True)
def ext(P,Lz,m,s,st):
    a=0;b=0
    for j in range(1,m):
        if s*(P[j]-P[a])>0: a=j      # 最も不利(買いは最も高い建値)
        if s*(P[j]-P[b])<0: b=j      # 最も有利
    w=min(st,Lz[a]);return a,b,(P[a]*w+P[b]*Lz[b])/(w+Lz[b]),w
@njit(cache=True)
def grid(o,h,l,c,bn,bc,no,newd,newm,i0,iz,sp,sl_,gap,tp,lot0,mult,maxl,both,part,day,flt,cut,cd,side,lim,V,C0):
    """gap,tp=足ごとの$。both: 1=どちらへ動いても追加 0=逆行だけ。part: 0=平均利確 1=一部決済。cd: 1=足の向きどおり 0=向きを見ない -1=逆。lim: 1=失格と月初の戻しあり 0=資金無限(中身を見るため)"""
    M=120000;P=np.zeros((2,M));Z=np.zeros((2,M));I=np.zeros((2,M),np.int64);m=np.zeros(2,np.int64);last=np.zeros(2);SG=(1,-1);T=[];B=C0;day0=C0;m0=C0;rest=False;MR=[];DE=[]
    wf=0.;wd=0.;lo=C0;mxn=0;mxl=0.;cn=np.zeros(6);why_=0;kk=iz;A=np.zeros(2);W=np.zeros(2);lv=np.zeros(2);dirty=[True,True];tpv=np.zeros(2);fl_min=0.;hi=C0;ddm=0.
    for k in range(i0,iz):
        fo=0.
        for q in range(2):
            if m[q]: fo+=SG[q]*(o[k]+(sp if q else 0.)-A[q])*W[q]*V
        if newm[k] and k>i0:
            E=B+fo;MR.append(E/m0-1 if lim else (E-m0)/C0)
            if lim and E>=1.1*C0: B-=E-C0;E=C0;hi=C0
            m0=E
        if newd[k] or k==i0: day0=B+fo;DE.append(day0);rest=False
        # 建てる
        b=bn[k]
        if b>=0 and bc[b]!=0:
            for q in range(2):
                if side!=0 and side!=SG[q]: continue
                if cd!=0 and bc[b]*cd!=SG[q]: continue
                e=o[k]+sp+sl_ if q==0 else o[k]-sl_
                if m[q]:
                    dv=e-last[q]
                    if (abs(dv) if both else -SG[q]*dv)<gap[b]: cn[1]+=1;continue
                cn[0]+=1
                if no[k]: cn[2]+=1;continue
                if rest: cn[3]+=1;continue
                if flt>0 and -fo>=flt: cn[4]+=1;continue
                if m[q]>=M: raise ValueError('建玉の枠を超えた')
                z=lot0
                if m[q] and mult!=1.: z=max(lot0,np.floor(lot0*mult**m[q]/.01+1e-6)*.01)
                z=min(z,maxl);j=m[q];P[q,j]=e;Z[q,j]=z;I[q,j]=k;m[q]+=1;A[q]=(A[q]*W[q]+e*z)/(W[q]+z);W[q]+=z;last[q]=e;tpv[q]=tp[b];dirty[q]=True;cn[5]+=1
        n_=m[0]+m[1]
        if n_==0:
            hi=max(hi,B);continue
        mxn=max(mxn,n_);mxl=max(mxl,W[0]+W[1])
        # 含み損の最悪
        f1=0.;f2=0.;f0=0.
        for q in range(2):
            if m[q]: a=sp if q else 0.;f1+=SG[q]*(l[k]+a-A[q])*W[q]*V;f2+=SG[q]*(h[k]+a-A[q])*W[q]*V;f0+=SG[q]*(o[k]+a-A[q])*W[q]*V
        f=min(f1,f2);wf=min(wf,f);E=B+f;lo=min(lo,E);wd=max(wd,1-E/day0);ddm=max(ddm,1-E/hi if lim else (hi-E)/C0)
        if lim and (E<day0*.95 or E<.9*C0): why_=1 if E<day0*.95 else 2;kk=k;break
        allx=0;px=0.
        if cut>0 and f<=-cut:
            net=(W[0]-W[1])*V;allx=4;px=o[k]
            if f0>-cut and net!=0.: px=o[k]+(-cut-f0)/net
        if allx==0:
            for q in range(2):
                while m[q]:
                    if dirty[q]:
                        lv[q]=A[q]+SG[q]*tpv[q]
                        if part and m[q]>1: lv[q]=ext(P[q],Z[q],m[q],SG[q],lot0)[2]+SG[q]*tpv[q]
                        dirty[q]=False
                    if not (h[k]>=lv[q] if q==0 else l[k]+sp<=lv[q]): break
                    x=lv[q]
                    if part and m[q]>1:
                        a,b_,_,w=ext(P[q],Z[q],m[q],SG[q],lot0)
                        for j,zz in((a,w),(b_,Z[q,b_])): T.append((SG[q],I[q,j],k,P[q,j],x,zz,2));B+=SG[q]*(x-P[q,j])*zz*V;Z[q,j]-=zz
                        j=0
                        for r in range(m[q]):
                            if Z[q,r]>1e-9: P[q,j]=P[q,r];Z[q,j]=Z[q,r];I[q,j]=I[q,r];j+=1
                        m[q]=j;W[q]=Z[q,:j].sum();A[q]=(P[q,:j]*Z[q,:j]).sum()/W[q] if j else 0.;dirty[q]=True
                    else:
                        for j in range(m[q]): T.append((SG[q],I[q,j],k,P[q,j],x,Z[q,j],1));B+=SG[q]*(x-P[q,j])*Z[q,j]*V
                        m[q]=0;W[q]=0.;A[q]=0.;dirty[q]=True
            f=0.
            for q in range(2):
                if m[q]: f+=SG[q]*(c[k]+(sp if q else 0.)-A[q])*W[q]*V
            hi=max(hi,B+f)
            if day>0 and not rest and B+f-day0>=day: rest=True;allx=3;px=c[k]
        if k==iz-1: allx=5;px=c[k]
        if allx:
            for q in range(2):
                x=px-sl_ if q==0 else px+sp+sl_
                for j in range(m[q]): T.append((SG[q],I[q,j],k,P[q,j],x,Z[q,j],allx));B+=SG[q]*(x-P[q,j])*Z[q,j]*V
                m[q]=0;W[q]=0.;A[q]=0.;dirty[q]=True
    if why_==0: MR.append(B/m0-1 if lim else (B-m0)/C0)
    return T,np.array(MR),np.array(DE),np.array([wf,wd,lo,float(mxn),mxl,float(why_),float(kk),B,ddm]),cn
TF={'M5':'5min','M15':'15min','H1':'1h','H4':'4h'};QB={}
for a_,r_ in TF.items():
    q=bars(r_);nx=q.nx.values;en=np.where(nx<n,ENT[np.minimum(nx,n-1)],n+9);bn=np.full(n,-1);ok=en<n;bn[en[ok]]=np.flatnonzero(ok);pc=q.c.shift();QB[a_]=(bn,np.sign((q.c-q.o).values),(np.maximum(q.h,pc)-np.minimum(q.l,pc)).rolling(20).mean().bfill().values,len(q))
def run(tf='M15',gap=5.,tp=5.,lot=.01,mult=1.,maxl=30.,both=1,part=0,day=.005,flt=.03,cut=0.,cd=1,side=0,lim=1,sp=.3,sl_=.05,atr=False,i1=None):
    bn,bc,at,m=QB[tf];g=at*gap if atr else np.full(m,gap);p=at*tp if atr else np.full(m,tp)
    T,MR,DE,S,cn=grid(o,h,l,c,bn,bc,no,newd,newm,i0,i1 or iz,sp,sl_,g,p,lot,mult,maxl,both,part,day*C0,flt*C0,cut*C0,cd,side,lim,V,C0)
    T=pd.DataFrame(T,columns='側 i k 入 出 lot 理由'.split());T['損益']=T.側*(T.出-T.入);T['円']=T.損益*T.lot*V;return T,MR,DE,dict(最大含み損=S[0],日次=S[1],最低=S[2],最大本数=int(S[3]),最大lot=S[4],失格=int(S[5]),k=int(S[6]),残高=S[7],DD=S[8]),cn
con=lambda b:int((b[1:]&b[:-1]).sum())
def inf(nm,**a):
    T,MR,DE,S,cn=run(**{**a,'lim':0});w=T.損益>0;d=np.diff(np.r_[DE,C0+T.円.sum()]);y=T.groupby(t[T.k].year).円.sum();sh=d.mean()/(d.std() or 1)*252**.5
    print(f'{nm} | {len(T)}本 勝率{w.mean()*100:.1f}% pips勝/負{T.損益[w].mean()*10:.0f}/{T.損益[~w].mean()*10 if (~w).any() else 0:.0f} PF{T.円[w].sum()/-T.円[~w].sum() if (~w).any() else 9:.2f} 年別万円{[float(round(y.get(z,0)/1e4,1)) for z in(2023,2024,2025)]} 計{T.円.sum()/1e4:.1f} 買/売{T.円[T.側>0].sum()/1e4:.1f}/{T.円[T.側<0].sum()/1e4:.1f} 最大含み損{S["最大含み損"]/1e4:.1f} DD{S["DD"]*C0/1e4:.1f} 計/DD{T.円.sum()/C0/max(S["DD"],1e-9):.2f} シャープ{sh:.2f} マイナス月{int((MR<0).sum())} 最大本数{S["最大本数"]} 保有h平均{((T.k-T.i)/60).mean():.0f}');return T,MR,S
def acc(nm,**a):
    T,MR,DE,S,cn=run(**a);f=S['失格'];m=MR;q=m<0;z=(m>=0)&(m<.01)
    print(f'{nm} | {["完走","失格 日次5%","失格 全体10%"][f]} {str(t[min(S["k"],n-1)])[:10]} 月{len(m)} 2%達成{int((m>=.02).sum())} マイナス{int(q.sum())} 連続{con(q)} 0.x%連続{con(z)} 月平均{m.mean()*100 if len(m) else 0:.2f}% 1日最大損失{S["日次"]*100:.1f}% 最低資金{(S["最低"]/C0-1)*100:.1f}% 最大含み損{S["最大含み損"]/1e4:.0f}万円 最大lot{S["最大lot"]:.2f}');return S
if __name__=='__main__':
    if '--count' in sys.argv:
        for tf in TF:
            for b in(1,0):
                T,MR,DE,S,cn=run(tf,both=b,lim=0,day=0,flt=0);hr=(T.k-T.i)/60;print(tf,'両方向' if b else '逆行だけ','合図(間隔OK/間隔で見送り/指標/休み/含み損/約定)',cn.astype(int).tolist(),'最大本数',S['最大本数'],'期末に残った本数',int((T.理由==5).sum()),'保有h 中央/最長',round(hr.median(),1),round(hr.max()),'1分以内で終わる割合%',round((T.i==T.k).mean()*100,1))
        T,MR,DE,S,cn=run(lim=0);print('主の値(目標・停止あり)',cn.astype(int).tolist(),'理由 平均利確1/一部2/日次目標3/期末5',T.理由.value_counts().to_dict());sys.exit()
