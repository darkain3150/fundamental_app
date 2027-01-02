"""237巡目: 模擬の注文部分。MT5 へは何も送らない。Broker=業者の模擬、Exec=注文を出す側(状態は JSON の文字列だけが再起動で残る)。値段は千分の一ドル、損益は初期資金の%"""
import os,json,numpy as np
LATE=int(os.environ.get("LATE","9000"));WAIT=int(os.environ.get("WAIT","65000"));TIGHT=os.environ.get("TIGHT","1")=="1"   # 遅れて成立する最大の遅れ、持ち高の注文の応答がない時に待つ長さ、増やす前に守りを狭めるか
K=15e-5
class Broker:
    """持ち高は1つ(ネッティング)。注文は届いてから成立し、上下の注文は業者側で働く"""
    def __init__(s): s.bal=100.;s.L=0.;s.p=0.;s.sl=s.tp=0.;s.top=0;s.q=[];s.short=0;s.hits=0;s.deals=0;s.m=s.h=0.;s.T=0
    def px(s): return s.m-(1. if s.L>0 else -1.)*(s.h+50)
    def eq(s): return s.bal+(s.L*(s.px()-s.p)*K if s.L else 0.)
    def deal(s,d):
        new=round(s.L+d,2);sd=1. if s.L>0 else -1.;keep=sd*min(abs(s.L),abs(new)) if new*s.L>0 else 0.
        if s.L:
            if abs(keep)<abs(s.L): s.short+=s.T-s.top<6000 and keep==0
            s.bal+=(s.L-keep)*(s.px()-s.p)*K
        add=new-keep
        if abs(add)>1e-9: e=1. if add>0 else -1.;x=s.m+e*(s.h+50);s.p=(s.p*abs(keep)+x*abs(add))/abs(new);s.top=s.T
        if keep==0: s.sl=s.tp=0.
        s.L=new;s.deals+=1
    def tick(s,T,m,h):
        s.T=T;s.m=m;s.h=h
        if s.q:
            for a in [a for a in s.q if a[0]<=T]:
                s.q.remove(a)
                if a[1]=='deal': s.deal(a[2])
                elif s.L*a[4]>0: s.sl,s.tp=a[2],a[3]                       # 向きが変わっていれば業者が拒否する
        if s.L and s.sl:
            sd=1. if s.L>0 else -1.;x=s.px()
            if (x-s.sl)*sd<=0 or (x-s.tp)*sd>=0: s.hits+=1;s.deal(-s.L)
class Exec:
    def __init__(s,C,br,rng,fail): s.C=C;s.b=br;s.r=rng;s.fail=fail;s.disk=None;s.boot()
    def boot(s):
        s.busy=0;s.z=json.loads(s.disk) if s.disk else dict(day=-1,basis=0.,mult=1.,stop=0,seal=9,reason=0,g0=100.,frm=0.,to=0.,slot=0,placed=0,want=0.,ls=0,hold=0,last=0.,done=0,rest=-1)
    def save(s): s.disk=json.dumps(s.z)
    def send(s,T,*a):
        """3つの失敗: 拒否/応答も成立もなし/応答はないが成立。応答がない時は10秒待ってから業者の持ち高を読み直す"""
        u=s.r.random()
        if u>=s.fail: s.b.q.append((T+300,)+a);s.busy=T+300;return
        k=int(u/s.fail*3)
        if k==2: s.b.q.append((T+300+int(s.r.random()*LATE),)+a)
        s.busy=T+(300 if k==0 else 10000)
        if k and a[0]=="deal": s.z["hold"]=T+WAIT;s.save()                  # 後から成立するかもしれない間は、次の持ち高の注文を出さない(守りの注文は出す)
    def levels(s,E,px,L):
        C=s.C;z=s.z;sd=1. if L>0 else -1.;grp=E-z['g0'];lo=max(z['basis']*C[5],C[6],E*C[4],E-C[7]-grp);u=abs(L)*K;return px-sd*(E-lo)/u,px+sd*(lo/C[8]-E)/u
    def step(s,T,k5,w,st,lim):
        """通信がある時だけ呼ばれる。1回に送るのは1つ。順番: 状態の照合→閉じる→守り→持ち高"""
        if T<s.busy: return
        z=s.z;b=s.b;L=b.L;E=b.eq();C=s.C;D=T//86400000
        if D!=z['day']:
            z['basis']=E if z['day']<0 else (z['last'] if T-z.get('lt',0)<600000 or D-z['day']>1 else max(z['last'],E));z['day']=D;z['stop']=0;m=min(1.,max(0.,(E-93)/7));z['mult']=min(m,.5) if E>106 else m;s.save()
        z['last']=E;z['lt']=T
        if T-z['ls']>60000: z['ls']=T;s.save()
        if L==0 and z['reason']:
            r=z['reason'];z['reason']=0
            if r==2: z['stop']=1;z['seal']=9
            elif r==3: z['seal']=1. if z['frm']>0 else -1.
            else: z['done']=1
            z['frm']=z['to']=0.;s.save()
            if z['done']: return
        elif L==0 and z['frm']!=0 and z['to']!=0: z['stop']=1;z['seal']=9;z['frm']=z['to']=0.;s.save()      # 業者側の注文で閉じた
        elif L!=0 and L==z['to'] and z['frm']!=L:
            if z['frm']*L<0: z['g0']=b.bal
            z['frm']=L;s.save()                                         # 前に出した注文が成立した
        if z['rest']==D: return
        sd=1. if L>0 else -1.;px=b.px() if L else 0.;aged=T-b.top>=6000
        if L and aged and not z['reason']:
            r=1 if E>=C[3] else 2 if E<=z['basis']*C[2] else 3 if E-z['g0']<=C[1] else 0
            if r: z['reason']=r;z['frm']=L;z['to']=0.;s.save()
        if z['reason']:
            if L and aged and T>=z['hold']: s.send(T,'deal',-L)
            return
        if L and aged and (b.sl==0 or z['placed']!=max(k5,b.top) or abs(b.sl-z['want'])>1e-6):   # 置けたかは業者側の値で確かめる
            a=s.levels(E,px,sd*max(abs(L),abs(z['to']) if T<z['hold'] and z['to']*L>0 else 0.));z['placed']=max(k5,b.top);z['want']=a[0];s.send(T,'sltp',*a,sd);return
        if z['slot']==k5 or w is None or T<max(k5,z['hold']): return
        g=0. if w==0 else(1. if w>0 else -1.)
        if g!=z['seal']: z['seal']=9
        tg=g*min(30.,np.floor(abs(w)*C[0]*z['mult']/K*100+1e-9)/100) if z['stop']==0 and z['seal']==9 else 0.
        if st: tg=0. if tg*L<=0 else sd*min(abs(tg),abs(L))
        if 2*b.h>=lim and (abs(tg)>abs(L) or tg*L<0):
            if tg*L>=0: return
            tg=0.
        tg=round(float(tg),2)
        if tg==L: z['slot']=k5;s.save();return
        if L and not aged: return
        if TIGHT and L and b.sl and tg*L>0 and abs(tg)>abs(L):                          # 増やす前に、増やした後の大きさに合わせて守りを狭める
            a=s.levels(E,px,tg)
            if (a[0]-b.sl)*sd>abs(px)*2e-4: z['want']=a[0];s.send(T,'sltp',*a,sd);return
        if L==0: z['g0']=b.bal
        z['frm']=L;z['to']=tg;s.save();s.send(T,'deal',round(tg-L,2))

def run(t,A,Bd,lim,P,ms,w,st,nt,rt,C,fail,cut,kill,seed):
    """lim: ティックごとの見送りの線。cut・kill: 1日あたりの切断・再起動の回数"""
    rng=np.random.default_rng(seed);b=Broker();e=Exec(C,b,rng,fail);m=((A+Bd)/2).tolist();h=(np.maximum(A-Bd,P)/2).tolist();days=(t[-1]-t[0])/864e5;ev=[]
    for _ in range(rng.poisson(cut*days)): a=rng.uniform(t[0],t[-1]);ev.append((a,a+rng.exponential(300000),0))
    for _ in range(rng.poisson(kill*days)): a=rng.uniform(t[0],t[-1]);ev.append((a,a+60000,1))
    ev.sort();i0=0;off=0;j=int(np.searchsorted(ms,t[0]//300000*300000))-1;k0=-1;R=dict(守りなし=0.,守り不足=0.,守りなし最長=0.,守り不足最長=0.,二重=0,日次全体=0,最低=100.,最悪日=0.,群=0.,到達=0);day=-1;ba=100.;le=100.;un=wk=0.;T0=t[0];g0=100.;pL=0.;tot=0.;x=w.tolist();sb=st.tolist()
    for T,mm,hh,lm in zip(t.tolist(),m,h,lim.tolist()):
        k5=T//300000*300000;dt=min(T-T0,5000);T0=T
        if k5!=k0:
            while j+1<len(ms) and ms[j+1]<=k5: j+=1
            k0=k5
            if ms[j]==k5 and nt[j]>0 and b.L>0: b.bal-=b.L*b.m*K*nt[j]*rt[j]/36500
        b.tick(T,mm,hh);L=b.L;E=b.eq();D=T//86400000
        if D!=day: ba=le if day>=0 else E;day=D
        le=E;R['最低']=min(R['最低'],E);R['最悪日']=min(R['最悪日'],E/ba-1);R['日次全体']+=E<.95*ba or E<90
        if L!=pL:
            if L*pL<=0: g0=b.bal
            z=e.z;R['二重']+=L!=0 and abs(L-z['to'])>1e-6 and abs(L-z['frm'])>1e-6;pL=L
        if L: R['群']=min(R['群'],E-g0)
        while i0<len(ev) and ev[i0][0]<=T:
            off=max(off,ev[i0][1])
            if ev[i0][2]: e.boot()
            i0+=1
        up=T>=off
        if up: e.step(T,k5,x[j] if ms[j]==k5 else None,sb[j],lm)
        a=b.L!=0 and T-b.top>=6000 and up;v=a and b.sl==0;un=un+dt if v else 0.;R['守りなし']+=dt*v;R['守りなし最長']=max(R['守りなし最長'],un)
        if a and b.sl:
            sd=1. if b.L>0 else -1.;q=E+b.L*(b.sl-b.px())*K;v=q<.95*ba or q<90
        else: v=False
        wk=wk+dt if v else 0.;R['守り不足']+=dt*v;R['守り不足最長']=max(R['守り不足最長'],wk)
        if e.z['done'] and b.L==0: tot+=b.bal-100;R['到達']+=1;b.bal=100.;ba=le=g0=100.;e.disk=None;e.boot();e.z['rest']=D;e.z['day']=-1
    for k in('守りなし','守り不足','守りなし最長','守り不足最長'): R[k]=round(R[k]/1000,1)
    return dict(累計=round(tot+b.eq()-100,3),**{k:round(float(v),4) for k,v in R.items()},六秒=int(b.short),注文に届いた=b.hits,成立=b.deals)
