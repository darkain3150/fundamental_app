"""T010 箱の組み立てと計算。box.py count=損益を見ない本数の確認 / box.py run=計算して保存。"""
import sys,re,pickle,time
from feat import *
from logics import L,SC,K
BX='box.pkl' if TF==15 else f'box{TF}.pkl'
def ev(x,F):
    q={'P':P,'up':up,'dn':dn,'rm':rm,'recent':recent,'np':np,'abs':np.abs,'maximum':np.maximum,'minimum':np.minimum,'__builtins__':{}};q.update({k:v for k,v in F.items() if k!='t'});return eval(x,q)
def inspect():
    """必須項目と、片側から片側を作っていないかの点検(F005)。"""
    for x in L:
        assert len(x)==11 and all(x[i] for i in(3,4,5,7,9,10)),('項目不足',x[3]);assert x[2] in K
        for q in re.split(r'\|',x[9]):
            if re.fullmatch(r'\s*\((ln|ny|cn|jt|evh|m)>=\d+\)\s*',q): raise SystemExit(f'時刻だけの決済: {x[3]} {q}')
    sw={'>':'<','<':'>','h':'l','l':'h'}
    def mir(e):   # 不等号と高安を入れ替え、符号と数値を落とした骨組み
        e=re.sub(r'\b(hh|ll)(\d+)',lambda m:('ll' if m[1]=='hh' else 'hh')+m[2],e);e=re.sub(r'\b(up|dn)\b',lambda m:'dn' if m[1]=='up' else 'up',e);e=re.sub(r'(s\d|Hs|Qs|d|a|n|L|p|pw|H|Q)?\b',lambda m:m[0],e)
        return re.sub(r'[<>]',lambda m:sw[m[0]],e)
    sk=lambda e:re.sub(r'[-+]?\.?\d+\.?\d*(?![a-z0-9])','#',re.sub(r'\s','',e)).replace('-','').replace('+','')
    b={(sk(x[5]),sk(x[9])):x[3] for x in L if x[0]=='B'};pair=[(b[sk(mir(x[5])),sk(mir(x[9]))],x[3]) for x in L if x[0]=='S' and (sk(mir(x[5])),sk(mir(x[9]))) in b]
    e1={sk(x[5]):x[3] for x in L if x[0]=='B'};half=[(e1[sk(mir(x[5]))],x[3]) for x in L if x[0]=='S' and sk(mir(x[5])) in e1]
    print('点検: 入口も決済も反転の組',pair,'/ 入口だけ反転の形になる組',half);assert not pair
@njit(cache=True)
def sim(o,h,l,bar,i0,sig,mode,opx,sd,trl,ex,sgn,last1,atr,cap=4.):
    """cap=損切り幅の上限(ATR)。sig=足の番号。mode 0成行 1指値 2逆指値。sd=損切り価格。1ロジック同時1本。"""
    T=[];free=0;n=len(o)
    for q in range(len(sig)):
        b=sig[q]
        if b+1>=len(i0): break
        i=i0[b+1]
        if i<free: continue
        le=last1[b]   # その日の最後の1分足
        if i>le-30: continue
        a=atr[b];st=sd[b]
        if mode==0: j=i;px=o[i]
        else:
            lim=opx[b];end=min(le-30,i+59);j=-1
            for k in range(i,end+1):
                bid=lim-.3 if sgn>0 else lim   # 買い注文はAskで約定
                if mode==1 and ((sgn>0 and l[k]+.3<=lim) or (sgn<0 and h[k]>=lim)): j=k;px=min(o[k]+.3,lim)-.3 if sgn>0 else max(o[k],lim);break
                if mode==2 and ((sgn>0 and h[k]+.3>=lim) or (sgn<0 and l[k]<=lim)): j=k;px=max(o[k]+.3,lim)-.3 if sgn>0 else min(o[k],lim);break
            if j<0: continue
        e=px+(.35 if sgn>0 else -.05);R=sgn*(e-st)
        if not (R>=max(.35*a,1.5) and R<=cap*a): continue
        why=0;mae=0.;mfe=0.;k=j;x=0.
        while True:
            if k>=le: x=o[k]+(-.05 if sgn>0 else .35);why=3;break
            if k>j and bar[k]!=bar[k-1]:
                g=bar[k]-1
                if g>b and ex[g]: x=o[k]+(-.05 if sgn>0 else .35);why=2;break
                t=trl[g]
                if g>b and t==t:
                    if sgn>0 and t>st: st=t
                    if sgn<0 and t+.3<st: st=t+.3
            if sgn>0:
                if l[k]<=st: x=min(o[k],st)-.05 if k>j else st-.05;why=1 if st<e-R+1e-9 else 4;break
                mfe=max(mfe,h[k]-e);mae=min(mae,l[k]-e)
            else:
                if h[k]+.3>=st: x=max(o[k]+.3,st)+.05 if k>j else st+.05;why=1 if st>e+R-1e-9 else 4;break
                mfe=max(mfe,e-l[k]-.3);mae=min(mae,e-h[k]-.3)
            k+=1
        T.append((b,j,k,sgn*(x-e),R,why,mfe/R,mae/R));free=k+1
    return T
class Box:
    def __init__(s,end='2025-12-31 23:59'):
        s.A=A=Data(end);s.F=F=feats(A);n=len(F['c']);m=F['m'];lb=pd.Series(F['i1']).groupby(F['day']).transform('max').values;s.last1=lb.astype(np.int64)
        s.ok=(m+TF<=1290)&(m+TF>=120)&~F['blk']&~np.isnan(F['a'])&~np.isnan(F['da']);u=F['um'];s.ok&=~((u<15)|(u>=22*60))
        s.sc={f:[(z[0],ev(z[1],F)&True,ev(z[2],F)&True,ev(z[3],F)&True) for z in v] for f,v in SC.items()}
        nan=np.full(n,np.nan);s.nan=nan;s.th=[]
        for x in L:
            md,opx=0,nan
            if x[6]: md=1 if x[6][0]=='L' else 2;opx=ev(x[6][2:],F)
            s.th.append(dict(sg=1 if x[0]=='B' else -1,f=x[1],k=x[2],nm=x[3],en=np.asarray(ev(x[5],F),bool)&s.ok,md=md,px=np.asarray(opx,float),st=np.asarray(ev(x[7],F),float),tr=np.asarray(ev(x[8],F),float) if x[8] else nan,ex=np.asarray(ev(x[9],F),bool)))
        s.y=pd.DatetimeIndex(F['t']).year.values
    def run(s,ti,si,sig=None,md=None,st=None):
        z=s.th[ti];q=s.sc[z['f']][si];F=s.F;A=s.A;sig=np.flatnonzero(z['en']&q[1]) if sig is None else sig
        r=sim(A.o,A.h,A.l,F['bar'],F['i0'],sig,z['md'] if md is None else md,z['px'],z['st'] if st is None else st,z['tr'],z['ex']|(q[2] if z['sg']>0 else q[3]),z['sg'],s.last1,F['a'])
        return np.array(r,float).reshape(-1,8)
if __name__=='__main__':
    inspect();t0=time.time();b=Box();de=b.y<2025;print('準備',round(time.time()-t0,1),'秒')
    R={};few=[]
    for i,z in enumerate(b.th):
        for j in range(len(b.sc[z['f']])):
            r=b.run(i,j);k=int((de[r[:,0].astype(int)]).sum())
            if k>=30: R[i,j]=r
            else: few.append((i,j,k))
    print('計算',round(time.time()-t0,1),'秒 候補',len(R)+len(few),'取引30回未満',len(few))
    keep=[];S_=[]
    for q,r in R.items():
        x=r[:,0].astype(int);x=set((x[de[x]]).tolist());sg=b.th[q[0]]['sg'];d=False
        for g2,y in S_:
            if g2==sg and min(len(x),len(y))>.6*max(len(x),len(y)):
                n=len(x&y)
                if n/(len(x)+len(y)-n)>.6: d=True;break
        if not d: keep.append(q);S_.append((sg,x))
    print('重複',len(R)-len(keep),'→ 箱に入る本数',len(keep))
    T=pd.DataFrame([dict(売買='買' if b.th[i]['sg']>0 else '売',場面=b.th[i]['f'],考え方=b.th[i]['k'],仮説=i,n=len(R[i,j])) for i,j in keep]);print('使われた仮説',T.仮説.nunique(),'/',len(L));print(pd.crosstab(T.場面,T.売買).T.to_string());print(pd.crosstab(T.考え方,T.売買).T.to_string());print('3年の取引数 中央',T.n.median(),'合計',T.n.sum())
    bad=[b.th[i]['nm'] for i in range(len(L)) if i not in set(T.仮説)];print('1本も残らない仮説',bad)
    pickle.dump({q:R[q] for q in keep},open(S+BX,'wb'))
