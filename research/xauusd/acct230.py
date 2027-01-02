"""230巡目: 3版の案の口座を、別に書いた計算で動かして照合する(R47の費用)。rest203.py の acct を、226巡目の基準と2版の決まり(群の守り・広がりの見送り・上下の注文)に合わせて書き直した。rep: 報告項目
使い方: acct230.py 合図のファイル v2の出力 / acct230.py rep"""
import sys,os,glob,json,inspect,numpy as np,pandas as pd,rest203 as q
from numba import njit
W=q.W
@njit
def go(t,m,h,lim,ms,w,st,nt,rt,X,out,no,C):
    """C: 揺れ 群の守り 日の守り倍 到達 今の倍 日の基準の倍 底 群の損 上下の比
    X: 0残高 1ロット 2建値 3直前中値 4基準 5日 6倍率 7当日停止 8封じた向き 9待ち理由 10実行時刻 11最後に建てた時刻 12足 13目標時刻 14休む日 15失格 16最低 17最悪日 18直前の有効証拠金 19群の確定損益 20群の損の最悪 21下の値 22上の値 23注文を置いた時 24届いた数 25注文の向き"""
    for i in range(len(t)):
        T=t[i];k5=T//300000*300000;D=T//86400000;j=int(X[12])
        if j<0: j=np.searchsorted(ms,k5)-1
        if ms[j]!=k5:
            j+=1
            if ms[j]!=k5: return -1
            if nt[j]>0 and X[1]>0: f=X[1]*X[3]*15e-5*nt[j]*rt[j]/36500;X[0]-=f;X[19]-=f
            X[13]=(T if T-k5>5000 else k5)+300
        X[12]=j;L=X[1];side=1. if L>0 else -1.;px=m[i]-side*(h[i]+50);fl=L*(px-X[2])*15e-5 if L!=0 else 0.;E=X[0]+fl;X[3]=m[i]
        if D!=X[5]: X[4]=X[18] if X[5]>=0 else E;X[5]=D;X[7]=0;X[6]=min(1.,max(0.,(E-93)/7));X[6]=min(X[6],.5) if E>106 else X[6]
        X[18]=E
        if X[14]==D: continue
        X[16]=min(X[16],E);X[17]=min(X[17],E/X[4]-1);grp=X[19]+fl
        if L!=0: X[20]=min(X[20],grp)
        if (E<.95*X[4] or E<90) and X[9]>=0: X[15]+=1;X[9]=-3;X[10]=T
        aged=T-X[11]>=6000
        # サーバー側の上下の注文: 5分ごと(建てた直後は6秒たってから)に置き直す
        if L==0 or side!=X[25]: X[21]=X[22]=X[23]=0.;X[25]=side if L!=0 else 0.
        if L!=0 and X[9]!=4 and X[9]>=0 and ((X[21]>0 and (px-X[21])*side<=0) or (X[22]>0 and (px-X[22])*side>=0)): X[24]+=1;X[9]=4;X[10]=T;X[21]=X[22]=0.
        elif L!=0 and X[9]==0 and aged and X[23]!=max(k5,X[11]):
            X[23]=max(k5,X[11]);lo=max(X[4]*C[5],C[6],E*C[4],E-C[7]-grp);u=abs(L)*15e-5;X[21]=px-side*(E-lo)/u;X[22]=px+side*(lo/C[8]-E)/u
        if X[9]==0 and L!=0 and aged:
            why=1 if E>=C[3] else(2 if E<=X[4]*C[2] else(3 if grp<=C[1] else 0))
            if why: X[9]=why;X[10]=T+300
        tg=L
        if X[9]!=0:
            if T<X[10]: continue
            tg=0.
        elif X[13]>0 and T>=X[13]:
            g=w[j];s=0. if g==0 else(1. if g>0 else -1.)
            if s!=X[8]: X[8]=9
            tg=s*min(30.,np.floor(abs(g)*C[0]*X[6]/15e-5*100+1e-9)/100) if X[7]==0 and X[8]==9 else 0.
            if st[j]: tg=0. if tg*L<=0 else side*min(abs(tg),abs(L))
            if 2*h[i]>=lim and (abs(tg)>abs(L) or tg*L<0):
                if tg*L>=0: continue                    # 広がりが戻るまで、建てるのを待つ
                tg=0.
            X[13]=0
        else: continue
        if tg==L and X[9]==0: continue
        keep=side*min(abs(tg),abs(L)) if tg*L>0 else 0.;ps=side if L!=0 else 0.
        if L!=0: f=(L-keep)*(px-X[2])*15e-5;X[0]+=f;X[19]+=f
        add=tg-keep
        if abs(add)>1e-9 and X[9]==0:
            s=1. if add>0 else -1.;p=m[i]+s*(h[i]+50);X[2]=(X[2]*abs(keep)+p*abs(add))/abs(tg);X[11]=T
            if keep==0: X[19]=0.
        X[1]=tg if abs(tg)>1e-9 else 0.
        r=X[9];X[9]=0
        if r==2 or r==4: X[7]=1;X[8]=9
        elif r==3: X[8]=ps
        elif r!=0: out[no]=np.array([T,X[0],r]);no+=1;X[0]=100;X[8]=9;X[7]=0;X[14]=D;X[5]=-1
    return no
if __name__=='__main__':
    if sys.argv[1]=='rep': q.W=W+'r230/';s=inspect.getsource(q.rep).replace("('neg','real','spec')","('neg','real')");exec(s,q.__dict__);q.rep();sys.exit()
    z=np.load(sys.argv[1]);ms,w,st=z['ms'],z['w'],z['st'];nt,rt=q.nights(ms);G=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/cand3.json'));C=np.array([G[k] for k in('揺れ','群の守り%','日の守り倍','到達%','注文_今の倍','注文_日の基準の倍','注文_底','注文_群の損%','注文_上下の比')],float)
    X=np.zeros(26);X[0]=100;X[5]=-1;X[8]=9;X[12]=-1;X[14]=-1;X[16]=100;out=np.zeros((60,3));no=0;pm=None
    for f in sorted(f for f in glob.glob(W+'duka/npz/2*.npz') if '.tmp' not in f):
        u=np.load(f);t=u['t'].astype(np.int64);a,b=u['a'].astype(float),u['b'].astype(float);med=float(np.median(a-b));pm=pm or med;i=t>=pd.Timestamp('2023-01-31').value//10**6
        if i.any(): no=go(t[i],((a+b)/2)[i],np.maximum(a-b,q.P90[f.split('/')[-1][:4]])[i]/2,G['見送る広がり(前の週の中央の倍)']*pm,ms,w,st,nt,rt,X,out,no,C);assert no>=0,f
        pm=med
    z=np.load(sys.argv[2]);m=z['mins'][0];Z=z['Z'][0];n=int(Z[:2].sum());k=min(n,no);print('終わった口座 照合側・元',no,n,'失格',X[15],Z[1],'時刻が一致',int((m[:k,0]==out[:k,0]).sum()),'残高の差の最大',np.abs(m[:k,1]-out[:k,1]).max(),'最後の残高',X[0],z['S'][0,0],'最低',X[16]-100,Z[4]-100,'最悪日',X[17],Z[3],'群の損',X[20],Z[17],'注文に届いた',X[24])
