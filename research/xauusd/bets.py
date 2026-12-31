"""添付資料の資金管理。数列(初期0,1)と、連勝時の増額・ストック・平均化・二数列の共有。単位は「等倍=1」。
kind 0=等倍 1=倍賭け 2=分解モンテカルロ 3=分解管理モンテカルロ。cap は1回の最大単位(超えたら切り詰め、数列には実際に賭けた分だけ反映)。"""
import numpy as np
from numba import njit
ML=600
LAD=np.array([1,1,2,3,5])
@njit(cache=True)
def avg(s,n):
    a=1 if s[0]==0 else 0;k=n-a
    if k<2: return
    t=s[a:n].sum();q=t//k;r=t-q*k
    for i in range(k): s[a+i]=q+(1 if i>=k-r else 0)
@njit(cache=True)
def fix(s,n):
    """0個→解消、1個→分解。戻り値 (n, 解消したか)"""
    if n==0 or (n==1 and s[0]==0): s[0]=0;s[1]=1;return 2,True
    if n==1: v=s[0];s[0]=v//2;s[1]=v-v//2;return 2,False
    return n,False
@njit(cache=True)
def shrink(s,n,b):
    """勝った時: 両端を消す。切り詰めた賭けなら、賭けた額だけ右端から減らす。"""
    if b>=s[0]+s[n-1]:
        for i in range(n-2): s[i]=s[i+1]
        return n-2
    l=s[0]
    for i in range(n-1): s[i]=s[i+1]
    n-=1;s[n-1]-=max(0,b-l);return n
@njit(cache=True)
def want(k,s,z):
    # z: [n, 連勝数(0=数列), ストック, 倍賭けの単位, 連勝中の累計]
    if k==0: return 1
    if k==1: return z[3]
    if k==3 and z[1]>0: return LAD[min(z[1],4)]
    return s[0]+s[z[0]-1]
@njit(cache=True)
def step(k,s,z,b,win):
    if k==0: return
    if k==1: z[3]=1 if win else b*2;return
    if k==3 and z[1]>0:
        if win: z[4]+=b;z[1]+=1
        else: z[2]+=max(0,(z[4]-b)-(z[1]-1));z[1]=0;z[4]=0
        return
    if win:
        n=shrink(s,z[0],b);n,cl=fix(s,n)
        if cl and k==3: z[1]=1;z[4]=1
        if k==3 and not cl: avg(s,n)
    else:
        n=z[0]
        if n<ML-1: s[n]=b;n+=1
        else: s[n-1]+=b
        if k==3:
            avg(s,n)
            if s[0]!=0 and z[2]>=s[0]: z[2]-=s[0];s[0]=0
    z[0]=n
@njit(cache=True)
def new():
    s=np.zeros(ML,np.int64);s[1]=1;z=np.zeros(5,np.int64);z[0]=2;z[3]=1;return s,z
@njit(cache=True)
def share(s1,n1,s2,n2):
    """二数列の平均化。余りは半分ずつ、奇数分は長い方へ、右詰め。"""
    a=1 if s1[0]==0 else 0;b=1 if s2[0]==0 else 0;k=n1-a+n2-b
    if k<=0: return
    t=s1[a:n1].sum()+s2[b:n2].sum();q=t//k;r=t-q*k
    s1[a:n1]=q;s2[b:n2]=q;r1=r//2;r2=r//2
    if r%2: 
        if n1>=n2:r1+=1
        else:r2+=1
    r1=min(r1,n1-a);r2=r-r1
    if r2>n2-b: r1+=r2-(n2-b);r2=n2-b
    for i in range(r1): s1[n1-1-i]+=1
    for i in range(r2): s2[n2-1-i]+=1
@njit(cache=True)
def spread(s,n,v):
    m=n-1
    if m<=0: s[0]+=v;return
    for i in range(v): s[1+i%m]+=1
@njit(cache=True)
def step2(s1,z1,s2,z2,b1,w1,b2,w2):
    """ストックは z1[2] を共有。連勝中(段階上げ)の側は単独処理。"""
    S=(s1,s2);Z=(z1,z2);B=(b1,b2);W=(w1,w2);rec=np.zeros(2,np.bool_);lost=np.zeros(2,np.bool_)
    for j in range(2):
        s=S[j];z=Z[j];b=B[j]
        if z[1]>0:
            if W[j]: z[4]+=b;z[1]+=1
            else: z1[2]+=max(0,(z[4]-b)-(z[1]-1));z[1]=0;z[4]=0
            continue
        if W[j]:
            n=shrink(s,z[0],b);n,cl=fix(s,n)
            if cl: z[1]=1;z[4]=1
            z[0]=n;rec[j]=not cl
        else:
            n=z[0]
            if n<ML-1: s[n]=b;z[0]=n+1
            else: s[n-1]+=b
            rec[j]=True;lost[j]=True
    both=rec[0] and rec[1]
    if both: share(s1,z1[0],s2,z2[0])
    elif rec[0]: avg(s1,z1[0])
    elif rec[1]: avg(s2,z2[0])
    od=(0,1) if z1[0]>=z2[0] else (1,0);v=0
    for j in od:
        s=S[j]
        if rec[j] and lost[j] and s[0]!=0:
            if z1[2]>=s[0]: z1[2]-=s[0];s[0]=0
            elif both: v+=s[0];s[0]=0
            else: x=s[0];s[0]=0;spread(s,Z[j][0],x)
    if v>0:
        h=v//2;spread(s1,z1[0],h);spread(s2,z2[0],h)
        if v%2: spread(S[od[0]],Z[od[0]][0],1)
def path(k,seq):
    s,z=new();o=[];p=0
    for c in seq:
        b=want(k,s,z);w=c=='W';p+=b if w else -b;step(k,s,z,b,w);o.append((c,int(b),int(p),s[:z[0]].tolist() if z[1]==0 else 'g',int(z[2])))
    return o
if __name__=='__main__':
    a=path(2,'LLWLLLWWW');assert [x[3] for x in a]==[[0,1,1],[0,1,1,1],[1,1],[1,1,2],[1,1,2,3],[1,1,2,3,4],[1,2,3],[1,1],[0,1]] and a[-1][2]==1,a
    a=path(3,'WWWWWLLLLWLLWLLWWW')
    # 資料の損益はストック3を除いた表示。ここは含めた累計。
    assert [x[1] for x in a]==[1,1,2,3,5,5,1,1,1,1,2,2,2,3,2,2,4,2],a
    assert a[5][4]==3 and a[13][3]==[0,2,2,2] and a[13][4]==1 and a[16][3]==[1,1] and a[-1][2]-3==3,a
    def two(x,y,w1,w2,b1,b2):
        s1,z1=new();s2,z2=new();s1[:len(x)]=x;s2[:len(y)]=y;z1[0]=len(x);z2[0]=len(y);step2(s1,z1,s2,z2,b1,w1,b2,w2);return s1[:z1[0]].tolist(),s2[:z2[0]].tolist()
    assert two([2,2,2,2],[0,1,1,1],False,True,4,1)==([0,3,2,2,2],[2,3])
    assert two([2]*5,[2]*3,False,False,4,4)==([0,3,3,2,3,3],[0,3,4,3])
    print('資料の例題4件と一致')
