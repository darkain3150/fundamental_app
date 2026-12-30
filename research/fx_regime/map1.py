"""Where is there anything to predict? Cross-section of 8 currencies: past return over L vs next return over H, by session; gross edge against cost."""
from lib3 import *
lc=cur(np.log(M.c));L_=(1,3,6,12,24,48,96,272,544,1360,2720);H_=(3,12,48,136,272,816,1360)
sg=pd.DataFrame(np.diff(lc,axis=0,prepend=lc[:1])).rolling(2720,min_periods=272).std().to_numpy();wk=np.unique(lv.wkid,return_inverse=True)[1]
def cell(L,H,mask):
    s=np.full_like(lc,np.nan);s[L:]=lc[L:]-lc[:-L];f=np.full_like(lc,np.nan);f[:-H-1]=lc[H+1:]-lc[1:-H];i=np.flatnonzero(mask&~np.isnan(s).any(1)&~np.isnan(f).any(1)&~np.isnan(sg).any(1));s=s[i]/sg[i];s-=s.mean(1,keepdims=True);w=s/np.abs(s).sum(1,keepdims=True)*2;y=(w*f[i]).sum(1)*1e4;b=np.bincount(wk[i],y,40);n=len(i);return y.mean(),b.sum()/np.sqrt((b**2).sum())
if __name__=='__main__':
    pd.set_option('display.width',200)
    for nm,k in(('all',SM>=0),('01-04 server',SM<240),('04-09 (late Tokyo)',(SM>=240)&(SM<540)),('09-14 (London am)',(SM>=540)&(SM<840)),('14-19 (NY am)',(SM>=840)&(SM<1140)),('19-24',SM>=1140)):
        r=[[cell(L,H,k&(np.arange(N)%3==0)) for H in H_] for L in L_];print(nm,'bp per 2-sided unit (1 long + 1 short currency) | t');print(pd.concat([pd.DataFrame([[x[0] for x in a] for a in r],L_,H_).round(2),pd.DataFrame([[x[1] for x in a] for a in r],L_,H_).round(1)],axis=1).to_string())
    print('cost bp per pair round trip',dict(zip(PAIRS,((M.sp+2*M.sl)/np.median(M.c,0)*1e4).round(1))))
