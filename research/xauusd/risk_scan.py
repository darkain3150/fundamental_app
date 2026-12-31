"""T050: 1回のリスクの上げ下げの効果。T046(H4 20本+2R)とT047(最初の抜け、2R、買い)。①一定のリスク ②内部上限ごとに使える最大 ③資金の状態で変える ④始める月34通り(2023-03〜2025-12の各月から2025年末まで)の失格"""
import user_h4,user_dc as DC,inspect,user_ch
from user_h4_chk import *
s0=inspect.getsource(user_ch.acct.py_func);s0=s0[s0.index('def acct'):].replace('dd=max(dd,1-E/hi)','dd=max(dd,1-E/1e7)')
A_='lot=np.floor(B*risk/(R[q]*V)/.01+1e-9)*.01';assert s0.count(A_)==1
def mk(f):
    g={'np':np};exec(s0.replace(A_,A_.replace('B*risk',f'B*risk*({f})')),g);return njit(g['acct'])
M={'一定':mk('1.'),'初期資金を割る間は半分':mk('.5 if B<1e7 else 1.'),'初期資金を割る間は1.5倍':mk('1.5 if B<1e7 else 1.'),'月+2%に届いた後は半分':mk('.5 if B>=m0*1.02 else 1.'),'月初より負けている間は半分':mk('.5 if B<m0 else 1.'),'月初より負けている間は1.5倍':mk('1.5 if B<m0 else 1.')}
ms=pd.date_range('2023-03-01','2025-12-01',freq='MS')
def go(F,T,r,i0_=i0):
    T=T[T.i>=i0_];return F(o,h,l,c,T.側.values,T.i.values,T.k.values,T.入.values,T.出.values,T.R.values,r,0.,user_ch.newd,user_ch.newm,.3,i0_)
def jd(F,T,r):
    m,L,p,dd,wd,wy,k,cl=go(F,T,r)
    if wy: return dict(リスク=round(r*100,2),失格=f"{'日次' if wy==1 else '全体'} {t[k].date()}",落込=round(dd*100,1),日次=round(wd*100,1))
    m=m[2:];a=m<0;z=(m>=0)&(m<.01);return dict(リスク=round(r*100,2),失格='',月平均=round(m.mean()*100,2),達成=round((m>=.02).mean()*100),マイナス月=int(a.sum()),マイナス連続=con(a),小月=int(z.sum()),小月連続=con(z),混在=con(a|z),最悪月=round(m.min()*100,1),落込=round(dd*100,1),日次=round(wd*100,1))
st=[int(np.searchsorted(t,x)) for x in ms]
if __name__=='__main__':
    for nm,T in(('T046',user_h4.run()[0]),('T047',DC.run('2R',side='買い')[0])):
        F=M['一定'];X=[]
        for r in(.0025,.005,.0075,.01,.0125,.015,.0175,.02,.0225,.025,.03):
            d=jd(F,T,r);w=[go(F,T,r,i)[5] for i in st];d['始める月34通りの失格']=int(np.sum(np.array(w)>0));X.append(d)
        print('①',nm,'\n',pd.DataFrame(X).to_string(index=False))
        G=[jd(F,T,r) for r in np.arange(.002,.0301,.0005)]
        for q in(50,60,70,85):
            b=[d for d in G if not d['失格'] and d['落込']<=q/10 and d['日次']<=q/20];print('②',nm,'失格ラインの',q,'% 使える最大',max(b,key=lambda d:d['リスク']) if b else None)
        for r in(.01,.0125,.015,.02):
            print('③',nm,'リスク',r*100);print(pd.DataFrame([dict(形=k,**jd(f,T,r),失格月数=int(sum(go(f,T,r,i)[5]>0 for i in st))) for k,f in M.items()]).to_string(index=False))
