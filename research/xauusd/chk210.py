"""225巡目: 候補3の2版。数値は cand3.json だけから読む。決めごとは TICK_RESULTS.md。
使い方: v2.py 費用(neg|real) 上乗せ,… 守りの遅れ(ミリ秒) 停止の時間 停止のずれ(時間) 滑り(ドルの千分の一) [start]"""
import sys,os,json;A=sys.argv[1:]+['neg','0','300','0','0','50'][len(sys.argv)-1:];sys.argv=sys.argv[:1];import re,types,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));s=open(H+'/rb_acct.py').read();G=json.load(open(H+'/cand3.json'));HR=float(A[3]);OF=float(A[4])*3600000;ST=A[-1]=='start'
def r(a,b,n=1):
    global s;assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
g=lambda k:repr(float(G[k]))
r('cT,mins,DE,d0,mon):','cT,mins,DE,d0,mon,X,HR,lim):');r('DE[s],D0,mon)','DE[s],D0,mon,XX[s],HR,LIM[int(t[0])])')
r('elif fl<=-2.1: s[11]=3',f'elif s[16]+fl<={g("群の守り%")}: s[11]=3');r('E<=s[6]*.965',f'E<=s[6]*{g("日の守り倍")}');r('if E>=108. and',f'if E>={g("到達%")} and')
s,n=re.subn(r'(s\[11\]=[123];s\[10\]=t\[i\])\+300',r'\1+'+A[2],s);assert n==3
s=re.sub(r'([ab]\[i\])([-+])50\b',lambda m:m[1]+m[2]+A[5],s);assert s.count(A[5]+' if')>=3
# X[c]: 0=下の注文 1=下に届いた 2=最後に置き直した足 3=停止の始まりのずれ 4=注文で閉じる途中 5=向き 6=上の注文 7=上に届いた 8=見送った注文 9=最後に見送った足
r("            tgt=lot;act=False\n",f'''            tgt=lot;act=False;down=HR>0 and (t[i]-X[c,3])%864000000<HR*3600000 and t[i]>X[c,3]
            if lot==0 or np.sign(lot)!=X[c,5]: X[c,0]=0.;X[c,6]=0.;X[c,2]=0.;X[c,5]=np.sign(lot)
            if lot!=0:
                if X[c,0]>0 and X[c,4]==0 and s[11]>=0 and ((ex<=X[c,0]) if lot>0 else (ex>=X[c,0])): X[c,1]+=1;s[11]=2;s[10]=t[i];X[c,0]=0.;X[c,2]=k5;X[c,4]=1
                elif X[c,6]>0 and X[c,4]==0 and s[11]>=0 and ((ex>=X[c,6]) if lot>0 else (ex<=X[c,6])): X[c,7]+=1;s[11]=2;s[10]=t[i];X[c,0]=0.;X[c,6]=0.;X[c,2]=k5;X[c,4]=1
                elif not down and s[11]==0 and t[i]-s[13]>=6000 and X[c,2]!=max(k5,s[13]):
                    X[c,2]=max(k5,s[13]);L=max(s[6]*{g("注文_日の基準の倍")},{g("注文_底")},E*{g("注文_今の倍")},E-{g("注文_群の損%")}-(s[16]+fl));X[c,0]=ex-(E-L)/(abs(lot)*K)*np.sign(lot);X[c,6]=ex+(L/{g("注文_上下の比")}-E)/(abs(lot)*K)*np.sign(lot)
            if down and X[c,4]==0: continue
''')
r("            if s[11]!=0:\n                r=s[11];s[11]=0","            if s[11]!=0:\n                X[c,4]=0;r=s[11];s[11]=0")
r('                s[2]=0;act=tgt!=lot','                if (abs(tgt)>abs(lot) or tgt*lot<0) and a[i]-b[i]>=lim:\n                    if s[2]!=X[c,9]: X[c,8]+=1;X[c,9]=s[2]\n                    if tgt*lot>=0: continue\n                    tgt=0.\n                s[2]=0;act=tgt!=lot')
R_=types.ModuleType('rb_acct');R_.__file__=H+'/rb_acct.py';sys.modules['rb_acct']=R_
import threading;B=pd.Timestamp('2023-01-31');E_=pd.Timestamp('2026-12-01');yr=(E_-B).days/365.25;o=pd.Timestamp(0);bd=lambda x:(x-o).days
add=[float(x) for x in A[1].split(',')]
cfg=[(float(G['揺れ']),1,0.,0.,0,bd(x)) for x in pd.date_range('2023-01-31','2026-06-01',freq='14D')] if ST else [(float(G['揺れ']),1,0.,0.,0,bd(B))]*8 if HR else [(float(G['揺れ']),1,x,0.,0,bd(B)) for x in add]
n=len(cfg);R_.XX=np.zeros((n,10));R_.XX[:,3]=[bd(B)*864e5+OF+k*(86400000+3*3600000) for k in range(n)];R_.HR=HR;R_.LIM={};exec(compile(s,'rb_acct_v2','exec'),R_.__dict__)
import acct203 as C,judge58 as J
_l=R_.load;med={};Q=float(G['見送る広がり(前の週の中央の倍)'])
def load(f):
    t,a,b=_l(f);med[f]=float(np.median(a-b));p=R_.FILES[max(R_.FILES.index(f)-1,0)]
    if p not in med: z=np.load(p);med.setdefault(p,float(np.median(z['a'].astype(float)-z['b'])))
    if A[0]=='neg': P=C.P90[f.split('/')[-1][:4]];assert Q*med[p]>P,(f,med[p],P);t,a,b=C.neg(f)
    R_.LIM[int(t[0])]=Q*med[p];return t,a,b
C._l=_l;R_.load=load;Z,T,cT,mins,S=R_.run(cfg,C.F(2),3000 if ST else 30000);V=lambda v:round(float(v),2)
if ST:
    f=np.array([mins[k,0,0] for k in range(n)]);m=np.array([(x/864e5-c[5])/30.44 if x>0 else np.nan for x,c in zip(f,cfg)]);five=[J.five(z)['五条件'] for z in Z];print('開始日',n,'5条件に触れた口座',sum(x!='守った' for x in five),'最初の+8%まで月 中央・90%・最長',np.nanpercentile(m,[50,90,100]).round(1),'未到達',int(np.isnan(m).sum()),'4か月以内',V((m<=4).mean()),'最低',V(Z[:,4].min()-100),'最悪日',V(Z[:,3].min()*100));sys.exit()
for k in range(n):
    j,m=J.judge(Z[k],S[k],R_.run.DE[k],R_.run.days,yr)
    if HR: print('停止',HR,A[4],k,j['到達'],j['五条件'],'群',V(Z[k,17]),'日',V(Z[k,3]*100),'最低',V(Z[k,4]-100));continue
    print(*A[:6],'上乗せ',add[k],'|',{a:(float(v) if hasattr(v,'item') else v) for a,v in j.items()},J.spread(mins[k],B,E_),'下・上に届いた',int(R_.XX[k,1]),int(R_.XX[k,7]),'見送り',int(R_.XX[k,8]))
d=pd.Series(R_.run.DE[0],index=pd.DatetimeIndex(R_.run.days)).dropna();k=int(Z[0,0]+Z[0,1]);ev=[(pd.Timestamp(x[0],unit='ms'),x[1]-100,int(x[2])) for x in mins[0][:k]];acc=d.copy()
for t0,q,_ in ev: acc[d.index>t0]-=q
print(J.beside(m,J.spread(mins[0],B,E_)));print('戻した所',[(str(t0)[:10],round(float(q),2),w) for t0,q,w in ev])
f=acc.groupby(acc.index.to_period('M')).first();print('月初(万円)',{str(a):round(float(b)*10,1) for a,b in f.items()})
print(acc['2025-10-09':'2025-10-20'].round(2).to_dict().values())
t=pd.DataFrame(T[0,:cT[0]],columns=['a','b','side','p','lot','why','mx']);t['a']=pd.to_datetime(t.a,unit='ms');t['b']=pd.to_datetime(t.b,unit='ms');print(t[(t.b>'2025-10-10')&(t.a<'2025-10-18')].to_string())
z=np.load(C.F(2));q=pd.Series(z['w'],index=pd.to_datetime(z['ms'],unit='ms'));print('目標の大きさ/中央',(q['2025-10-10':'2025-10-17'].abs().resample('D').max()/q.abs()[q!=0].median()).round(2).to_dict().values())
