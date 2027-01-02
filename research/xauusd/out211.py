"""211・213巡目: プログラムが止まっている間の失格と、サーバー側の注文。決めごとは TICK_RESULTS.md。使い方: out211.py 停止の時間 注文(0=なし 1=損切り 2=損切りと利確 3=5分ごとに狭く置き直す+2版の守り〔222巡目〕 4=注文なし+2版の守り) [始まりを何時間ずらすか]"""
import sys,os;A=sys.argv[1:];sys.argv=sys.argv[:1];import types,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));s=open(H+'/rb_acct.py').read();SL=int(A[1]);HR=float(A[0]);OF=float(A[2])*3600000 if len(A)>2 else 0.
def r(a,b):
    global s;assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
# X[c]: 0=損切りの値段(0=なし) 1=届いた回数 2=最後に置き直した5分足 3=停止の始まりのずれ(ミリ秒)
r('cT,mins,DE,d0,mon):','cT,mins,DE,d0,mon,X,HR,SL):');r('DE[s],D0,mon)','DE[s],D0,mon,XX[s],HR,SL)')
r("            tgt=lot;act=False\n",'''            tgt=lot;act=False;down=HR>0 and (t[i]-X[c,3])%864000000<HR*3600000 and t[i]>X[c,3]
            if SL and (lot==0 or np.sign(lot)!=X[c,5]): X[c,0]=0.;X[c,6]=0.;X[c,2]=0.;X[c,5]=np.sign(lot)      # 持ち替えたら前の向きの損切りは消える
            if SL and lot!=0:
                if X[c,0]>0 and X[c,4]==0 and s[11]>=0 and ((ex<=X[c,0]) if lot>0 else (ex>=X[c,0])): X[c,1]+=1;s[11]=2;s[10]=t[i];X[c,0]=0.;X[c,2]=k5;X[c,4]=1
                elif X[c,6]>0 and X[c,4]==0 and s[11]>=0 and ((ex>=X[c,6]) if lot>0 else (ex<=X[c,6])): X[c,7]+=1;s[11]=2;s[10]=t[i];X[c,0]=0.;X[c,6]=0.;X[c,2]=k5;X[c,4]=1
                elif not down and t[i]-s[13]>=6000 and X[c,2]!=max(k5,s[13]):                 # 動いている間だけ置き直す
                    X[c,2]=max(k5,s[13]);L=max(s[6]*.96,91.5) if SL<3 else max(s[6]*.96,91.5,E*.98,E-2.8-(s[16]+fl));X[c,0]=ex-(E-L)/(abs(lot)*K)*np.sign(lot)
                    if SL==3: X[c,6]=ex+(L/.955-E)/(abs(lot)*K)*np.sign(lot)
                    if SL==2: X[c,6]=ex+(s[6]*1.04-E)/(abs(lot)*K)*np.sign(lot)
            if down and X[c,4]==0: continue
''')
r("            if s[11]!=0:\n                r=s[11];s[11]=0","            if s[11]!=0:\n                X[c,4]=0;r=s[11];s[11]=0")
if SL>2: r('elif fl<=-2.1: s[11]=3','elif s[16]+fl<=-2.1: s[11]=3')
if SL==4: SL=0
R_=types.ModuleType('rb_acct');R_.__file__=H+'/rb_acct.py';sys.modules['rb_acct']=R_
B=pd.Timestamp('2023-01-31');E_=pd.Timestamp('2026-12-01');yr=(E_-B).days/365.25;b0=int(B.value//10**6) if B.unit=='ns' else int(B.timestamp()*1000);n=8 if HR else 1
R_.XX=np.zeros((n,8));R_.XX[:,3]=[b0+OF+k*(86400000+3*3600000) for k in range(n)];R_.HR=HR;R_.SL=SL;exec(compile(s,'rb_acct_211','exec'),R_.__dict__)
import acct203 as C,judge58 as J
R_.load=C.neg;Z,T,cT,mins,S=R_.run([(18.,1,0.,0.,0,(B-pd.Timestamp(0)).days)]*n,C.F(2));o=[J.judge(Z[k],S[k],R_.run.DE[k],R_.run.days,yr)[0] for k in range(n)]
print('停止',HR,'時間 損切り',SL,'| 失格',[int(x['失格']) for x in o],'到達',[x['到達'] for x in o],'五条件',[x['五条件'] for x in o if x['五条件']!='守った'],'群の損',round(float(Z[:,17].min()),2),'月平均',round(np.mean([x['月平均'] for x in o]),3),'最悪日',np.round(Z[:,3]*100,2).tolist(),'最低',np.round(Z[:,4]-100,2).tolist(),'届いた',R_.XX[:,1].astype(int).tolist(),'利確に届いた',R_.XX[:,7].astype(int).tolist(),flush=True)
if HR==0 and os.environ.get('SAVE'): np.savez(os.environ['XAU_WORK']+f'/o213_{SL}.npz',DE=R_.run.DE[0],days=R_.run.days.values,T=T[0,:cT[0]])
