"""226巡目: 日次5%の検出の試験。人工の気配を口座の計算へ流す。使い方: test226.py 口座のコード"""
import sys,os,types,numpy as np,pandas as pd
s=open(sys.argv[1]).read();m=types.ModuleType('x');m.__file__=sys.argv[1];exec(compile(s,'x','exec'),m.__dict__);ns=25 if 'nc,25' in s else 24
def go(days):
    """days: (始まりの時刻, その足の中の (ずれ ms, 有効証拠金))の並び。2ロットの買い"""
    ms=np.array([pd.Timestamp(a).value//(10**6 if pd.Timestamp(a).unit=='ns' else 1) if pd.Timestamp(a).unit in('ns','ms') else int(pd.Timestamp(a).timestamp()*1000) for a,_ in days]);P=2e6;t=[];v=[]
    for b,(_,q) in zip(ms,days):
        for o,e in q: t.append(b+o);v.append(P+(e-100.)/(2*m.K))
    t=np.array(t,np.int64);v=np.array(v);d0=int(ms[0]//86400000);n=len(ms);S=np.zeros((1,ns));S[:,0]=100;S[:,5]=-1;S[:,9]=-1;S[:,14]=100;S[:,15]=100;S[:,17]=9;S[:,7]=1;Z=np.zeros((1,20));Z[:,4]=100
    m.go(t,v,v.copy(),ms,np.full(n,2.0001*m.K/18),np.zeros(n,bool),np.zeros(n),np.zeros(n),np.array([[18.,1,0,0,0,d0]]),S,Z,np.zeros((1,99,7)),np.zeros(1,np.int64),np.zeros((1,60,3)),np.full((1,12),np.nan),d0,np.ones(12,np.int64));return int(Z[0,1]),round(Z[0,3]*100,2)
fr=[(0,100),(1000,100),(200000,100)]
print('週末の窓 失格',go([('2024-01-05 20:00',fr),('2024-01-07 23:00',[(0,97),(100,94.9),(200,94.9)])]),'| 平日 失格',go([('2024-01-04 20:00',fr),('2024-01-04 20:05',[(0,97),(100,94.9),(200,94.9)])]),'| 窓が -4% だけ 失格',go([('2024-01-05 20:00',fr),('2024-01-07 23:00',[(0,97),(100,96.0),(200,96.0)])]))
