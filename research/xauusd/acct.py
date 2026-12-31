"""1つの考え方×向きを、口座で動かした月ごとの損益(%)。1取引の損切り額を初期資金の risk% に合わせ、0.01〜30lot(N05)に丸める。含み損は決済と最大逆行で近似し、通ったものだけ別に気配ごとに確かめる。"""
import sys,os,numpy as np,pandas as pd
def book(g,risk):
    lot=np.floor(1e7*risk/100/(g.S/1000*15000)*100)/100;lot=lot.clip(upper=30).where(lot>=.01,0);y=g.q/1000*15000*lot;w=g.mae/1000*15000*lot
    T=pd.to_datetime(g.ti,unit='ms');M=y.groupby(T.dt.strftime('%m')).sum()/1e5;D=y.groupby(T.dt.date).sum()/1e5
    return M.round(1).tolist(),round(D.min(),1),round(w.min()/1e5,1),round(float(((g.to-g.ti<10000)*lot).sum()/max(lot.sum(),1e-9)*100),1),int((lot==30).sum())
if __name__=='__main__':
    Z=pd.read_parquet(os.environ['XAU_WORK']+f'/duka/{sys.argv[1]}.pq',filters=[('rep','==',-1)])
    for (k,u),g in Z.groupby(['k','u'],sort=False): print(k,u,*[f'{r}%: 月{a} 最悪日{b} 最大逆行{c} 10秒未満の量{d}% 30lot到達{e}' for r in(.3,) for a,b,c,d,e in[book(g,r)]])
