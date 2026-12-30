"""Distinct seeds per pair with their real cases. Kept: t>=2.5 on 2024+25, both years and 6 of 8 quarters same side, 2026 same side and above cost. Overlapping seeds (over 40% shared cases, same side) count once."""
from judge_s import *;SETN=os.environ.get('SET','')
def jst(t):t=pd.DatetimeIndex(t);return (t-pd.Timedelta(hours=7)).tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').tz_convert('Asia/Tokyo').tz_localize(None)
f2=[a+x for x in(' HIGH',' LOW') for a in nf]
def events(y,p,f,x,z):
    r=R[y];on=np.flatnonzero(r['T'][p][:,f]&r['CX'][:,p,x]);k=[];last=-10**9
    for t in on:
        if t<1 or t>=len(r['bad'])-76 or r['bad'][t+1] or t-last<max(HZ[z],12):continue
        last=t;k.append(t)
    return np.array(k,int)
if __name__=='__main__':
    ok,t,m,n,m3,n3,g,a,b,c=pick(0);keep=ok&(np.abs(t)>=2.5)&(n3>=6)&(m3>np.broadcast_to(cost,t.shape));sc=np.minimum(np.abs(t)/2.5,2)*np.minimum(np.abs(m),m3)*np.sqrt(np.minimum(n,150)/50)
    rows,cases=[],[];ex=0
    for p in range(28):
        L=[tuple(i) for i in np.argwhere(keep[p])];L.sort(key=lambda i:-sc[(p,)+i]);used=[]
        for f,x,z in L:
            E_=[events(y,p,f,x,z) for y in range(3)];s={(y,d//24) for y in range(3) for d in E_[y]};G=g[p,f,x,z]
            if any(G==G2 and len(s&s2)/min(len(s),len(s2))>.4 for s2,G2 in used):continue
            used.append((s,G));sid=f'{PAIRS[p]}-{len(used)}';q,yr=[],[]
            for y in range(3):
                r=R[y];v=r['fw'][E_[y],p]*r['A'][E_[y]+1,p][:,None]*G;T_=jst(r['t'][E_[y]+1])
                for i,e in enumerate(E_[y]):
                    if np.isfinite(v[i,z]):q.append(v[i,z]);yr.append(y);cases.append((sid,PAIRS[p],'買い' if G>0 else '売り',T_[i],HZ[z],*np.round(v[i],1)))
            q=np.array(q);yr=np.array(yr);cp=cost[p,0,0,0]*np.nanmedian(R[2]['A'][:,p]);w=q-cp;row=[sid,PAIRS[p],f2[f],ct[x],HZ[z],'買い' if G>0 else '売り',len(q)/33,w[w>0].mean(),w[w<=0].mean(),(w>0).mean()*100]+[w[yr==y].mean() for y in range(3)]+[abs(t[p,f,x,z]),m3[p,f,x,z],cp];rows.append(row)
            if len(used)==6:break
    D=pd.DataFrame(rows,columns='id pair feature context hold side n_mo win_pips loss_pips win net24 net25 net26 t size26 cost'.split());D.to_csv('results/seeds'+SETN+'.csv',index=False);pd.DataFrame(cases,columns='id pair side entry_jst hold_h p4h p24h p72h'.split()).to_csv('results/seed_cases'+SETN+'.csv',index=False)
    pd.set_option('display.width',250);print(keep.sum(),len(D),len(cases));print(D.round(1).to_string(index=False))
    kc=[(lambda q_:(q_[0]&(np.abs(q_[1])>=T)&(q_[5]>=6)&(q_[4]>np.broadcast_to(cost,t.shape))).sum())(pick(k)) for T in(2.5,3.) for k in range(9)];print('kept real vs shifted, t2.5',kc[0],np.mean(kc[1:9]),kc[1:9],' t3',kc[9],np.mean(kc[10:]),kc[10:])
