"""候補3の2版・3版の前向きの記録(2027-01-04 から)。決まりは変えない(forward/LOCK3.json で検査)。合図は forward.py の候補2の作り方+照合用の案2(chk203.run)、口座はティックと acct230.go(R47の費用)。
使い方: fwd3.py fetch(1分足・指標・金利・終わった週のティック) / fwd3.py test(2026年12月で動作の確かめ。見終わった期間) / fwd3.py run(確定できる月まで forward/daily3.csv に書く)
私が決めた所: 2027年の広がりの下限は2026年の90%点(0.89$。2027年の表はない)。見送りの基準の「前の週の中央」は月曜始まりの週で数える"""
import sys,os,glob,json,hashlib,subprocess,inspect,datetime as dt,numpy as np,pandas as pd,forward as f,chk203,acct230
W=f.W;T_=W+'duka/fwd/';HERE=f.HERE;L=f.OUT+'LOCK3.json';CODE=f.CODE+['forward','chk203','acct230','rest203','fwd3'];K=15e-5
sha=lambda p:hashlib.sha256(open(HERE+p,'rb').read()).hexdigest()[:16]
def fetch():
    f.fetch();d=dt.datetime.now(dt.timezone.utc).date();mon=d-dt.timedelta(d.weekday());os.makedirs(T_,exist_ok=True)
    subprocess.run([sys.executable,HERE+'fetch_ticks.py','2026-12-02',str(mon),'fwd'],cwd=W+'duka',check=True)     # 終わった週だけ
def ticks():
    for p in sorted(glob.glob(T_+'*.csv')):
        x=pd.read_csv(p);t=x['timestamp'].values.astype(np.int64);a,b=(np.rint(x[k].values*1000).astype(float) for k in('askPrice','bidPrice'));assert (np.diff(t)>=0).all() and np.isfinite(a+b).all() and (a>=b).all(),p;yield p,t,a,b
def signal(E):
    """2版・3版の合図を最後の足まで。2026年11月までが保存済みの合図と一致することを検査する"""
    s=inspect.getsource(f.model);k='w=(c[0]*u+c[1]*v+c[2]*r100.make(D2)[\'now\'])/s';assert s.count(k)==1;G=dict(f.__dict__);exec(s.replace(k,k+';global STASH;STASH=(c[0]*u/s,d["N"].copy())'),G);F,ms,w,st,dff,_=G['model'](E);tm,N=G['STASH']
    B=[pd.read_pickle(chk203.BF)]
    for p,t,a,b in ticks(): g=pd.Series((a+b)/2000,index=t//300000).groupby(level=0);B.append(pd.DataFrame(dict(o=g.first(),h=g.max(),l=g.min(),c=g.last())))
    x=pd.concat(B).groupby(level=0).agg(dict(o='first',h='max',l='min',c='last'));k5=ms//300000;stop=dict(zip(k5.tolist(),[bool(v) for v in st]));k,P,_,_=chk203.run((),x,stop);P=pd.Series(P,index=k).reindex(k5).fillna(0).values.astype(float)
    n=len(np.load(W+'a203_0.npz')['ms']);z=[np.load(W+f'a203_{i}.npz') for i in range(3)];assert (z[1]['ms']==ms[:n]).all();N=np.nan_to_num(N)/1000;u=np.where(N>0,P/np.where(N>0,N,1),0.)
    i=w[:n]!=0;s0=float(np.median(z[0]['w'][i]/w[:n][i]));i=(z[1]['w']!=0)&(u[:n]!=0);s1=float(np.median(z[1]['w'][i]/u[:n][i]));i=z[2]['w']!=0;q=float(np.median((z[0]['w']+z[1]['w']/2)[i]/z[2]['w'][i]))
    w2=(w*s0+u*s1/2)/q;w3=(w2-tm*s0/q);o3=np.load(W+'s229/28.npz')['w'];i=np.abs(o3)>1e-9*np.abs(o3).max();r=float(np.median(o3[i]/w3[:n][i]));w3*=r;B0=n-3000
    for nm,a,b in(('2版',w2,z[2]['w']),('3版',w3,o3)): d=np.abs(a[:n-300]-b[:n-300])/np.abs(b).max();print(nm,'11月までの合図の差 1%超の足',int((d>.01).sum()),'/',n-300,'差の最大(比)',round(float(d.max()),6))
    return ms,st,{'2版':w2,'3版':w3},dff,dict(尺度=[round(v,10) for v in(s0,s1,q,r)])
def account(ms,st,w,dff,a,b,G):
    """a〜b(UTC)を1日ずつ動かす。到達・失格で戻した分は「累計%」に足し戻す"""
    C=np.array([G[k] for k in('揺れ','群の守り%','日の守り倍','到達%','注文_今の倍','注文_日の基準の倍','注文_底','注文_群の損%','注文_上下の比')],float);n=(pd.to_datetime(ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('7h')).normalize();q=n.values.astype('datetime64[D]').astype(int)
    nt=np.where(np.r_[False,q[1:]!=q[:-1]],np.where(np.r_[0,n.dayofweek[:-1]]==2,3,1),0);rt=np.r_[0,dff.reindex(n).values[:-1]].astype(float);a,b=(pd.Timestamp(v).value//10**6 for v in(a,b));assert np.isfinite(rt[(nt>0)&(ms>=a)&(ms<b)]).all(),'金利の欠け'
    X=np.zeros(26);X[0]=100;X[5]=-1;X[8]=9;X[12]=-1;X[14]=-1;X[16]=100;out=np.zeros((60,3));no=0;R=[];med={}
    for f0 in [W+'duka/npz/2026-11-23_2026-11-30.npz',W+'duka/npz/2026-11-30_2026-12-02.npz']: u=np.load(f0);med.setdefault('x',float(np.median(u['a'].astype(float)-u['b'])))
    Z=[v for v in ticks()];t=np.concatenate([v[1] for v in Z]);A=np.concatenate([v[2] for v in Z]);Bd=np.concatenate([v[3] for v in Z]);wk=(t//86400000+3)//7;ws=np.unique(wk);M={int(v):float(np.median((A-Bd)[wk==v])) for v in ws};day=t//86400000
    for d in np.unique(day[(t>=a)&(t<b)]):
        i=(day==d)&(t>=a)&(t<b);v=int((d+3)//7);lim=G['見送る広がり(前の週の中央の倍)']*M.get(v-1,med['x']);assert lim>f.P90,(d,lim)
        no=acct230.go(t[i],((A+Bd)/2)[i],np.maximum(A-Bd,f.P90)[i]/2,lim,ms,w,st.astype(bool),nt,rt,X,out,no,C);assert no>=0,'足の並びが合わない'
        R.append([pd.Timestamp(int(d),unit='D'),X[18]-100+sum(out[:no,1]-100),X[1],no,X[15],X[16]-100,X[17]*100,X[20]])
    return pd.DataFrame(R,columns=['日','累計%','終わりのロット','到達と失格の数','失格','最低%','最悪日%','群の損%']).set_index('日').round(4)
if __name__=='__main__':
    c=sys.argv[1]
    if c=='fetch': fetch();sys.exit()
    E=f.evts();ms,st,S,dff,P=signal(E);J={k:json.load(open(HERE+v)) for k,v in(('2版','cand3.json'),('3版','cand3v3.json'))};now=json.loads(json.dumps(dict(code={k:sha(k+'.py') for k in CODE},設定=J,**P,下限=f.P90,始まり='2027-01-04'),ensure_ascii=False))
    if c=='test':
        for k in S: d=account(ms,st,S[k],dff,'2026-12-02','2026-12-29 22:00',J[k]);print(k,'2026-12',d.iloc[-1].to_dict(),'日数',len(d))
        sys.exit()
    if c=='lock': assert not os.path.exists(L);json.dump(now,open(L,'w'),ensure_ascii=False,indent=1);print('固定した');sys.exit()
    assert json.load(open(L))==now,'固定した決まりと違う';last=pd.to_datetime(ms[-1],unit='ms');e=f.final(E,last);print('確定',e)
    if e>pd.Timestamp('2027-01-01'):
        d=pd.concat({k:account(ms,st,S[k],dff,'2027-01-04',str(e.date()),J[k]) for k in S},names=['版']);p=f.OUT+'daily3.csv'
        if os.path.exists(p): q=pd.read_csv(p,index_col=[0,1],parse_dates=['日']);x=(d.reindex(q.index)-q).abs().max().max();assert x<1e-3,'前の記録と変わった。上書きしない'
        d.to_csv(p);print(d.groupby('版').last().to_string())
