"""候補2の前向きの記録。決まりは変えない(LOCK.json で検査)。月が終わり、その月の指標の公表日が全部確かめられた月だけを確定して書く。
使い方: forward.py fetch(取得) / forward.py run(計算して forward/ に書く) / forward.py test(2026年12月で動作だけ確かめる。見終わった期間なので記録には入れない)"""
import os,re,sys,glob,html,json,hashlib,subprocess,datetime as dt,numpy as np,pandas as pd
W=os.environ['XAU_WORK'].rstrip('/')+'/';HERE=os.path.dirname(os.path.abspath(__file__))+'/';O=W+'fwd/';OUT=HERE+'forward/';START='2027-01'
CODE='r57 r59 r60 r61 r63 r64 r65 r72 r76 r100 rb_sig base events'.split();P90=890.;SLIP=50.   # R47: 2026年の90%点(ユーザーの表。2027年の値は表にない)と滑り0.5pips、単位0.001$
def sha(): return {c:hashlib.sha256(open(HERE+c+'.py','rb').read()).hexdigest()[:16] for c in CODE}
def curl(u,p):
    subprocess.run(['curl','-fsSL','--http1.1','-m','60','-o',p+'.tmp',u],check=True);os.replace(p+'.tmp',p)
def fetch():
    os.makedirs(O+'tmp',exist_ok=True);a=dt.date(2026,11,1);end=dt.datetime.now(dt.timezone.utc).date()
    while a<end:                                                   # 月ごと。終わった月は取り直さない
        b=(a.replace(day=28)+dt.timedelta(days=4)).replace(day=1);full=b<end;z=min(b,end)
        for s,c,p in(('xb','xauusd','bid'),('xa','xauusd','ask'),('j','usdjpy','bid')):
            f=f'{s[0]}26{s[1:]}{a:%Y%m}';q=O+f+'.csv'
            if os.path.exists(q+'.full'): continue
            r=subprocess.run(['npx','-y','dukascopy-node@1.52.0','-i',c,'-p',p,'-from',str(a),'-to',str(z),'-t','m1','-f','csv','-r','3','-rp','2000','-dir',O+'tmp','-fn',f],capture_output=True,text=True,timeout=900)
            n=sum(1 for _ in open(O+f'tmp/{f}.csv'))-1 if os.path.exists(O+f'tmp/{f}.csv') else 0;print(f,a,z,n,'分',r.returncode,flush=True)
            if n>0: os.replace(O+f'tmp/{f}.csv',q)
            if n>0 and full: open(q+'.full','w').close()
        a=b
    for s in('CPIAUCSL','PAYEMS','PCEPILFE'): curl(f'https://alfred.stlouisfed.org/series/downloaddata?seid={s}',O+s+'.html')
    curl('https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm',O+'fomc.html');curl('https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF&cosd=2026-11-01',O+'DFF.csv')
def evts():
    """2026-12 以降の指標日時(ニューヨーク+7時間)。公表日は公表の後に ALFRED で確かめた日付だけ"""
    o=[]
    for n,s in(('CPI','CPIAUCSL'),('NFP','PAYEMS'),('PCE','PCEPILFE')):
        x=open(O+s+'.html').read();v=set(re.findall(r'<option[^>]*value="(20\d\d-\d\d-\d\d)"',x));assert v,s+' の公表日が読めない';o+=[(n,pd.Timestamp(d)+pd.Timedelta('15h30min')) for d in v if d>='2026-12-01']
    x=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(O+'fomc.html').read())));M={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}
    for y in(2026,2027):
        b=x[x.index(f'{y} FOMC Meetings'):];k=re.search(r'20\d\d FOMC Meetings',b[10:]);b=b[:k.start()+10] if k else b;b=b.split('Note:')[0]
        q=[pd.Timestamp(y,M[m.split('/')[-1][:3]],int(c))+pd.Timedelta('21h') for m,_,c in re.findall(r'\b((?:[A-Z][a-z]{2}/)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*) (\d+)-(\d+)\*?(?= )',b)];q=sorted(set(q));assert len(q)==8,(y,q);o+=[('FOMC',t) for t in q if t>=pd.Timestamp('2026-12-01')]
    return pd.DataFrame(o,columns=['n','t']).sort_values('t').reset_index(drop=True)
def model(E):
    """候補2の持ち高を最後の足まで。11月までが元の計算と一致することを検査する(r102new.py と同じ手順)"""
    import base,r59,r60,r63,r65,r76,r100,rb_sig as g;from r64 import pnl
    r59.N_=O;dff,D,U,V,_=base.get();A0,A2=base.A0,base.A2;sd=lambda w:pnl(D['old'],w,dff,A0,A2,.0053,True).std();S=r100.make(D);c=(1/sd(U['old']),1/sd(V['old']),1/sd(S['old']));z={k:c[0]*U[k]+c[1]*V[k]+c[2]*S[k] for k in D};s=sd(z['old'])*252**.5
    F0=pd.concat(list(map(g.scan,g.FILES)));X=r59.bars('26');F=pd.concat([F0,X[X.k>F0.k.max()]]).sort_values('k').reset_index(drop=True);jp=sorted(glob.glob(g.R+'fx/usdjpy_*.csv'))+sorted(glob.glob(O+'j26*.csv'))
    F,ms,a,b,st,Z=g.build(False,F,jp,E.t);D0=D['now'];n=len(D0['ms']);assert (ms[:n]==D0['ms']).all();mo=np.r_[D0['O'],((F.bo+F.ao)/2).values[n:].astype(float)];assert np.isfinite(mo).all()
    q=g.ny(ms);d=dict(ms=ms,st=st,N=r60.width(F),O=mo,C=F.mc.values.astype(float),k=q.hour.values*2+q.minute.values//30);d['j']=np.flatnonzero(np.r_[(ms[1:]//1800000)!=(ms[:-1]//1800000),False])
    t1=r65.picks()[2];r65.load=lambda w:(F,ms,None,st);r63.opens=lambda w,F:(mo,None);u=r65.clock('now',t1);v=r76.series(d,(0.,.5,1));D2=dict(D);D2['now']=d;w=(c[0]*u+c[1]*v+c[2]*r100.make(D2)['now'])/s
    e=float(np.abs(w[:n-300]-z['now'][:n-300]/s).max()/np.abs(w).max());print('11月までの持ち高の差の最大(比)',e);assert e<1e-9;F['bh']=F.bh.fillna(F.mh);f=pd.read_csv(O+'DFF.csv',index_col=0,parse_dates=True,na_values='.').iloc[:,0].dropna();dff=pd.concat([dff[dff.index<f.index[0]],f]);return F,ms,w,st,dff,dict(重み=[float(x) for x in c],揺れの基準=float(s),時刻の形=[[float(y) for y in x] for x in t1])
def account(F,ms,w,st,dff,a,b):
    import r59
    i=(ms>=pd.Timestamp(a).value//10**6)&(ms<pd.Timestamp(b).value//10**6);f0=r59.r57.life;K=r59.r57.K;G=F[i].reset_index(drop=True);box={}
    def life(*x): x=list(x);x[-2]=P90/2+SLIP;r=f0(*x);box['o']=x[-1].copy();return r
    r59.r57.life=life;z,y=r59.play(G,ms[i],w[i],st[i],dff,a,b,0.,18.);r59.r57.life=f0;o=box['o'];dv=np.abs(np.diff(o,prepend=0));y=y-dv*(P90/2+SLIP-200.)*K-dv*np.maximum(G.sp.fillna(0).values-P90,0)/2*K   # play は片道200で引くので差を足す。広い足は実際の広がり
    return z,y,o,dv
def out(F,ms,w,st,dff,a,b):
    z,y,o,dv=account(F,ms,w,st,dff,a,b);d=pd.DataFrame(dict(損益=y,売買ロット=dv,買いの足=(o>0)*1.,売りの足=(o<0)*1.,足=1.)).groupby(y.index.normalize()).sum();d['終わりのロット']=pd.Series(o,index=y.index).groupby(y.index.normalize()).last();print('到達',int(z[0]),'失格',int(z[1]),'最悪の日%',round(z[3],2),'最低%',round(z[4],2),'損益%',round(float(y.sum()),2),'売買',int(z[6]),'日数',len(d));return z,d.round(4)
def final(E,last):
    """確定してよい最後の月の次の月初。指標4種が確かめられない月から先は止める"""
    m=pd.Period(START,'M')
    while m.end_time<last:
        q=E[E.t.dt.to_period('M')==m];k=q.n.value_counts()
        if any(k.get(x,0)!=1 for x in('CPI','NFP','PCE')): print(m,'指標の公表日が1回ずつ確かめられない:',k.to_dict(),'→ 確定しない');break
        m+=1
    return m.start_time
if __name__=='__main__':
    c=sys.argv[1]
    if c=='fetch': fetch();sys.exit()
    L=OUT+'LOCK.json';E=evts();print(E.to_string());F,ms,w,st,dff,P=model(E);now=dict(code=sha(),param=P,費用=f'片道 {P90/2+SLIP:.0f}(0.001$)、広がりが広い足は実際の値',揺れ=18)
    if os.path.exists(L): old=json.load(open(L));assert old==json.loads(json.dumps(now)),'固定した決まりと違う'
    else: json.dump(now,open(L,'w'),ensure_ascii=False,indent=1);print('固定した')
    if c=='test': out(F,ms,w,st,dff,'2026-12-02','2026-12-29 22:00');sys.exit()
    last=pd.to_datetime(ms[-1],unit='ms');e=final(E,last);print('最後の足',last,'確定',e)
    if e>pd.Timestamp(START+'-01'):
        z,d=out(F,ms,w,st,dff,START+'-04',str(e.date()));p=OUT+'daily.csv'
        if os.path.exists(p): q=pd.read_csv(p,index_col=0,parse_dates=True);x=(d.reindex(q.index)-q).abs().max().max();print('前に書いた日との差の最大',x);assert x<1e-3,'前の記録と変わった。上書きしない'
        d.to_csv(p)
