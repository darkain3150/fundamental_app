"""138巡目: 時刻の差が 2006〜2014年と 2015〜2024年で同じか。決めごとは TICK_RESULTS.md"""
import os,sys,contextlib,io,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE))
import rb_sig as g,r59,r61,r63
R=g.R;d=pd.read_csv(R+'old05/dff.csv',index_col=0,parse_dates=True).iloc[:,0];dff=pd.concat([d,r61.rates()]);dff=dff[~dff.index.duplicated()].sort_index();L0=r63.load
def past(_):
    r59.N_=R+'old05/';F=r59.bars('20*').sort_values('k').reset_index(drop=True);sys.argv=['x','05'];ms=F.k.values*g.FIVE
    import re,html
    ms_={m:i+1 for i,m in enumerate('January February March April May June July August September October November December'.split())};o=[]
    for y in range(2005,2015):
        x=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]*>',' ',open(f'{R}old05/fomc{y}.html').read())));o+=[pd.Timestamp(y,ms_[m.split('/')[-1]],int(c or a))+pd.Timedelta('21h15min') for m,a,c in set(re.findall(rf'([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d+)(?:-(\d+))? Meeting - {y}',x))]
    return F,ms,None,g.newsstop(ms,o)
p=rb_path.M+'clock138.pkl'
if not os.path.exists(p):
    with contextlib.redirect_stdout(io.StringIO()):
        memo=past(0);r63.load=lambda w:memo;r59.N_=R;A=[r63.table('old',dff,c,False)['2006-02-01':'2014-12-31'] for c in(0.,.0172)]
        r63.load=L0;B=[pd.concat([r63.table('old',dff,c,False)['2015-04-01':'2021-06-30'],r63.table('now',dff,c,False)['2023-02-01':'2024-12-31']]) for c in(0.,.0172)]
    pd.to_pickle((A,B),p)
(A0,A1),(B0,B1)=pd.read_pickle(p);assert (A0.columns==B0.columns).all();cl=list(A0.columns);print('日',len(A0),len(B0),'形',len(cl));sh=r63.sh
ix=[i for i,c in enumerate(cl) if c[0]%2==0];G=np.array([c[0]*100+c[2] for c in cl])[ix]
def dm(Y): Y=Y.values[:,ix].copy();[Y.__setitem__((slice(None),G==q),Y[:,G==q]-Y[:,G==q].mean(1,keepdims=True)) for q in np.unique(G)];return Y
a,b=dm(A0),dm(B0);z=lambda Y:Y.mean(0)/Y.std(0);c=lambda u,v:np.corrcoef(u,v)[0,1];v=c(z(a),z(b));sa,sb=a.std(0),b.std(0);rng=np.random.default_rng(138);U=[];UI=[]
I=np.array([cl[i][0] for i in ix]);n2=lambda x,f:(f@x)/len(x)
for _ in range(2000):
    fa,fb=rng.choice([-1.,1.],len(a)),rng.choice([-1.,1.],len(b));x,y=n2(a,fa)/sa,n2(b,fb)/sb;U.append(c(x,y));UI.append([c(x[I==k],y[I==k]) for k in(0,2,4,6)])
U,UI=np.array(U),np.array(UI);print('①残り方',round(v,3),'無作為の95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1),'考え方ごと(買い・同じ長さ・24時間・5日)',[(round(c(z(a)[I==k],z(b)[I==k]),2),round((UI[:,j]<c(z(a)[I==k],z(b)[I==k])).mean()*100,1)) for j,k in enumerate((0,2,4,6))])
s=sh(A1);s[(A1!=0).sum()<300]=np.nan;top=list(s.sort_values(ascending=False).index[:20]);P=[('2015-04-01','2018-06-30'),('2018-07-01','2021-06-30'),('2023-02-01','2024-12-31'),('2015-04-01','2024-12-31')];f=lambda Y,a,b:round(float(sh(Y[a:b])),2)
print('②上位20',[(r63.NM[x[0]],f'{x[1]//2:02d}:{x[1]%2*30:02d}',x[2]/2,round(s[x],2),f(B1[x],*P[3])) for x in top])
e1,e0=B1[top].mean(axis=1),B0[top].mean(axis=1);print('選ぶ期間',f(A1[top].mean(axis=1),'2006','2014'),'後ろの費用後',[f(e1,*q) for q in P],'費用前',[f(e0,*q) for q in P]);col={x:i for i,x in enumerate(cl)};V=B1.values;q=np.array([(lambda y:y.mean()/y.std()*252**.5)(V[:,[col[(x[0],int(rng.integers(48)),x[2])] for x in top]].mean(1)) for _ in range(1000)]);w=float(sh(e1));print('無作為の時刻 中央',np.median(q).round(2),'95%点',np.percentile(q,95).round(2),'位置%',round((q<w).mean()*100,1))
import pickle;t1=pickle.load(open(rb_path.M+'t1.pkl','rb'));print('今の20通りと同じ形',len(set(t1)&set(top)),'今の20通り 2006-14 費用後・前',f(A1[t1].mean(axis=1),'2006','2014'),f(A0[t1].mean(axis=1),'2006','2014'),'今の20と新しい20の相関(2015-24)',round(float(e1.corr(B1[t1].mean(axis=1))),2))
