"""T016 追加した個別の仮説を1つずつ動かし、月ごとの損益で見る(R29)。場面とは掛け合わせない。"""
from box import *
from feat2 import feats2
from logics2 import L2
def skel():
    sk=lambda e:re.sub(r'[-+]?\.?\d+\.?\d*(?![a-z0-9])','#',re.sub(r'\s','',e)).replace('-','').replace('+','')
    a=[(sk(x[5]),sk(x[9]),x[3]) for x in L]+[(sk(x[4]),sk(x[8]),x[2]) for x in L2];E={};X_={};bad=[]
    for e,z,n in a:
        if e in E or z in X_: bad.append((n,E.get(e),X_.get(z)))
        E.setdefault(e,n);X_.setdefault(z,n)
    new={x[2] for x in L2};bad=[b for b in bad if b[0] in new]
    sw={'>':'<','<':'>'};tok={'h':'l','l':'h','dH':'dL','dL':'dH','ph':'pl','pl':'ph','tdh':'tdl','tdl':'tdh','tch':'tcl','tcl':'tch','uw':'lw','lw':'uw','uws':'lws','lws':'uws','lh':'ll','ll':'lh','h12':'l12','l12':'h12','pnh':'pnl','pnl':'pnh','h3':'l3','l3':'h3','nnh':'nnl','nnl':'nnh','wH':'wL','wL':'wH','s1h':'s1l','s1l':'s1h','Hh':'Hl','Hl':'Hh','dh':'dl','dl':'dh'}
    mir=lambda e:re.sub(r'[<>]',lambda m:sw[m[0]],re.sub(r'\b[A-Za-z]\w*\b',lambda m:tok.get(m[0],m[0]),e))
    b={(sk(x[4])):(sk(x[8]),x[2]) for x in L2 if x[0]=='B'};mm=[(b[sk(mir(x[4]))][1],x[2]) for x in L2 if x[0]=='S' and sk(mir(x[4])) in b]
    print('点検: 仮説',len(L2),'買',sum(x[0]=='B' for x in L2),'売',sum(x[0]=='S' for x in L2),'/ 入口か決済の式が既存と同じ',bad,'/ 反転の形',mm);return bad,mm
def cons(b): b=np.asarray(b);return int((b[1:]&b[:-1]).sum())
def build():
    b=Box();F=b.F;X=feats2(b.A,F);G={**F,**X};F2={k:v for k,v in G.items()};nan=b.nan;R=[]
    for x in L2:
        en=np.nan_to_num(np.asarray(ev(x[4],F2),float))>0;en=en&~(np.nan_to_num(P(en))>0)&b.ok   # 条件が新しくそろった時だけ
        md,px=(0,nan) if not x[5] else (1 if x[5][0]=='L' else 2,np.asarray(ev(x[5][2:],F2),float));sg=1 if x[0]=='B' else -1
        r=sim(b.A.o,b.A.h,b.A.l,F['bar'],F['i0'],np.flatnonzero(en),md,px,np.asarray(ev(x[6],F2),float),np.asarray(ev(x[7],F2),float) if x[7] else nan,np.nan_to_num(np.asarray(ev(x[8],F2),float))>0,sg,b.last1,F['a']);R.append((np.array(r,float).reshape(-1,8),int(en.sum())))
    return b,R
if __name__=='__main__':
    skel();b,R=build();F=b.F;day=pd.DatetimeIndex(F['day']);ds=b.A.D.index[(b.A.D.index>='2023-01-20')];mon=ds.to_period('M');rows=[];DR={}
    for x,(r,ns) in zip(L2,R):
        k=r[:,0].astype(int);r=r[day[k]>=ds[0]];k=r[:,0].astype(int);R_=r[:,3]/r[:,4];s=pd.Series(R_).groupby(day[k]).sum().reindex(ds).fillna(0);DR[x[2]]=s.values;M=s.groupby(mon).sum();e=s.cumsum();w=r[:,3]>0;y=s.groupby(ds.year).sum()
        rows.append(dict(売買='買' if x[0]=='B' else '売',考え方=x[1],仮説=x[2],なぜ=x[3],決済の理由=x[9],合図=ns,回数=len(r),y23=y.get(2023),y24=y.get(2024),y25=y.get(2025),マイナス月=int((M<0).sum()),隣り合う=cons(M<0),最悪月=M.min(),最大下落=(e-e.cummax()).min(),勝率=w.mean()*100 if len(r) else np.nan,勝pips=r[w,3].mean()*10 if w.any() else np.nan,負pips=r[~w,3].mean()*10 if (~w).any() else np.nan,保有h=(r[:,2]-r[:,1]).mean()/60 if len(r) else np.nan,引け決済=(r[:,5]==3).mean()*100 if len(r) else np.nan))
    T=pd.DataFrame(rows);T.round(2).to_csv('box2_list.csv',index=False);D_=pd.DataFrame(DR,index=ds);D_.to_pickle(S+'box2_day.pkl');pd.set_option('display.width',250);pd.set_option('display.unicode.east_asian_width',True)
    c=[x for x in T.columns if x not in('なぜ','決済の理由','考え方','合図')];T['計']=T.y23+T.y24+T.y25;print(T.sort_values('計',ascending=False)[c+['計']].round(1).to_string(index=False))
    print('回数30未満',int((T.回数<30).sum()),'/ 3年とも黒字',int(((T.y23>0)&(T.y24>0)&(T.y25>0)).sum()));print(T.groupby('売買')[['y23','y24','y25','回数']].sum().round(1).to_string());C=np.corrcoef(D_.values.T);iu=np.triu_indices(len(C),1);print('日ごとの損益の相関 中央',np.nanmedian(C[iu]).round(3),'0.5超の組',int((C[iu]>.5).sum()))
