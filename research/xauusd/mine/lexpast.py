"""144巡目の準備: 2005〜2014年の節目の表と、広げた語彙の部品。ない材料は判定なしのまま(補わない)"""
import glob,os,json,numpy as np,pandas as pd,rb_path,feat,lexb
M=rb_path.M;R=feat.g.R;Z=np.load(M+'past_05.npz');j=Z['j'];b=Z['ms']//1800000;H=pd.Series(np.maximum(Z['C'],Z['O'])).groupby(b).max().values;L=pd.Series(np.minimum(Z['C'],Z['O'])).groupby(b).min().values;q=np.arange(len(j));assert len(H)==len(j)+1
X=pd.DataFrame(dict(ms=Z['ms'][j],O=Z['O'][j],N=Z['N'][j],st=Z['st'][j],cf=np.r_[0,np.cumsum(Z['fin'])][:-1],sc=False,k='past',x=Z['C'][j-1],h=H[:len(j)],l=L[:len(j)]));X['o']=X.x.shift()
def hour(c):
    f=[p for d in('mk05','mk') for p in sorted(glob.glob(f'{R}{d}/{c}_*.csv')) if os.path.getsize(p)>50 and int(p[-8:-4])<=2014]
    if not f: return np.array([0]),pd.Series([np.nan])
    d=pd.concat([pd.read_csv(p) for p in f]);d.columns=[x.lower() for x in d.columns];d=d.drop_duplicates('timestamp').sort_values('timestamp');d=d[(d.high>d.low)|(d.close!=d.close.shift())];print(c,len(f),'個',len(d));return d.timestamp.values+3600000,d.close.reset_index(drop=True)
feat.hour=hour;T,F,Q=lexb.build(X);J=json.load(open(rb_path.HERE+'/lex_parts.json'));assert [k for k,_ in J['T']]==list(T) and [k for k,_ in J['F']]==list(F) and J['Q']==list(Q)
c=len(X)//2;Y=X.iloc[:c].copy();A,B_,C=lexb.build(Y);bad=[k for U,V in((T,A),(F,B_),(Q,C)) for k in U if any((np.asarray(U[k][s])[:c-1]!=np.asarray(V[k][s])[:c-1]).any() for s in range(len(U[k])) if not isinstance(U[k][s],str))];print('先読みの点検 食い違う部品',len(bad),bad[:20])
lexb.pack(X,T,F,Q,(('p1','2006-02-01','2009-01-01'),('p2','2009-01-01','2012-01-01'),('p3','2012-01-01','2015-01-01')),M+'lex_past.npz');cn=np.array([max(v[1].sum(),v[2].sum()) for v in T.values()]);print('節目',len(X),'きっかけ',len(T),'0回',int((cn==0).sum()),'場面が常に偽',sum(not v[1].any() for v in F.values()))
