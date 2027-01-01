"""181巡目: 金利を変えた後の数日〜数週間。決めごとは ../xauusd/TICK_RESULTS.md。使い方: rate181.py"""
import re,html,os,numpy as np,pandas as pd,fx,season176 as q
C=fx.W+'cbp/';D=pd.Timestamp
def changes():
    f=lambda n:pd.read_csv(C+n,index_col=0,parse_dates=True,na_values='.').iloc[:,0].dropna();us=pd.concat([f('us1.csv'),f('us2.csv')]);us=us[~us.index.duplicated()];o={}
    # 2008-12-16 は 1.00 の1点から 0〜0.25 の幅へ。上限で -0.75 と数える
    b=pd.read_csv(C+'boe.csv');b=pd.Series(b.IUDBEDR.values,index=pd.to_datetime(b.DATE,format='%d %b %Y'));t=open(C+'boc.csv',encoding='utf-8-sig').read();k=pd.Series({D(a):float(v) for a,v in re.findall(r'"(\d{4}-\d\d-\d\d)","([\d.]+)"',t)})
    S=dict(USD=us,EUR=f('ecb_dfr.csv'),GBP=b,CAD=k)
    for c,s in S.items(): s=s.sort_index()['2004':'2024'];d=s.diff();o[c]=d[d.abs()>=.05]
    h=open(C+'rba.html',encoding='utf-8').read();R={}
    for r in re.findall(r'<tr.*?</tr>',h,re.S):
        x=[html.unescape(re.sub('<[^>]*>','',v)).strip().replace('\xa0',' ').replace('−','-').replace('–','-') for v in re.findall(r'<t[dh].*?</t[dh]>',r,re.S)]
        try: d=pd.to_datetime(x[0],format='%d %b %Y')
        except Exception: continue
        m=re.fullmatch(r'\+?(-?\d+\.\d+)',x[1])
        if m and abs(float(m[1]))>=.05: R[d]=float(m[1])
    o['AUD']=pd.Series(R).sort_index()['2004':'2024'];return o
def legs(S,ccy,day,hold,s,sh):
    """戻り: 日ごとの損益(1日の揺れの倍数)"""
    W={j:(-1/8 if fx.CUR[j]!=ccy else 7/8) for j in range(7)} if ccy!='USD' else {j:-1/7 for j in range(7)};o=[]
    for j,w in W.items():
        m=S.T[j+1];d=m.d;a=int(d.searchsorted(day,'right'))+sh;e=a+hold
        if not(d[0]<=day<=d[-1]) or not(0<=a<e<len(d)) or (d[a]-day).days>100+abs(sh)*2: return None
        y=q.pay(m,m.i[a],m.i[e],w*s)
        if y is None: return None
        o.append(y)
    return pd.concat(o).groupby(level=0).sum()
def gold(S,day,hold,s,sh):
    m=S.T[0];d=m.d;a=int(d.searchsorted(day,'right'))+sh;e=a+hold
    return q.pay(m,m.i[a],m.i[e],s) if d[0]<=day<=d[-1] and 0<=a<e<len(d) else None
def test(Ss,EV,f,sh):
    ev,dy=[],[]
    for S in Ss:
        R,Y=[],[]
        for c,day,s in EV:
            z=[f(S,c,day,h,s,sh) for h in(5,20)]
            if any(v is None for v in z): continue
            y=pd.concat(z).groupby(level=0).sum()/2;R.append(y.sum());Y.append(y)
        ev.append(np.array(R));dy.append((pd.concat(Y).groupby(level=0).sum() if Y else pd.Series(dtype=float)).reindex(S.ud).fillna(0.))
    return ev,dy
if __name__=='__main__':
    X=changes();[print(c,len(s),str(s.index[0])[:10],s.iloc[:3].round(2).tolist(),str(s.index[-1])[:10]) for c,s in X.items()];Ss=[q.Side(s,fx.Box(s)) for s in 'AB'];SH=[k for k in range(-60,61,5) if k]
    size=lambda d:float(np.sign(d)*min(abs(d)/.25,2));A=[(c,t,size(v)) for c,s in X.items() for t,v in s.items()];T=[(c,t,size(v)) for c,s in X.items() for t,v,p in zip(s.index[1:],s.values[1:],s.values[:-1]) if v*p<0];F=legs;G=lambda S,c,d,h,s,sh:gold(S,d,h,s,sh)
    U=[(c,t,-s) for c,t,s in A if c=='USD'];L=[('続き 全部',A,F),('続き 利上げ',[x for x in A if x[2]>0],F),('続き 利下げ',[x for x in A if x[2]<0],F),('転換',T,F),('金 米国の変更',U,G),('金 利上げの後の売り',[x for x in U if x[2]<0],G),('金 利下げの後の買い',[x for x in U if x[2]>0],G)]+[('続き '+c,[x for x in A if x[0]==c],F) for c in X]
    def gain(d): return [round(Ss[k].g.gain(d[k].values,(Ss[1-k].g.c[Ss[1-k].g.wk].std(),d[1-k].values[Ss[1-k].g.wk].std())),3) for k in(0,1)]
    for nm,E,f in L:
        ev,dy=test(Ss,E,f,0);a=np.concatenate(ev)
        if min(map(len,ev))<2: print(nm,[len(x) for x in ev],'回数が足りない');continue
        v=[x.mean() for x in ev];t=a.mean()/(a.std(ddof=1)/len(a)**.5);W=[min(x.mean() for x in test(Ss,E,f,sh)[0]) for sh in SH];pos=np.mean(np.array(W)<min(v))*100;print(nm,'回数',[len(x) for x in ev],'1回の費用後',np.round(v,3),'平均÷誤差',round(t,2),'位置',round(pos),'差',gain(dy),'★' if min(v)>0 and t>=2 and pos>90 else '',flush=True)
