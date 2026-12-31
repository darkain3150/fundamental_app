"""T049: 自作の個別の仮説とユーザー提示のロジックを、同じ物差し(日ごとの時価のR、2023-03〜2025-12の34か月)で並べる。1分単位の口座より甘い近似(日中の含み損は日末でしか見ない)。
基準: リスク0.3〜2.5%を0.05%刻み。原文の読みの連続なし+(8.5割か平均2%)、1日3.5%・初期比7%以内。"""
import os,pickle,numpy as np,pandas as pd,importlib
import user_dc as DC,why
S=os.environ['XAU_WORK'].rstrip('/')+'/';DS=DC.DS;con=lambda b:int((b[1:]&b[:-1]).sum());RS=np.arange(.003,.0251,.0005)
q=(DS>=pd.Timestamp('2023-03-01'));mo=pd.factorize(DS[q].to_period('M'))[0]
@DC.njit(cache=True)
def core(d,mo,RS):
    hi=-9.;np_=0
    for f in RS:
        E=1.;s0=1.;M=[];lo=1.;w=0.
        for i in range(len(d)):
            if i and mo[i]!=mo[i-1]:
                M.append(E/s0-1)
                if E>=1.1: E=1.
                s0=E
            E*=1+f*d[i];lo=min(lo,E);w=min(w,f*d[i])
        M.append(E/s0-1);M=np.array(M)
        if lo>=.93 and w>=-.035:
            a=M<0;b=(M>=0)&(M<.01);bad=0
            for i in range(1,len(M)): bad+=(a[i] and a[i-1])+(b[i] and b[i-1])
            hi=max(hi,M.mean()*100)
            if bad==0 and ((M>=.02).mean()>=.85 or M.mean()>=.02): np_+=1
    return hi,np_
def rul(D):
    d=np.asarray(D,float)[q];hi,ps=core(d,mo,RS)
    m=pd.Series(d).groupby(mo).sum().values;y=[round(float(d[DS[q].year==z].sum()),1) for z in(2023,2024,2025)]
    return dict(計=round(d.sum(),1),年=y,シャープ=round(d.mean()/(d.std() or 1)*252**.5,2),マイナス月=int((m<0).sum()),連続=con(m<0),上限内の月平均=round(hi,2),基準=ps)
def go(rows): return pd.DataFrame([dict(名=n_,**rul(D)) for n_,D in rows])
if __name__=='__main__':
    A=[];ld=lambda f:pickle.load(open(S+f+'.pkl','rb'))
    for f in('life60','life15'): ds,U=ld(f);assert ds.equals(DS);A+=[((f,)+k[1:],v) for k,v in U.items() if k[0]=='B']
    for f in('free10','life11','box14','box15'): ds,U=ld(f);assert ds.equals(DS);A+=[((f,)+(k if len(k)<3 else k[1:]),v[1] if isinstance(v,tuple) else v) for k,v in U.items() if isinstance(k,tuple)]
    R=go(A);R['売買']=[k[-2] for k in R.名];R.to_csv('cmp_user_list.csv',index=False)
    print('自作の個別の仮説',len(R),'買い',int((R.売買=='B').sum()),'黒字',int((R.計>0).sum()),'3年とも黒字',int(R.年.map(lambda y:min(y)>0).sum()),'シャープ1以上',int((R.シャープ>=1).sum()),'1.5以上',int((R.シャープ>=1.5).sum()),'2以上',int((R.シャープ>=2).sum()),'基準を満たす',int((R.基準>0).sum()),'シャープ中央',round(R.シャープ.median(),2));print(R.sort_values('シャープ',ascending=False).head(8).to_string());print('上限内の月平均の上位',R.sort_values('上限内の月平均',ascending=False)[['名','上限内の月平均','シャープ']].head(4).to_string())
    B=[('T046 H4 20本+2R 買い',importlib.import_module('user_h4').run()[1])]
    for ex in DC.EXs:
        for sd in('両','買い'): B.append((f'T047 {ex} {sd}',DC.run(ex,side=sd)[1]))
    CH=importlib.import_module('user_ch');F5=importlib.import_module('user_55');RB=importlib.import_module('user_rb');FR=importlib.import_module('user_fr');FB=importlib.import_module('user_fb');V=importlib.import_module('user_vol')
    pick=lambda z:next(x for x in z if isinstance(x,np.ndarray) and len(x)==len(DS))
    for tf in('1時間','4時間'):
        for s,nm in((0,'両'),(1,'買い')): B.append((f'T041 {tf} EMA {nm}',pick(CH.run(tf,True,side=s))))
    B.append(('T044 55本 両',pick(F5.run())));B.append(('T044 55本 買い',pick(F5.run(only=1))));B.append(('T043 H1レンジ 両',pick(RB.run())));B.append(('T045 フラクタル 両',pick(FR.run())));B.append(('T039 フェイク 両',pick(FB.run())))
    for tf in V.TFS if hasattr(V,'TFS') else []:
        try: z=V.go(*[x for x in V.sig(tf)[:2]]);B.append((f'T042 出来高 {tf}',pick(z)))
        except Exception as e: print('T042',tf,repr(e)[:80])
    print(go(B).to_string());b=go(B);w=b.シャープ.iloc[0];print('T046より シャープが高い自作',int((R.シャープ>=w).sum()),'T047 2R買いより',int((R.シャープ>=b[b.名=='T047 2R 買い'].シャープ.iloc[0]).sum()))
