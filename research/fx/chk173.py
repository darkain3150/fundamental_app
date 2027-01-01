"""173巡目の照合: 節目の表から作った取引(force172)と、元の5分足から組み直した取引(month173)を1件ずつ突き合わせる。使い方: chk173.py A|B"""
import sys,io,contextlib,numpy as np,pandas as pd,month173 as m
S=sys.argv[1];src=open('force172.py').read().split("# 1 仲値")[0];G={'__file__':'force172.py','__name__':'f'};exec(compile(src,'force172.py','exec'),G);f2=open('force172.py').read();i=f2.index("# 2 月末");j=f2.index("for j in(0,2,1,4,3,5,6,7): p('2 月末'");exec(f2[i:j],G);got=[]
G['run']=lambda mm,a,z,s:got.append((mm,np.asarray(a),np.asarray(z),np.asarray(s)))
m.stops('lex_past.npz','lex_select.npz');a,b,yr=m.PER[S]
for c in range(int(sys.argv[2]) if len(sys.argv)>2 else 7):
    got.clear();mm=G['T'][c+1];G['f2'](mm,True);R=[]
    for q,(x,A,Z,s) in enumerate(got):
        k=(Z>A)&(Z<len(mm.ms))&(s!=0);A,Z,s=A[k].astype(int),Z[k].astype(int),s[k];k=(mm.b[A]==mm.b[Z])&mm.ok[A]&np.isfinite(mm.u[A])&(mm.ms[Z]-mm.ms[A]<4*86400000);A,Z,s=A[k],Z[k],s[k];R.append(pd.DataFrame(dict(a=mm.ms[A],h=(mm.ms[Z]-mm.ms[A])/36e5,g=s*(mm.x[Z]-mm.x[A])/mm.u[A],w=s)))
    R=pd.concat(R).round({'h':2});P=m.Px(c,yr);t=m.month([P],a,b);t=m.cut(t);t['a']=pd.DatetimeIndex(t.a).as_unit('ms').asi8
    D=m.days(a,b);H={};lo=lambda x:pd.DatetimeIndex(pd.to_datetime(x,unit='ms',utc=True)).tz_convert(m.LO)
    t['key']=t.a.astype(str)+np.where(t.k<3,'前',t.k.astype(str));R['key']=R.a.astype(str)+np.where(~((lo(R.a).hour==16)&(lo(R.a).minute==0)&(R.h<7)),'前',(R.h/2+2).astype(int).astype(str))
    R=R[~((R.key.str.endswith('前'))&False)];u=t.merge(R,on='key',how='outer',suffixes=('1','2'),indicator=True);ok=u[u._merge=='both'];print(S,m.fx.CUR[c],'別コード',len(t),'節目の表',len(R),'一致',len(ok),'損益の差の最大',round(float((ok.g1*3-ok.g2).abs().max()),4),'平均',round(float((ok.g1*3-ok.g2).abs().mean()),5),'向きの違い',int((np.sign(ok.w1)!=np.sign(ok.w2)).sum()),'別コードだけ',[str(pd.Timestamp(int(x),unit='ms')) for x in u[u._merge=='left_only'].a1.head(6)],'表だけ',[str(pd.Timestamp(int(x),unit='ms')) for x in u[u._merge=='right_only'].a2.head(6)],flush=True)
    if c==0:
        z=u.copy();T=lambda x:pd.to_datetime(x,unit='ms',errors='coerce',utc=True).dt.tz_convert(m.LO);z['t1']=T(z.a1);z['t2']=T(z.a2);e=ok[(ok.g1*3-ok.g2).abs()>.01];print('差の大きいもの');print(pd.DataFrame(dict(t=T(e.a1),key=e.key.str[-1],g1=e.g1*3,g2=e.g2,h=e.h,w1=e.w1*3,w2=e.w2)).to_string())
        L=z[z._merge=='left_only'];Q=z[z._merge=='right_only'];print('別コードだけ: 段ごと',L.k.value_counts().to_dict());print('表だけ: 保有時間ごと',Q.h.value_counts().to_dict(),'曜日',Q.t2.dt.dayofweek.value_counts().to_dict())
        x=L[~((L.k==5))];print(pd.DataFrame(dict(t=x.t1,k=x.k,w=x.w1)).head(30).to_string());x=Q[(Q.h<6)|(Q.key.str.endswith('前'))];print(pd.DataFrame(dict(t=x.t2,h=x.h,w=x.w2)).head(30).to_string())
