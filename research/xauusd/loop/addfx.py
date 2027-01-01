"""部品の追加1: 通貨の束。決めごとは README.md。使い方: addfx.py look(先読みの点検)| make(追加分を作り、封印のデータへ足す)"""
import os,sys,json,shutil,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../../fx',H+'/../mine',H+'/..']
import fx,rb_path
M=rb_path.M;D20=920
def closes(ms,cut=None):
    yr=pd.to_datetime(ms,unit='ms').year;Y=range(max(2005,int(yr.min())),int(yr.max())+1);nt=ms//60000;o=[]
    for j,c in enumerate(fx.PAIR):
        t,b,a=fx.raw(c,Y)
        if cut is not None: m=t<cut//60000;t,b,a=t[m],b[m],a[m]
        i=np.searchsorted(t,nt)-1;v=np.log((b[np.maximum(i,0),3]+a[np.maximum(i,0),3])/2);v[(i<0)|(nt-t[np.maximum(i,0)]>35)]=np.nan;o.append(-v if fx.INV[j] else v)
    return np.stack(o,1)
def parts(ms,x,b,cut=None):
    """戻り: きっかけ [(名前,上,下)]、場面 [(名前,真偽)]"""
    X=closes(ms,cut);T,F={},{};n=len(ms)
    for g in np.unique(b):
        k=b==g;S=lambda v:pd.Series(v).reset_index(drop=True);lg=S(np.log(np.asarray(x,float)[k]));C=pd.DataFrame(X[k],columns=fx.CUR);u=C.mean(axis=1,skipna=False);gb=lg-u;risk=C[['AUD','NZD','CAD']].mean(axis=1,skipna=False)-C[['JPY','CHF']].mean(axis=1,skipna=False)
        sd=lambda v,L:v.diff(L).rolling(D20,min_periods=D20//2).std();z=lambda v,L:v.diff(L)/sd(v,L);on=lambda c:(lambda c:c&~c.shift(fill_value=False))(c.fillna(False).astype(bool))
        def t(nm,a,d): T.setdefault(nm,(np.zeros(n,bool),np.zeros(n,bool)));T[nm][0][k]=on(a).values;T[nm][1][k]=on(d).values
        def f(nm,a): F.setdefault(nm,np.zeros(n,bool));F[nm][k]=a.fillna(False).astype(bool).values
        for L,d in((46,'1日'),(230,'5日'),(D20,'20日')):
            for nm,v in(('ドル全体の端',u),('通貨で測った金の端',gb)): r=v.shift().rolling(L,min_periods=L//2);t(f'{nm} {d}',v>r.max(),v<r.min())
        for L,d in((2,'1時間'),(8,'4時間'),(46,'23時間')):
            q=C.diff(L);ok=q.notna().all(axis=1);t(f'7通貨がそろう {d}',(q>0).all(axis=1)&ok,(q<0).all(axis=1)&ok);a,c,e=z(gb,L),z(u,L),z(lg,L)
            t(f'金だけ動いた {d}',(a>2)&(c.abs()<.5),(a<-2)&(c.abs()<.5));t(f'ドルだけ動いた {d}',(c>2)&(e.abs()<.5),(c<-2)&(e.abs()<.5))
        for L,d in((8,'4時間'),(46,'23時間')): a=z(risk,L);t(f'気分の急変 {d}',a>2,a<-2)
        for c in('JPY','CHF'): a=z(C[c]-C.drop(columns=c).mean(axis=1,skipna=False),8);t(f'{c}だけ急変 4時間',a>2.5,a<-2.5)
        v=C.diff().abs().mean(axis=1,skipna=False);r=v.rolling(8,min_periods=8).mean()/v.rolling(D20,min_periods=D20//2).mean();h=lg.diff(8);j=on(r>2);t('通貨の揺れが倍増',j&(h>0),j&(h<0))
        for nm,v in(('ドル安',u),('通貨で測った金が高い',gb),('気分が良い',risk)): a=v.rolling(D20,min_periods=D20//2).mean();f(nm,v>a);f(nm+'の逆',v<a)
        r1=C.diff().abs().mean(axis=1,skipna=False);r=r1.rolling(46,min_periods=23).mean()/r1.rolling(D20,min_periods=D20//2).mean();f('通貨の揺れが大きい',r>1.2);f('通貨の揺れが小さい',r<.8)
        p=C.diff(46).std(axis=1,skipna=False);r=p/p.rolling(D20,min_periods=D20//2).mean();f('通貨がばらける',r>1.2);f('通貨がまとまる',r<.8)
    return T,F
def packed(Z):
    T,F=parts(Z['ms'],Z['x'],Z['b']);return list(T),list(F),np.packbits(np.array([v for p in T.values() for v in p]),axis=1),np.packbits(np.array(list(F.values())),axis=1)
if __name__=='__main__':
    if sys.argv[1]=='look':
        for p in('lex_past.npz','lex_select.npz'):
            Z=np.load(M+p);ms,x,b=Z['ms'],Z['x'],Z['b'];T,F=parts(ms,x,b)
            for q in(.31,.58,.93):
                i=int(len(ms)*q);U,G=parts(ms[:i],x[:i],b[:i],ms[i-1]);print(p,pd.Timestamp(ms[i-1],unit='ms'),'食い違い',[k for k in T if (T[k][0][:i]!=U[k][0]).any() or (T[k][1][:i]!=U[k][1]).any()]+[k for k in F if (F[k][:i]!=G[k]).any()],flush=True)
            for k,v in T.items(): print('  ',k,[[int(w[b==j].sum()) for j in np.unique(b)] for w in v])
            print('  場面の割合',{k:round(float(v.mean()),2) for k,v in F.items()})
    else:
        for p in('lex_past.npz','lex_select.npz'): t,f,A,B=packed(np.load(M+p));np.savez(M+'addfx_'+p,T=A,F=B)
        json.dump(dict(T=[[k,'通貨の束'] for k in t],F=[[k,'通貨の束'] for k in f]),open(H+'/added.json','w'),ensure_ascii=False,indent=0)
        q=M+'lex_seal.npz';bak=M+'lex_seal_before_addfx.npz'
        if os.path.exists(bak): sys.exit('封印のデータには既に足してある')
        shutil.copy2(q,bak);Z=np.load(bak);o={k:Z[k] for k in Z.files};t2,f2,A,B=packed(o);assert t2==t and f2==f and A.shape[1]==o['T'].shape[1];o['T'],o['F']=np.r_[o['T'],A],np.r_[o['F'],B];np.savez(q,**o);print('きっかけ',len(t),'場面',len(f),'封印のデータに足した(中身は表示しない)')
