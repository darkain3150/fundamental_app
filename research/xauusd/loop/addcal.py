"""部品の追加2: 期限と休場。決めごとは README.md。使い方: addcal.py look | make(追加分を作り、封印のデータへ足す)"""
import os,sys,json,shutil,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../../fx',H+'/../mine',H+'/..']
import rb_path
M=rb_path.M;D=pd.Timestamp;BD=pd.offsets.BDay;DAY=pd.Timedelta(days=1);NAME='期限と休場'
def scenes(ms):
    from season176 import DIW,CNY,HOL
    L=pd.to_datetime(ms,unit='ms',utc=True);lo,ny=L.tz_convert('Europe/London'),L.tz_convert('America/New_York');d=lo.tz_localize(None).normalize();u=pd.DatetimeIndex(d.unique());Y=range(int(d.year.min())-1,int(d.year.max())+2);assert max(Y)<=2030
    span=lambda P:d.isin([x for x in u if any(a<=x<=b for a,b in P)]);me=lambda y,m:(D(y,m,1)+pd.offsets.MonthEnd(0)+DAY)-BD(1)
    bt=lambda a,b:[(D(y,*a),D(y,*b)) for y in Y];q=[me(y,m) for y in Y for m in(3,6,9,12)];F={}
    if max(d).year>2024: DIW,CNY=later(max(Y))
    F['ディワリの前']=span([(x-20*BD(),x-2*DAY) for x in DIW]);F['旧正月の前']=span([(x-20*BD(),x-DAY) for x in CNY]);F['年末の税の期限前']=span([(me(y,12)-9*BD(),D(y,12,31)) for y in Y]);F['1月の最初の10営業日']=span([(D(y,1,1),D(y,1,1)-BD(1)+10*BD()) for y in Y]);F['日本の決算の前']=span([(me(y,m)-9*BD(),me(y,m)) for y in Y for m in(3,9)]);F['金の夏枯れ']=span(bt((6,15),(7,31)))
    F['四半期末の前3営業日']=span([(x-2*BD(),x) for x in q]);F['四半期末の後3営業日']=span([(x+DAY,x+3*BD()) for x in q]);F['商品指数の入れ替え']=span([(D(y,1,1)-BD(1)+5*BD(),D(y,1,1)-BD(1)+10*BD()) for y in Y]);c=[x for y in Y for m in range(1,13) for x in(D(y,m,15),me(y,m))];F['国債の利払い']=span([(x-BD(1),x+BD(1)) for x in c])
    f3=[x+14*DAY for y in Y for m in range(1,13) for x in[D(y,m,1)+pd.Timedelta(days=(4-D(y,m,1).dayofweek)%7)]];F['第3金曜の週']=span([(x-4*DAY,x) for x in f3])
    F['中国の休み']=span([(x-DAY,x+6*DAY) for x in list(CNY)+[D(y,10,1) for y in Y]]);F['日本の連休']=span(bt((1,1),(1,3))+bt((4,29),(5,5))+bt((8,11),(8,16)));F['米国の連休をはさむ']=span([(x-BD(1),x+BD(1)) for x in hol(Y)]);F['年末年始']=span([(D(y,12,24),D(y+1,1,2)) for y in Y])
    F['時差が普段と違う週']=np.array([(a.utcoffset()-b.utcoffset()).total_seconds()!=18000 for a,b in zip(lo[::1],ny)]);return {k:np.asarray(v,bool) for k,v in F.items()}
def hol(Y):
    from season176 import nth,last,easter,obs
    return [x for y in Y for x in [nth(y,1,0,3),nth(y,2,0,3),last(y,5,0),nth(y,9,0,1),easter(y)-2*DAY]+[obs(D(y,7,4)),obs(D(y,12,25)),obs(D(y,1,1))] if x.dayofweek in(0,4)]
def later(end):
    import ephem;from datetime import datetime,timedelta;from season176 import el
    return [next(D(d) for d in (datetime(y,10,17)+timedelta(k) for k in range(30)) if 348<=el(d+timedelta(hours=12.3))<360) for y in range(2005,end+1)],[D((ephem.next_new_moon(datetime(y,1,20,16)).datetime()+timedelta(hours=8)).date()) for y in range(2005,end+1)]
if __name__=='__main__':
    if sys.argv[1]=='look':
        for p in('lex_past.npz','lex_select.npz'):
            Z=np.load(M+p);b=Z['b'];F=scenes(Z['ms']);d=pd.to_datetime(Z['ms'],unit='ms').normalize();print(p,{k:[round(float(v[b==j].mean()),3) for j in np.unique(b)] for k,v in F.items()})
            for k in F: x=sorted(set(d[F[k]&(d.year==(2013 if 'past' in p else 2019))]));print('  ',k,len(x),[str(t)[5:10] for t in x][:13])
    else:
        nm=None
        for p in('lex_past.npz','lex_select.npz'): F=scenes(np.load(M+p)['ms']);nm=list(F);np.savez(M+'addcal_'+p,F=np.packbits(np.array(list(F.values())),axis=1))
        a=json.load(open(H+'/added.json'));bak=M+'lex_seal_before_addcal.npz'
        if os.path.exists(bak) or any(f==NAME for _,f in a['F']): sys.exit('既に足してある')
        shutil.copy2(M+'lex_seal.npz',bak);Z=np.load(bak);o={k:Z[k] for k in Z.files};G=scenes(o['ms']);assert list(G)==nm;g=np.packbits(np.array(list(G.values())),axis=1);assert g.shape[1]==o['F'].shape[1];o['F']=np.r_[o['F'],g];np.savez(M+'lex_seal.npz',**o)
        a['F']+=[[k,NAME] for k in nm];json.dump(a,open(H+'/added.json','w'),ensure_ascii=False,indent=0);print('場面',len(nm),'封印のデータに足した(中身は表示しない)')
