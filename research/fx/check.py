"""データと先読みの点検。使い方: check.py data | check.py look A|B
data: 組・年ごとの本数、BidとAskの逆転、値の飛び、三角の食い違い。look: 途中で切っても持ち高が変わらないか"""
import sys,os,glob,numpy as np,pandas as pd,fx
def data():
    bad=0;n=0
    for f in sorted(glob.glob(fx.W+'fxm5/*.npz')):
        if '.tmp' in f: continue
        Z=np.load(f);t,b,a=Z['t'],Z['b'],Z['a'];n+=1;r=np.abs(np.diff(np.log(b[:,3])));inv=int((a[:,0]<b[:,0]).sum()+(a[:,3]<b[:,3]).sum());hl=int((b[:,1]<b[:,2]).sum());dup=int((np.diff(t)<=0).sum());wk=(t//1440+3)%7;flat=float((b[:,1]==b[:,2]).mean())
        if inv or hl or dup or r.max()>.03 or len(t)<60000: bad+=1;print(os.path.basename(f),'本数',len(t),'逆転',inv,'高安逆',hl,'重複',dup,'最大の5分の動き',round(float(r.max()),4),pd.to_datetime(int(t[1:][r.argmax()])*60000,unit='ms'),'土曜',int((wk==5).sum()),'動きなし',round(flat,3))
    print('ファイル',n,'印のついたもの',bad)
def look(side):
    """データを途中の時刻で切ったBoxを作り、そこまでの持ち高が元と同じかを見る"""
    import ideas;B=fx.Box(side);P={k:f(B) for k,f in ideas.ALL.items()};raw,fred=fx.raw,fx.fred;n=len(B.ms);rng=np.random.default_rng(1);tot=0
    for cut in B.ms[np.sort(rng.integers(n//5,n-10,3))]:
        fx.raw=lambda c,y:(lambda t,b,a:(t[t<cut//60000],b[t<cut//60000],a[t<cut//60000]))(*raw(c,y));fx.fred=lambda s,l:(lambda t,v:(t[t<=cut],v[t<=cut]))(*fred(s,l));C=fx.Box(side);m=(B.ms<=cut)&(B.ms>cut-40*86400000)
        for k,f in ideas.ALL.items():
            q=f(C);d=int((np.abs(np.nan_to_num(P[k][m])-np.nan_to_num(q[m]))>1e-9).any(1).sum());tot+=d
            if d: print('食い違い',k,pd.to_datetime(int(cut),unit='ms'),d,'/',int(m.sum()))
        v=int((np.abs(np.nan_to_num(B.vol[m])-np.nan_to_num(C.vol[m]))>1e-12).any(1).sum());tot+=v;print(pd.to_datetime(int(cut),unit='ms'),'大きさの食い違い',v)
    print('先読みの点検 食い違いの合計',tot)
if __name__=='__main__': data() if sys.argv[1]=='data' else look(sys.argv[2])
