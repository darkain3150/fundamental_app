"""FX 28組の1分足(Dukascopy、Bid・Ask)を年ごとに取り、5分足にして元のCSVを消す。APIキー不要。続きから再開する。
使い方: fetch_m5.py 番号 全体の数 (保存先 $XAU_WORK/fxm5/組_年.npz。t=UTCの分、b・a=Bid・Askの始値高値安値終値)"""
import os,subprocess,sys,numpy as np,pandas as pd
O=os.environ['XAU_WORK'].rstrip('/')+'/fxm5';k,K=int(sys.argv[1]),int(sys.argv[2]);T=f'{O}/tmp{k}';os.makedirs(T,exist_ok=True)
MAJ='eurusd usdjpy gbpusd audusd usdcad usdchf nzdusd'.split()
CRS='eurjpy gbpjpy audjpy cadjpy chfjpy nzdjpy eurgbp euraud eurcad eurchf eurnzd gbpaud gbpcad gbpchf gbpnzd audcad audchf audnzd cadchf nzdcad nzdchf'.split()
def get(c,y,side):
    f=f'{c}_{y}_{side}';p=f'{T}/{f}.csv';b='2026-12-02' if y==2026 else f'{y+1}-01-01'
    for _ in range(3):
        try: subprocess.run(['npx','-y','dukascopy-node@1.52.0','-i',c,'-from',f'{y}-01-01','-to',b,'-t','m1','-p',side,'-f','csv','-r','3','-rp','2000','-bs','20','-bp','400','-dir',T,'-fn',f],capture_output=True,text=True,timeout=900)
        except subprocess.TimeoutExpired: continue
        if os.path.exists(p) and os.path.getsize(p)>1000:
            d=pd.read_csv(p);os.remove(p);return d
def m5(d):
    d['k']=d.timestamp//300000;g=d.groupby('k');return pd.DataFrame(dict(o=g.open.first(),h=g.high.max(),l=g.low.min(),c=g.close.last(),n=g.size()))
bad=[];J=[(c,y) for L in(MAJ,CRS) for y in [*range(2024,2004,-1),2026,2025] for c in L]
for c,y in J[k::K]:
    q=f'{O}/{c}_{y}.npz'
    if os.path.exists(q): continue
    B,A=get(c,y,'bid'),get(c,y,'ask')
    if B is None or A is None: bad.append((c,y));print('失敗',c,y,flush=True);continue
    only=len(set(B.timestamp)^set(A.timestamp));i=np.intersect1d(B.timestamp,A.timestamp);B=m5(B[B.timestamp.isin(i)].copy());A=m5(A[A.timestamp.isin(i)].copy())
    np.savez_compressed(q+'.tmp.npz',t=B.index.values*5,b=B[['o','h','l','c']].values,a=A[['o','h','l','c']].values,only=only);os.replace(q+'.tmp.npz',q);print(c,y,len(B),'片側だけの分',only,flush=True)
print('終わり 失敗',bad)
