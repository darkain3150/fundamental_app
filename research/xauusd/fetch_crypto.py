"""T012 Binance の公開1分足(2023〜2025年)を取得して1本にまとめる。"""
import os,subprocess,zipfile,io,pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor as TP
S=os.environ['XAU_WORK']+'/ext4/';B='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot/monthly/klines/'
def one(a):
    s,m=a;f=S+f'{s}-{m}.zip'
    if not os.path.exists(f):
        r=subprocess.run(['curl','-sS','-f','-m','60','--retry','3','-o',f+'.p',B+f'{s}/1m/{s}-1m-{m}.zip'],capture_output=True,text=True)
        if r.returncode: return (s,m,r.stderr.strip()[-60:])
        os.replace(f+'.p',f)
    return None
SY=('PAXGUSDT','EURUSDT','BTCUSDT');ms=[str(x) for x in pd.period_range('2022-12','2025-12',freq='M')]
if __name__=='__main__':
    with TP(8) as p: print('失敗',[x for x in p.map(one,[(s,m) for s in SY for m in ms]) if x])
    for s in SY:
        o=[]
        for m in ms:
            f=S+f'{s}-{m}.zip'
            if not os.path.exists(f): continue
            z=zipfile.ZipFile(f);d=pd.read_csv(io.BytesIO(z.read(z.namelist()[0])),header=None,usecols=[0,1,2,3,4,7,8,10],names=['t','o','h','l','c','q','n','bq'] if 0 else None);d.columns=['t','o','h','l','c','q','n','bq'];d=d[pd.to_numeric(d.t,errors='coerce').notna()].astype(float);d['t']=pd.to_datetime(np.where(d.t>1e14,d.t//1000,d.t).astype('int64'),unit='ms');o.append(d)
        d=pd.concat(o).drop_duplicates('t').set_index('t').sort_index();d['srv']=(d.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('7h'));d.to_parquet(S+s+'.pq')
        print(s,len(d),d.index[0],d.index[-1],'欠けた分',int((d.index[-1]-d.index[0])/pd.Timedelta('1min'))+1-len(d),'取引なしの分',f'{(d.n==0).mean()*100:.0f}%','1日の代金の中央(万$)',round(d.q.resample('1D').sum().groupby(lambda x:x.year).median()/1e4).to_dict())
