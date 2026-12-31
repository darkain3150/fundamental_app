"""指標の発表当時の値(ALFRED、キー不要)。robots.txt の Crawl-delay 2秒を守る。保存先 $XAU_WORK/ext3。"""
import os,re,subprocess,time,io
import pandas as pd
W=os.environ['XAU_WORK'].rstrip('/')+'/';os.makedirs(W+'ext3',exist_ok=True)
def get(u):
    time.sleep(2);r=subprocess.run(['curl','-fsSL','--http1.1','-m','40',u],capture_output=True,text=True)
    if r.returncode: raise SystemExit(f'取得失敗 {u} {r.stderr}')
    return r.stdout
for s in 'PAYEMS CPILFESL PCEPILFE UNRATE RSAFS'.split():
    v=sorted(set(re.findall(r'20(?:22|23|24|25)-\d\d-\d\d',get(f'https://alfred.stlouisfed.org/series/downloaddata?seid={s}'))));L=[]
    v=[x for x in v if x>='2022-12-01'];
    for i in range(0,len(v),6):
        b=v[i:i+6];n=len(b);t=get(f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={','.join([s]*n)}&vintage_date={','.join(b)}&cosd={','.join(['2021-06-01']*n)}&coed={','.join(['2025-12-31']*n)}")
        L.append(pd.read_csv(io.StringIO(t),index_col=0))
    x=pd.concat(L,axis=1);x=x.loc[:,~x.columns.duplicated()];x.to_csv(W+f'ext3/{s}.csv');print(s,x.shape,list(x.columns[:2]),list(x.columns[-2:]),flush=True)
