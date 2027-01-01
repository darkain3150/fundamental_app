"""142巡目の準備: ほかの市場の1時間足(Dukascopy、Bid)の 2005〜2014年6月。APIキー不要。保存先 $XAU_WORK/mk05"""
import os,subprocess
from concurrent.futures import ThreadPoolExecutor as T
O=os.environ['XAU_WORK'].rstrip('/')+'/mk05';os.makedirs(O,exist_ok=True)
def one(q):
    c,y=q;f=f'{c}_{y}';p=f'{O}/{f}.csv'
    if os.path.exists(p): return
    for _ in range(3):
        r=subprocess.run(['npx','-y','dukascopy-node@1.52.0','-i',c,'-from',f'{y}-01-01','-to',f'{y}-07-01' if y==2014 else f'{y+1}-01-01','-t','h1','-f','csv','-r','3','-rp','2000','-dir',f'{O}/tmp','-fn',f],capture_output=True,text=True,timeout=900)
        if os.path.exists(f'{O}/tmp/{f}.csv'): os.replace(f'{O}/tmp/{f}.csv',p);print(f,os.path.getsize(p),flush=True);return
    print('失敗',f,(r.stdout+r.stderr)[-200:],flush=True)
with T(4) as e: list(e.map(one,[(c,y) for c in('xagusd','eurusd','audusd','usdjpy','gbpusd','usdchf','usdcad','nzdusd') for y in range(2005,2015)]))
print('終了')
