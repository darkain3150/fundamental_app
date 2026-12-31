"""主要通貨の1分足(Dukascopy、Bid)を年ごとに順番に取る。APIキー不要。使い方: fetch_fx.py(保存先は $XAU_WORK/fx)"""
import os,subprocess,sys
O=os.environ['XAU_WORK'].rstrip('/')+'/fx';os.makedirs(O,exist_ok=True);bad=[]
for c in('eurusd','gbpusd','audusd','usdchf','usdjpy'):
    for y in range(2022,2027):
        a,b=(f'{y}-12-01' if y==2022 else f'{y}-01-01'),(f'{y+1}-01-01' if y<2026 else '2026-12-02');f=f'{c}_{y}';p=f'{O}/{f}.csv'
        if os.path.exists(p): continue
        for _ in range(3):
            subprocess.run(['npx','-y','dukascopy-node@1.52.0','-i',c,'-from',a,'-to',b,'-t','m1','-f','csv','-r','3','-rp','2000','-dir',O+'/tmp','-fn',f],capture_output=True,text=True,timeout=900)
            if os.path.exists(f'{O}/tmp/{f}.csv'): os.replace(f'{O}/tmp/{f}.csv',p);print(f,os.path.getsize(p),flush=True);break
        else: bad.append(f)
print('失敗',bad);sys.exit(bool(bad))
