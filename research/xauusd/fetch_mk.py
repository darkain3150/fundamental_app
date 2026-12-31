"""74巡目: ほかの市場の1時間足(Dukascopy、Bid)を年ごとに取る。APIキー不要。保存先 $XAU_WORK/mk"""
import os,subprocess,sys
O=os.environ['XAU_WORK'].rstrip('/')+'/mk';os.makedirs(O,exist_ok=True);bad=[]
for c in(sys.argv[1:] or('xagusd','eurusd','audusd','usdjpy','ustbondtrusd','lightcmdusd','usa500idxusd')):
    for y in range(2014,2027):
        a,b=(f'{y}-07-01' if y==2014 else f'{y}-01-01'),(f'{y+1}-01-01' if y<2026 else '2026-12-02');f=f'{c}_{y}';p=f'{O}/{f}.csv'
        if os.path.exists(p): continue
        for _ in range(3):
            r=subprocess.run(['npx','-y','dukascopy-node@1.52.0','-i',c,'-from',a,'-to',b,'-t','h1','-f','csv','-r','3','-rp','2000','-dir',O+'/tmp','-fn',f],capture_output=True,text=True,timeout=600)
            if os.path.exists(f'{O}/tmp/{f}.csv'): os.replace(f'{O}/tmp/{f}.csv',p);print(f,os.path.getsize(p),flush=True);break
        else: bad.append(f);print('失敗',f,(r.stdout+r.stderr)[-200:],flush=True)
print('失敗',bad);print('終了')
