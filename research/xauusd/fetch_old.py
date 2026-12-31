"""60巡目: 2015-01〜2021-06 の1分足(Dukascopy)と DFF・FOMCの日程。APIキー不要。保存先は $XAU_WORK/old"""
import os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
O=os.environ['XAU_WORK'].rstrip('/')+'/old';os.makedirs(O,exist_ok=True)
J=[]
for y in range(2015,2022):
    for h,(a,b) in enumerate(((f'{y}-01-01',f'{y}-07-01'),(f'{y}-07-01',f'{y+1}-01-01'))):
        if y==2021 and h: continue
        J+=[('xauusd','bid',a,b,f'xb{y}{h}'),('xauusd','ask',a,b,f'xa{y}{h}'),('usdjpy','bid',a,b,f'j{y}{h}')]
def one(j):
    c,p,a,b,f=j;q=f'{O}/{f}.csv'
    if os.path.exists(q): return f,1
    for _ in range(3):
        r=subprocess.run(['npx','-y','dukascopy-node@1.52.0','-i',c,'-p',p,'-from',a,'-to',b,'-t','m1','-f','csv','-r','3','-rp','2000','-dir',O+'/tmp','-fn',f],capture_output=True,text=True)
        if os.path.exists(f'{O}/tmp/{f}.csv'): os.replace(f'{O}/tmp/{f}.csv',q);print(f,os.path.getsize(q),flush=True);return f,1
        time.sleep(3)
    print('失敗',f,r.stderr[-200:],flush=True);return f,0
if __name__=='__main__':
    U=[('https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF&cosd=2015-01-01&coed=2021-07-31','dff.csv')]+[(f'https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm',f'fomc{y}.html') for y in range(2015,2021)]
    for u,f in U: print(f,subprocess.run(['curl','-sS','--fail','--retry','3','-o',f'{O}/{f}',u],capture_output=True,text=True).stderr or os.path.getsize(f'{O}/{f}'),flush=True)
    with ThreadPoolExecutor(6) as P: r=list(P.map(one,J))
    print('終了 失敗',[f for f,k in r if not k])
