"""様子を見る。status.py / 記録をリポジトリへ写す: status.py save / 何か起きるまで待つ: status.py watch 分"""
import os,sys,json,time,shutil,gzip
H=os.path.dirname(os.path.abspath(__file__));W=os.environ['XAU_WORK']+'/loop/';S=H+'/state/'
def age(): p=W+'ledger.jsonl';return (time.time()-os.path.getmtime(p))/60 if os.path.exists(p) else 1e9
def show():
    L=sum(1 for _ in open(W+'ledger.jsonl')) if os.path.exists(W+'ledger.jsonl') else 0;print('研究',L,'最後の記録から(分)',round(age(),1),'★' if os.path.exists(W+'STAR.json') else '')
    if os.path.exists(W+'lessons.jsonl'):
        for x in open(W+'lessons.jsonl').readlines()[-3:]: print(x.strip())
def save():
    os.makedirs(S,exist_ok=True)
    with open(W+'ledger.jsonl','rb') as a,gzip.open(S+'ledger.jsonl.gz','wb') as b: shutil.copyfileobj(a,b)   # 種と探し方があるので、同じ結果を作り直せる
    for f in('lessons.jsonl','sent.jsonl','STAR.json'):
        if os.path.exists(W+f): shutil.copy(W+f,S+f)
    print('写した',os.listdir(S))
def watch(m):
    t=time.time();star=os.path.exists(W+'STAR.json')
    while time.time()-t<m*60:
        if not star and os.path.exists(W+'STAR.json'): print('★');break
        if age()>20 and time.time()-t>1200: print('止まっている');break
        time.sleep(30)
    show()
if __name__=='__main__':
    a=sys.argv[1] if len(sys.argv)>1 else '';save() if a=='save' else watch(float(sys.argv[2])) if a=='watch' else show()
