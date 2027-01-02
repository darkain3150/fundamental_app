import re,os
W=os.environ['XAU_WORK'];N=open(W+'/s229/names.txt').read().split('\n');R=[]
for x in sorted(open(W+'/o229.txt')):
    i=int(x[:2]);g=lambda k:float(re.search("'"+k+r"': ([-\d.]+)",x)[1]);y=re.sub(r'20\d\d: ','',re.search(r"'暦の年': \{(.*?)\}",x)[1]).replace(', ','・')
    r=[g(k) for k in('到達','年','月平均','最低','最悪日','群の損','三回以上','最長マイナス')];f=re.search(r"'五条件': ('.*?'|\[.*?\])",x)[1];R.append((i,r,f))
    print('|',N[i],'|',' | '.join(f'{v:g}' for v in r),'|',y,'|' if '守った' in f else '| '+f)
q=[r for i,r,f in R if 1<=i<=27];n=len(q)
print(n,'割った',sum(r[0]<12 for r in q),'平均 到達',sum(r[0] for r in q)/n,'年',sum(r[1] for r in q)/n,'月平均',sum(r[2] for r in q)/n,'最低',min(r[3] for r in q),'破った',sum('守った' not in f for i,r,f in R if 1<=i<=27))
for a,b,nm in((1,13,'候補2側'),(14,25,'案2側')):
    v=[r for i,r,f in R if a<=i<=b];print(nm,len(v),'割った',sum(r[0]<12 for r in v),'平均',sum(r[1] for r in v)/len(v))
