"""pick_hunt.py の実際と、場面の日付をずらした11通りを並べる。"""
import os,re,collections
S=os.environ['XAU_WORK'];d=collections.defaultdict(list)
for f in('0','40','200','420'):
    for l in open(f'{S}/ph_{f}.txt'):
        m=re.match(r'(\d+) (.*?) シャープ(-?[\d.]+) マイナス月(\d+) 隣(\d+).*既存\+ シャープ(-?[\d.]+) マイナス月(\d+)',l)
        if m: d[m[2]].append((int(m[1]),float(m[3]),int(m[4]),float(m[6]),int(m[7])))
for k,v in d.items():
    z=[x for x in v if x[0]==0][0];o=[x for x in v if x[0]];print(k,'実際',z[1:],'ずらし',len(o),'シャープ',min(x[1] for x in o),'〜',max(x[1] for x in o),'実際以上',sum(x[1]>=z[1] for x in o),'既存+で実際以上',sum(x[3]>=z[3] for x in o))
