"""why.py の点検。答えの分かっている作り物の損益で、逆算が正しい理由を返すかを見る。"""
import os,sys,tempfile;os.environ.setdefault('XAU_WORK',tempfile.gettempdir())
import numpy as np,pandas as pd,why
g=np.random.default_rng(1);d=pd.bdate_range('2023-07-03','2025-12-31');n=len(d);bad=0
def ck(nm,ok): global bad;bad+=not ok;print('OK ' if ok else 'NG ',nm)
# 1 強い流れは候補になり、逆算を書かない
s=pd.Series(g.standard_normal(n)+.7,d);t,r=why.report('強い',s);ck('十分に強い口座は候補と判定',why.brief(s)['候補'] and r==[])
# 2 必要量: 足した平均で本当に基準を満たす
s=pd.Series(g.standard_normal(n)+.05,d);N=why.need(s);x=N[why.T_];ck('必要なシャープまで上げると候補になる',why.brief(s+(x-why.sh(s))*s.std()/252**.5)['候補'] and not why.brief(s)['候補'])
def trades(c,common,mean,k=30):
    z=g.standard_normal(n)*common;rows=[]
    for j in range(k):
        for i in range(n): rows.append((d[i]+pd.Timedelta(hours=10),'買' if j%2 else '売',f'型{j%3}',('買' if j%2 else '売')+f'{j}',z[i]+g.standard_normal()+mean-c,0.,c,3.,1,d[i],10))
    q=pd.DataFrame(rows,columns=['t','向き','考え方','仮説','R','pips','費用','保有h','決済','d','時']);X=q.pivot_table(index='d',columns='仮説',values='R',aggfunc='sum');return q,X
def top(q,X): return why.report('x',why.norm_(X.sum(axis=1)),X,q,draws=20)[1][0][3]
q,X=trades(.0,1.,.12);ck('同じ日に負ける作り物: 1番の理由は重なり','重なり' in top(q,X))
q,X=trades(.06,0.,.05);ck('費用で赤字の作り物: 1番の理由は費用','費用' in top(q,X))
q,X=trades(.0,0.,.0);q['R']=np.where(g.random(len(q))<.45,1.1,-.9);q.loc[q.向き=='売','R']-=.1;q.loc[q.向き=='買','R']+=.03;X=q.pivot_table(index='d',columns='仮説',values='R',aggfunc='sum');ck('売りだけが悪い作り物: 1番の理由は向き',top(q,X)=='買だけにする')
b=q.d.dt.month<4;A,B,o,ea,eb=why.split(q,b);ck('勝率・勝ちの幅・負けの幅の内訳の和が、差と一致',abs(o.sum()-(eb-ea))<1e-9 and abs(ea-q.R[~b].mean())<1e-9)
# 自動の経路: 候補があれば書かず、なければ書く
W=[];w0=why.write;why.write=lambda *x:W.append(x);why.REG.clear();lo=pd.Series(g.standard_normal(n)+.05,d);hi=pd.Series(g.standard_normal(n)+.7,d)
why.reg('弱い',lo);why.reg('強い',hi);why.auto();ck('候補の口座があれば逆算を書かない',W==[])
why.REG.clear();why.reg('弱い',lo);why.auto();ck('候補がなければ逆算を書く',len(W)==1);why.write=w0;why.REG.clear()
print('失敗',bad);sys.exit(bool(bad))
