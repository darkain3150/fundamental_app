"""答え合わせ。探す側(Claude)には、合格の印以外を出さない。数値は $XAU_WORK/mine/SEALED/ に書き、開かない。
判定(結果を見る前に固定): 残った上位12の形を同じ重さで1つの持ち高 E にし、候補2と同じ揺れで足す(揺れは選ぶ期間でそろえる)。
 答え合わせ v1(2021-10〜2022-12)・v2(2025年)の両方で、①E だけの費用後シャープ>0 ②候補2+E > 候補2。両方通れば封印 z1(2026年1〜11月)を同じ2つで見る。封印を開くのは全部で10回まで。"""
import sys,os,json,time,io,contextlib,numpy as np,rb_path
from score import Box
M=rb_path.M;S=M+'SEALED/'
def members(run): return [tuple(a[1]) for a in run['A'][:12]]
def mix(B,G,sd=None):
    W=[]
    for g in G: B.pos(g);W.append(B.w.copy())
    sd=sd or [B.y(w,True).std() for w in W];return sum(w/s for w,s in zip(W,sd)),sd
def cand2(B):
    with contextlib.redirect_stdout(io.StringIO()):
        sys.path.insert(0,os.path.dirname(rb_path.HERE));import base,r100;dff,D,U,V,W=base.get();X=r100.make(D);from r64 import pnl;cs=1/pnl(D['old'],X['old'],dff,base.A0,base.A2,.0053,True).std();w=np.full(len(B.ms),np.nan)
        for k in D:
            z=W[k]+cs*X[k];i=np.searchsorted(D[k]['ms'],B.ms);ok=(i<len(z))&np.isnan(w);ok[ok]=D[k]['ms'][i[ok]]==B.ms[ok];w[ok]=z[i[ok]]
    assert np.isfinite(w).all();return w
def main():
    R=[json.loads(x) for x in open(M+'runs.jsonl')];r=[x for x in R if x['world']==0][-1];G=members(r);os.makedirs(S,exist_ok=True)
    A=Box(M+'select.npz');e,sd=mix(A,G);c=cand2(A);ke,kc=1/A.y(e,True).std(),1/A.y(c,True).std();B=Box(M+'seal.npz');E=mix(B,G,sd)[0]*ke;C=cand2(B)*kc;f=lambda w:B.sh(B.y(w,True));a,b,d=f(E),f(C),f(C+E);ok=lambda i:bool(a[i]>0 and d[i]>b[i]);v=ok(0) and ok(1);p=S+'log.jsonl';used=sum(json.loads(x)['open'] for x in open(p)) if os.path.exists(p) else 0;op=v and used<10;star=op and ok(2)
    rec=dict(t=time.time(),budget=r['budget'],seed=r['seed'],E=a.tolist() if op else a[:2].tolist(),C=b.tolist() if op else b[:2].tolist(),CE=d.tolist() if op else d[:2].tolist(),v=v,open=int(op),star=star,G=G);open(p,'a').write(json.dumps(rec)+'\n');print('★ 合格の形あり' if star else '記録した(中身は見せない)')
if __name__=='__main__': main()
