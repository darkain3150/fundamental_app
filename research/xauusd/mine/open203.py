"""203巡目: 案2(帯への戻り+包み足)を、2026年1〜11月へ1回だけ出す。返すのは合否だけ。値は HIDDEN に書き、見ない。決めごとは ../TICK_RESULTS.md。使い方: open203.py test(2025年までで照合。開かない)/ open203.py open"""
import sys,os,json,time
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H]
import recent as r,numpy as np,pandas as pd
W=os.environ['XAU_WORK']+'/';L=W+'loop_now/HIDDEN/log.jsonl'
def part(k8,m,S,late):
    d=m.bars(S);g=m.engine.Side(m.engine.W+S+'.npz');B=k8.Base(S,d,g);R=k8.sig(B,2,5)
    if late:
        for k in('sg','sd'): R[k]=np.r_[np.zeros(1,R[k].dtype),R[k][:-1]]
    return g,k8.go(B,R)[0]
def main():
    if ARG==['open']:
        os.makedirs(os.path.dirname(L),exist_ok=True);old=[json.loads(x) for p in(L,W+'mine/SEALED/log.jsonl') if os.path.exists(p) for x in open(p)];assert not any(o.get('key')=='203案2' for o in old),'もう開いた'
        import inspect;s=inspect.getsource(r.build);r.P=W+'mine/HIDDEN203.pkl';exec(s.replace("d[d.ms<T('2026-01-01')]","d[d.ms<T('2026-12-01')]"),r.__dict__);assert "2026-12-01" in s.replace("d[d.ms<T('2026-01-01')]","d[d.ms<T('2026-12-01')]");r.RG['C']=('2018-01-01','2026-01-01','2026-12-01')
    r.all_()   # patch() は保存を止めるので、その前に作る
    m=r.patch();import case188 as k8;os.environ['XAU_END']='2026-12-01'
    o=[]
    for late in(0,1):
        (ga,ya),(gb,yb)=(part(k8,m,S,late) for S in'AB');w=lambda f:np.concatenate([f(ga,ya)[ga.wk],f(gb,yb)[gb.wk]]);y,c,h=w(lambda g,y:y),w(lambda g,y:g.c),w(lambda g,y:g.h);be=np.linalg.lstsq(np.c_[np.ones(len(y)),c,h],y,rcond=None)[0][1:];sd=(c.std(),y.std())
        if ARG!=['open']: print('5分遅れ' if late else '元','年率 A・B',round(ga.whole(ya),2),round(gb.whole(yb),2),'残りの分 A・B',[round(g.whole(y_-be[0]*g.c-be[1]*g.h),2) for g,y_ in((ga,ya),(gb,yb))],'候補2への差',[round(g.gain(y_,sd),3) for g,y_ in((ga,ya),(gb,yb))]);continue
        g,y=part(k8,m,'C',late);assert g.nd>200;o+=[g.whole(y-be[0]*g.c-be[1]*g.h),g.gain(y,sd)]
    if ARG==['open']: ok=bool(min(o)>0);open(L,'a').write(json.dumps(dict(t=time.time(),v=o,ok=ok,key='203案2'))+'\n');print('2026年の確かめ:','通った' if ok else '通らなかった')
main()
