"""金利の受け取りを0(決めごと)と全額(天井)で並べる。遅い形だけ。合否には使わない。使い方: carry_top.py A|B"""
import sys,numpy as np,fx,ideas,book
s=sys.argv[1];B=fx.Box(s);o=book.gold(s)[B.wk]
for k in 'BCDEFGHL':
    w=ideas.size(B,ideas.ALL[k](B));a,b=B.account(w),B.account(w,recv=1.);q=b[B.wk];print(s,k,ideas.NAME[k],'受け取り0',B.sr(a),'全額',B.sr(b),'足した差(0.5)',round(book.sr(o/o.std()+.5*q/q.std())-book.sr(o),3))
