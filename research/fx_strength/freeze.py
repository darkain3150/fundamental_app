"""Candidates fixed on 2024-25, before any FX result of 2026 was computed."""
F=dict(fri=False);cS=[.5,.5,.25,4,.25,.5,0,0,1,4];cM=[1.,1.,.5,4,.5,.5,0,0,1,4]
P1=[1.5,0,-.4,3,.5,.5,0,72,1,12];P2=[.75,0,-.4,3,.5,.5,0,24,1,12]
SETS={
 'T-short (3d, MA+ADX H1, pyramid, partial)':lambda G:([G.dirs(72,2,'both',1)],[cS],{}),
 'T-mid (20d, MA H4, pyramid, partial)':lambda G:([G.dirs(480,1,'ma',4)],[cM],{}),
 'T-short + T-mid (hedge allowed)':lambda G:([G.dirs(72,2,'both',1),G.dirs(480,1,'ma',4)],[cS,cM],{}),
 'P1 pullback 10d top2 / 1d z>1, 72h':lambda G:([G.pull(240,2,24,1.)],[P1],F),
 'P2 pullback 20d top3 / 1d z>1, 24h':lambda G:([G.pull(480,3,24,1.)],[P2],F),
 'P1+P2':lambda G:([G.pull(240,2,24,1.),G.pull(480,3,24,1.)],[P1,P2],F)}
