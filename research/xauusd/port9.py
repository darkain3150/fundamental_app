"""T023 逆算した理由(買いどうしが静かで進まない月に一緒に負ける)に、9巡目と場面での取り出しが効いたか。決まり6種は成績を見る前に固定。XAU_TF=15。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from why9 import *
from logics9 import L9
old_=why.load(FS,ds);new_=why.load((('box9h_tr.pkl',L9),),ds);OB=old_[old_.向き=='買'];NB=new_[new_.向き=='買']
D=b.A.D;R_=D.h-D.l;fz=lambda k:(((D.c-D.c.shift(20)).abs()/(D.atr*20**.5)<.6)&(R_.rolling(10).mean()/R_.rolling(60).mean()<1.05)).shift(1+k).fillna(False).astype(bool)   # 前日までで静かで平ら
qf=fz(0).reindex(ds);dy=lambda q:q.groupby('d').R.sum().reindex(ds).fillna(0);o_,n_,nb_=dy(OB),dy(new_),dy(NB);N1=why.norm_;w5=lambda x:x/max(x.std(),1e-9)
def rules(f):
    return {'A 4〜8巡目の買い+9巡目を常に':N1(o_+n_),'B 静かで平らなら9巡目だけ、他は4〜8巡目の買いだけ':N1(o_.where(~f,0)+n_.where(f,0)),'C 静かで平らなら4〜8巡目の買いを休む(9巡目なし)':N1(o_.where(~f,0)),
      'D 既存の流れを、静かで平らなら9巡目に替える':q0.where(~f,0)+.5*w5(N1(n_)).where(f,0),'E 既存の流れ+9巡目の買い':q0+.5*w5(N1(nb_)),'F 既存の流れを、静かで平らなら半分にする':q0.where(~f,.5*q0)}
print('静かで平らな日の割合',round(float(qf.mean()),2))
RU=rules(qf);cut=lambda x:x[x.index>='2023-07'];SH=(40,80,120,160,200,240,300,360,420,480,540);k_=D.index>='2022-12-01'
def shifted(j): y=fz(0).copy();y.loc[k_]=np.roll(y[k_].values,j);return y.reindex(ds)
Z=[rules(shifted(j)) for j in SH];mc=lambda x:(lambda m:(int((m<0).sum()),cons(m<0)))(why.mm(cut(x)))
for nm,s in RU.items():
    rep(nm,s,'2023-07')
    if nm[0] in 'BCDF': a=mc(s);r=[(why.sh(cut(z[nm])),*mc(z[nm])) for z in Z];print(f'   場面の日付をずらした11通り: シャープ{min(x[0] for x in r):.2f}〜{max(x[0] for x in r):.2f} 実際以上{sum(x[0]>=why.sh(cut(s)) for x in r)} / マイナス月{min(x[1] for x in r)}〜{max(x[1] for x in r)} 実際以下{sum(x[1]<=a[0] for x in r)}')
rep('(比べる元)既存の流れだけ',q0,'2023-07');rep('(比べる元)4〜8巡目の買いだけ',N1(o_),'2023-07')
C=[why.cure(n,x,y) for n,x,y in(('4〜8巡目の買いに、9巡目の全部',o_,n_),('4〜8巡目の買いに、9巡目の買い',o_,nb_),('4〜8巡目の買いに、9巡目の売り',o_,n_-nb_),('既存の流れに、9巡目の全部',q0,n_),('既存の流れに、9巡目の買い',q0,nb_),('既存の流れに、4〜8巡目の買い',q0,o_))];print('\n'.join(C))
XN=mat(new_);why.write('T023_box9',[why.report('9巡目の45本',N1(n_),XN,new_),('## 理由に効いたか\n\n'+'\n'.join(C),[])])
