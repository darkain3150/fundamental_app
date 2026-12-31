"""T006 共通: 既存 C1/C2L/C3/C4 と E5 の、R14適用後のシグナル(2023〜2025年)。"""
from port import *
from newsig import gen
from events import events,blocked
def load():
    A=Data('2025-12-31 23:59');E=events();e=signals(A);e=e[e.s!='C2'];x=pd.DataFrame(gen(A)['E5'],columns=['ei','d','sl','tp','tr','xi']).drop(columns='tp');x['s']='C2'
    e=pd.concat([e,x]).sort_values('ei',kind='stable').reset_index(drop=True);return A,e[~blocked(A.t[e.ei],E)].reset_index(drop=True)
def nm(s): return 'E5' if s=='C2' else s
