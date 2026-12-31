"""既存の当日の流れ(日次)を hunt 用に保存。XAU_TF=15。"""
from why9 import *
q0.to_pickle(S+'hunt_ref.pkl');print(len(q0),q0.index[0],q0.index[-1])
