"""The only earlier book positive in both years, in the account."""
from port7 import *
b=pool()[0]
for rk in(.0035,.007):
    for tg in(0.,.043):abc([b],[rk],[.021],target=tg,tag=f'{YEAR} {b.name} r{rk*100:.2f} tg{tg}')
