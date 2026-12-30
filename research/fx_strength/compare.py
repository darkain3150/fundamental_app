"""Do the settings behave the same in 2026 as in 2024-25? usage: python compare.py OUT_DIR"""
import pandas as pd,glob,sys;pd.set_option('display.width',220);O=sys.argv[1]
for nm,s,keys,g in (('trend','scan',['h','L','n','flt','sty','N','xm'],['h','L','n']),('pullback','scan2',['Lm','n','Ls','th','f','hold','st','sty','add','fri'],['Lm','Ls','th']),('fade','scan3',['Ls','n','th','hold','st','sty','add','u'],['Ls','th'])):
    a,b=[pd.concat([pd.read_pickle(f) for f in glob.glob(f'{O}/{s}_?{e}.pkl')]) for e in ('','y26')];m=a.merge(b,on=keys,suffixes=('_d','_26'))
    print('==',nm,len(m),'positive in 24-25 %.2f, in 2026 %.2f'%((m.ret_d>0).mean(),(m.ret_26>0).mean()),'rank corr %.2f'%m.ret_d.rank().corr(m.ret_26.rank()),'| 24vs25 %.2f'%m.r24_d.rank().corr(m.r25_d.rank()),'| top 10%% of design -> 2026 mean ret %.4f, positive %.2f'%(m.nlargest(len(m)//10,'t_d').ret_26.mean(),(m.nlargest(len(m)//10,'t_d').ret_26>0).mean()))
    print(m.groupby(g)[['ret_d','ret_26','pips_d','pips_26','R_d','R_26','win_26','tr_26']].median().round(4).to_string())
