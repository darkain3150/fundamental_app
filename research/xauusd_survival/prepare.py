"""usage: python prepare.py CSV_DIR OUT_DIR   (monthly XAUUSD_YYYY_MM.csv files; *_all.csv is ignored as a duplicate)"""
import sys,glob,pandas as pd
src,out=sys.argv[1:3];c=['d','t','o','h','l','c','v']
d=pd.concat([pd.read_csv(f,names=c) for f in sorted(glob.glob(src+'/XAUUSD_*.csv')) if 'all' not in f],ignore_index=True)
d['ts']=pd.to_datetime(d.d+' '+d.t,format='%Y.%m.%d %H:%M');assert d.ts.is_monotonic_increasing and d.ts.is_unique
d.drop(columns=['d','t']).to_pickle(out+'/m1.pkl');print(len(d),d.ts.iloc[0],d.ts.iloc[-1])
