"""dukascopy-node を週ごとに順番に動かす。取得済みの週は飛ばす。失敗は記録して続け、最後に一覧を出す。"""
import subprocess,datetime as D,os
a,e=D.date(2026,1,1),D.date(2026,12,2);bad=[]
while a<e:
    b=min(a+D.timedelta(7-a.weekday()),e);f=f'xau_{a}_{b}';p=f'tick2026/{f}.csv'
    if not os.path.exists(p):
        for k in range(3):
            r=subprocess.run(['npx','-y','dukascopy-node','-i','xauusd','-from',str(a),'-to',str(b),'-t','tick','-f','csv','-v','--waf-mode','off','-r','3','-rp','2000','-dir','tmp','-fn',f],capture_output=True,text=True,timeout=900)
            if os.path.exists(f'tmp/{f}.csv'): os.replace(f'tmp/{f}.csv',p);print(f,round(os.path.getsize(p)/1e6),'MB',flush=True);break
            print('失敗',f,(r.stdout+r.stderr)[-200:],flush=True)
        else: bad.append(f)
        if len(bad)>=3: print('失敗が続くので止めた',bad);break
    a=b
print('終了 失敗した週',bad)
