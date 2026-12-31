"""引数: 開始日 終了日(含まない) 保存先 [先に終わるのを待つ保存先のフォルダ名]。dukascopy-node を週ごとに順番に動かす。取得済みの週は飛ばす。失敗は記録して続け、最後に一覧を出す。"""
import subprocess,datetime as D,os,sys,time
a,e=map(D.date.fromisoformat,sys.argv[1:3]);O=sys.argv[3];bad=[];os.makedirs(O,exist_ok=True)
if len(sys.argv)>4:   # 先の取得のプロセス番号。終わるまで待つ(同時に取りに行かない)
    while os.path.exists(f'/proc/{sys.argv[4]}'): time.sleep(5)
while a<e:
    b=min(a+D.timedelta(7-a.weekday()),e);f=f'xau_{a}_{b}';p=f'{O}/{f}.csv'
    if not os.path.exists(p):
        for k in range(3):
            r=subprocess.run(['npx','-y','dukascopy-node','-i','xauusd','-from',str(a),'-to',str(b),'-t','tick','-f','csv','-v','--waf-mode','off','-r','3','-rp','2000','-dir','tmp_'+O,'-fn',f],capture_output=True,text=True,timeout=900)
            if os.path.exists(f'tmp_{O}/{f}.csv'): os.replace(f'tmp_{O}/{f}.csv',p);print(f,round(os.path.getsize(p)/1e6),'MB',flush=True);break
            print('失敗',f,(r.stdout+r.stderr)[-200:],flush=True)
        else: bad.append(f)
        if len(bad)>=3: print('失敗が続くので止めた',bad);break
    a=b
print('終了 失敗した週',bad)
