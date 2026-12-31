"""週ごとのティックCSVを、検証用の npz(t=UTCミリ秒, ask/bid=0.001$単位の整数, 数量)へ変換し、形式だけを点検する。
使い方: ticks.py フォルダ名   変換済みの週は飛ばす。値動きと損益は見ない。"""
import sys,os,glob,numpy as np,pyarrow.csv as pc
W=os.environ['XAU_WORK']+'/duka/'
def load(p):
    z=np.load(p);return z['t'],z['a'].astype(np.int64),z['b'].astype(np.int64),z['av'],z['bv']
if __name__=='__main__':
    src=sys.argv[1];out=W+'npz/';os.makedirs(out,exist_ok=True)
    for f in sorted(glob.glob(W+src+'/*.csv')):
        o=out+os.path.basename(f)[4:-4]+'.npz'
        if os.path.exists(o): continue
        if os.path.getsize(f)==0: print(os.path.basename(f),'空(気配なし)');continue
        d=pc.read_csv(f);c=lambda k:d[k].to_numpy()
        t=c('timestamp');a=np.rint(c('askPrice')*1000).astype(np.int32);b=np.rint(c('bidPrice')*1000).astype(np.int32)
        g=np.diff(t);s=a-b;h=np.unique(t//3600000)
        big=[(str(np.datetime64(int(t[i]),'ms'))[:16],round(g[i]/60000)) for i in np.where(g>5400000)[0]]
        print(os.path.basename(o)[:-4],len(t),'時間数',len(h),'欠損',int(sum(d[k].null_count for k in d.column_names)),'逆順',int((g<0).sum()),'同時刻',int((g==0).sum()),'逆転',int((s<=0).sum()),'スプレッド$中央/95%',np.median(s)/1000,np.percentile(s,95)/1000,'90分超の空き',big,flush=True)
        np.savez(o+'.tmp.npz',t=t,a=a,b=b,av=c('askVolume').astype(np.float32),bv=c('bidVolume').astype(np.float32));os.replace(o+'.tmp.npz',o)
