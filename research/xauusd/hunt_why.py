"""hunt の最新の判定(選択に使っていない24か月)を逆算し、why/hunt.md を書き直す(R33)。"""
import why,pickle
O=pickle.load(open(why.S+'hunt_oos.pkl','rb'));why.write('hunt',[why.report(r,s,start='2024-01') for r,s in O.items()],' hunt_check.py の最新の判定。組み方4種の全部。')
