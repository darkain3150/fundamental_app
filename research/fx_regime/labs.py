"""Single door to the four labs. Loads ALL layers and checks the constitution before anything is computed.
labs.py F | T 0..3 | TR | X set | E set"""
import sys,LF,LT,LX,LE
from constitution import enforce
enforce(quiet=len(sys.argv)>1)
if len(sys.argv)>1:
    k,a=sys.argv[1],sys.argv[2:];dict(F=lambda:LF.run(),T=lambda:LT.work(int(a[0])),TR=lambda:LT.report(),X=lambda:[LX.work(s) for s in a],E=lambda:[LE.work(s) for s in a])[k]()
