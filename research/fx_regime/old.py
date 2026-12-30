"""Clean-data signals of the two earlier books, exported as candidate entries (every hour the signal is on; the account refuses duplicates)."""
import v3,numpy as np;from base import S
f=v3.ft();u=v3.uw();np.savez(S+'/old.npz',f=f[0],fz=f[2],u=u[0],uz=u[2],ht=np.asarray(v3.M.HT))
