"""Machine-enforced constitution. Every layer lab registers hypotheses with @hyp and calls enforce() before any computation."""
import sys
from collections import Counter,defaultdict
LAYERS=('fundamental','technical','execution','exit');H=defaultdict(dict)
# each layer answers its own question with its own yardstick. Sharing a yardstick between layers is unconstitutional.
CHARTER=dict(
 fundamental=dict(question='which currency gets repriced, and for how long',unit='currency x day',measures=('rank_ic','view_half_life','move_size_ic'),never=('pnl','win_rate','stop')),
 technical=dict(question='why now rather than another moment',unit='pair x moment',measures=('favourable_first_prob','time_to_resolve'),never=('pnl','holding_return','rank_ic')),
 execution=dict(question='how much of the decision is lost before it is a position',unit='order',measures=('shortfall','fill_rate','adverse_selection'),never=('pnl','direction_hit','win_rate')),
 exit=dict(question='does holding on still have value',unit='open position x moment',measures=('value_left_after_exit','tail_loss_cut','profit_capture'),never=('entry_quality','rank_ic','shortfall')))
class Violation(SystemExit):pass
def hyp(layer,frame,name,why,src='own'):
    "src: own | user (an example the user gave, or a close relative) | audit (from the independent agent)"
    assert layer in LAYERS
    def w(f):
        if name in H[layer]:raise Violation(f'duplicate {name}')
        H[layer][name]=dict(frame=frame,why=why,src=src,f=f);return f
    return w
def enforce(min_frames=8,min_hyp=40,max_share=.25,max_user=.25,quiet=False):
    bad=[];ms=[x for c in CHARTER.values() for x in c['measures']]
    if len(ms)!=len(set(ms)):bad.append('two layers share a yardstick')
    for L,c in CHARTER.items():
        if set(c['measures'])&set(c['never']):bad.append(f'{L} measures something it must not')
    for L in LAYERS:
        h=H[L];fr=Counter(v['frame'] for v in h.values());n=len(h);us=sum(v['src']=='user' for v in h.values())
        if not quiet:print(f'{L:12s} hypotheses {n:4d} frames {len(fr):2d} largest frame {max(fr.values(),default=0)/max(n,1):.0%} user examples {us/max(n,1):.0%}')
        if len(fr)<min_frames:bad.append(f'{L}: only {len(fr)} frames')
        if n<min_hyp:bad.append(f'{L}: only {n} hypotheses')
        if n and max(fr.values())/n>max_share:bad.append(f'{L}: one frame holds {max(fr.values())/n:.0%}')
        if n and us/n>max_user:bad.append(f'{L}: {us/n:.0%} are user examples')
        if any(len(v['why'])<8 for v in h.values()):bad.append(f'{L}: a hypothesis has no reason')
    if bad:raise Violation('UNCONSTITUTIONAL: '+'; '.join(bad))

def enforce_portfolio(used,available,frames,control):
    "no hand-picked handful: all logics must be candidates, at least 8 ways of combining, and a coin-flip control"
    bad=[]
    if used<.95*available:bad.append(f'only {used} of {available} logics are candidates')
    if len(set(frames))<8:bad.append(f'only {len(set(frames))} ways of combining')
    if not control:bad.append('no coin-flip control')
    if bad:raise Violation('UNCONSTITUTIONAL PORTFOLIO: '+'; '.join(bad))
