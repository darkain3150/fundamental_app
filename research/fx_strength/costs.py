"""Titan FX Zero Standard average spreads (pips, no commission). 25 pairs: official pages (via search index, page age ~9-18 months).
GBPCAD, NZDCHF: comparison sites. GBPAUD: ASSUMED (no source found). Blade = Standard - 1.0 pip + USD 7/lot round trip."""
import numpy as np
SPREAD=dict(EURUSD=1.2,GBPUSD=1.57,AUDUSD=1.52,NZDUSD=1.86,USDJPY=1.33,USDCHF=1.92,USDCAD=1.55,EURGBP=1.53,EURCHF=2.04,GBPCHF=3.32,AUDCAD=2.51,AUDCHF=2.41,AUDNZD=3.03,CADCHF=2.64,EURCAD=2.4,EURNZD=4.69,EURJPY=1.74,GBPJPY=2.45,AUDJPY=2.12,NZDJPY=2.62,CADJPY=2.1,CHFJPY=2.31,NZDCAD=4.24,GBPNZD=5.81,EURAUD=2.75,GBPCAD=3.86,NZDCHF=3.99,GBPAUD=3.5)
SLIP=0.2      # pips per market/stop fill (assumption; limit fills have none)
# swap = policy-rate difference -/+ 1.25%/year broker markup per side (markup fitted to published USDJPY/EURCHF/AUDJPY swap points). APPROXIMATE.
RATE={2024:dict(USD=5.2,EUR=3.6,GBP=5.1,AUD=4.35,JPY=.15,CAD=4.5,CHF=1.3,NZD=5.3),2025:dict(USD=4.2,EUR=2.2,GBP=4.2,AUD=3.85,JPY=.5,CAD=2.65,CHF=.15,NZD=3.2),2026:dict(USD=3.6,EUR=2.0,GBP=3.6,AUD=3.9,JPY=.9,CAD=2.25,CHF=0.,NZD=2.3)}
MARK=1.25
pip=lambda p:.01 if p[3:]=='JPY' else .0001
def swap(p,y,D):return (D*(RATE[y][p[:3]]-RATE[y][p[3:]])-MARK)/100/365     # fraction of price per night
