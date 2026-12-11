import numpy as np, pandas as pd
def download(tickers,period=None,interval=None,group_by=None,auto_adjust=None,progress=None,threads=None,start=None,end=None):
    rng=np.random.default_rng(3)
    if start:
        dates=pd.bdate_range(start=start,end=min(pd.Timestamp(end),pd.Timestamp('2026-11-19'))); n=len(dates)
    else:
        n={"1y":250,"2y":500,'5y':1250,'10y':2500}[period]; dates=pd.bdate_range(end='2026-11-19',periods=n)
    frames={}
    for i,t in enumerate(tickers):
        c=500*np.exp(np.cumsum(rng.normal(0.0006,0.017,n))); o=c*(1+rng.normal(0,.003,n))
        frames[t]=pd.DataFrame({'Open':o,'High':np.maximum(o,c)*1.005,'Low':np.minimum(o,c)*.995,'Close':c,'Volume':1},index=dates)
    return pd.concat(frames,axis=1)
class Ticker:
    def __init__(s,x): pass
    def history(s,**k): return pd.DataFrame()
import numpy as _np, pandas as _pd
class Ticker:
    def __init__(s,x): s.x=x
    def history(s,period=None,interval=None,auto_adjust=True,**k):
        rng=_np.random.default_rng(1)
        if interval in ("1d","1wk","1mo"):
            idx=_pd.bdate_range(end='2026-12-04',periods=500,tz='Asia/Kolkata')
        else:
            days=_pd.bdate_range(end='2026-12-04',periods=20)
            idx=_pd.DatetimeIndex([d+_pd.Timedelta(hours=9,minutes=15)+_pd.Timedelta(minutes=15*k) for d in days for k in range(25)]).tz_localize('Asia/Kolkata')
        n=len(idx); c=1000*_np.exp(_np.cumsum(rng.normal(0,0.01,n))); o=c*0.999
        return _pd.DataFrame({'Open':o,'High':c*1.01,'Low':o*0.99,'Close':c,'Volume':rng.integers(1000,9000,n)},index=idx)
