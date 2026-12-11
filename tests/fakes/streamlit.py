from unittest.mock import MagicMock
import functools
class SS(dict):
    __getattr__=dict.__getitem__
    def __setattr__(s,k,v): s[k]=v
session_state=SS()
_m=MagicMock()
def cache_data(*a,**k):
    def deco(f):
        f.clear=lambda:None; return f
    return deco
def columns(spec,*a,**k):
    n=spec if isinstance(spec,int) else len(spec)
    out=[MagicMock() for _ in range(n)]
    for m in out: m.button.return_value=False
    return out
def radio(label,options,key=None,**k):
    return session_state[key] if key else options[0]
def selectbox(label,options,index=0,key=None,**k):
    opts=list(options)
    return session_state[key] if key and session_state.get(key) in opts else opts[index]
def button(*a,**k): return BUTTONS.pop(0) if BUTTONS else False
BUTTONS=[]
def form_submit_button(*a,**k): return False
def text_input(label,value="",**k): return value
def number_input(*a,value=None,key=None,**k):
    return session_state.get(key, value) if key else value
def __getattr__(name): return getattr(_m,name)
class QP(dict):
    pass
query_params=QP()
def toast(*a,**k): pass
def rerun(): raise SystemExit("rerun")
def pills(label,options,key=None,**k): return session_state.get(key)
def altair_chart(ch,**k): ch.to_dict()
class _Ctx:
    def __enter__(s): return s
    def __exit__(s,*a): return False
def container(**k): return _Ctx()
MULTI=[]
def multiselect(*a,**k): return list(MULTI)
CHECK=[False]
def checkbox(*a,**k): return CHECK[0]
def segmented_control(label, options, default=None, key=None, **k): return session_state.get(key, default)
_pills_old = pills
def pills(label, options, key=None, default=None, selection_mode="single", **k):
    if selection_mode=="multi": return session_state.get(key, default)
    return session_state.get(key)
