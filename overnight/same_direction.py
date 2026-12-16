"""Did voted and outvoted OPSD learn the same thing? Weight-change direction, test answers, and the training rollouts."""
import itertools, json, statistics as st
from pathlib import Path
import torch
from dreamlite.answers import equiv
H=Path(__file__).resolve().parent; R=H.parent/"results/overnight_pod"
M5=set(json.loads((H/"math500_in_mathtest.json").read_text()))
T={f"{a[0]}{s}":t.format(s) for a,t in (("voted","opsd_voted_s{}"),("outvoted","opsd_outvoted_s{}"),("pairs","t_pair_s{}_b")) for s in range(3)}
def load(t):
    d=torch.load(R/"adapters"/f"{t}.pt",map_location="cpu",weights_only=True); s=d.get("state",d.get("lora",d)) if isinstance(d,dict) else d
    flat={}
    def walk(p,x):
        if torch.is_tensor(x): flat[p]=x.float()
        elif isinstance(x,dict): [walk(f"{p}/{k}",v) for k,v in x.items()]
        elif isinstance(x,(list,tuple)): [walk(f"{p}/{i}",v) for i,v in enumerate(x)]
    walk("",s); return flat
W={k:load(t) for k,t in T.items()}
ks=sorted(W["v0"]); print(len(ks),ks[:2],[tuple(W["v0"][k].shape) for k in ks[:2]])
pairs=[(k,k[:-1]+"B") for k in ks if k.endswith("A")] or [(k,k[:-1]+"1") for k in ks if k.endswith("0")]
def dot(x,y): return sum(float(((x[b].T@y[b])*(x[a]@y[a].T)).sum()) for a,b in pairs)
n={k:dot(W[k],W[k])**.5 for k in W}
C={(x,y):dot(W[x],W[y])/n[x]/n[y] for x,y in itertools.combinations(W,2)}
g=lambda f:[c for (x,y),c in C.items() if f(x,y)]
def show(l,v): print(f"{l:38} mean {st.mean(v):.3f}  range {min(v):.3f}..{max(v):.3f}")
print("cosine between weight changes")
show("voted vs voted, other seed",g(lambda x,y:x[0]==y[0]=="v")); show("outvoted vs outvoted, other seed",g(lambda x,y:x[0]==y[0]=="o"))
show("voted vs outvoted, other seed",g(lambda x,y:{x[0],y[0]}=={"v","o"} and x[1]!=y[1])); show("voted vs outvoted, same seed",g(lambda x,y:{x[0],y[0]}=={"v","o"} and x[1]==y[1]))
show("voted vs pairs",g(lambda x,y:{x[0],y[0]}=={"v","p"}))
A={k:[json.loads(l)["pred"] for l in (R/"outputs_rescored"/f"{t}.mathtest.jsonl").open()] for k,t in T.items() if k[0]!="p"}
ix=[i for i in range(5000) if i not in M5]
def same(x,y): return 100*st.mean(A[x][i] is not None and A[y][i] is not None and (A[x][i]==A[y][i] or equiv(A[x][i],A[y][i])) for i in ix)
S={p:same(*p) for p in itertools.combinations(A,2)}; h=lambda f:[c for (x,y),c in S.items() if f(x,y)]
print("\nsame final answer on the 4,500, %")
show("within an arm, other seed",h(lambda x,y:x[0]==y[0])); show("voted vs outvoted, other seed",h(lambda x,y:x[0]!=y[0] and x[1]!=y[1])); show("voted vs outvoted, same seed",h(lambda x,y:x[0]!=y[0] and x[1]==y[1]))
