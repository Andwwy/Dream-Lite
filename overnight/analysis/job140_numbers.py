import json, sys
import numpy as np
from pathlib import Path
from consolidate_stats import interval, M500
from dreamlite import answers as A
O=Path('results/overnight_pod/outputs'); R=Path('results/overnight_pod/outputs_rescored')
rd=lambda p:[json.loads(l) for l in open(p)]
keep=np.array([i for i in range(5000) if i not in M500])
T={'base':['c2_base','c2_base_b'],**{a:[f'opsd2_{a}_s{s}' for s in range(3)] for a in('voted','outvoted','other')},
 'old voted lora':[f'opsd_voted_s{s}_lora' for s in range(3)],'old outvoted lora':[f'opsd_outvoted_s{s}_lora' for s in range(3)]}
def sc(r): return np.mean([bool(c) for c in r['correct']]) if isinstance(r['correct'],list) else float(r['correct'])
D={k:[rd(O/f'{t}.mathtest.jsonl') for t in v] for k,v in T.items()}
X={k:np.array([[sc(r) for r in run] for run in v])[:,keep] for k,v in D.items()}
for k,v in (('old voted merged','voted'),('old outvoted merged','outvoted')):
    D[k]=[rd(R/f'opsd_{v}_s{s}.mathtest.jsonl') for s in range(3)]; X[k]=np.array([[sc(r) for r in run] for run in D[k]])[:,keep]
D['old base']=[rd(R/f'{t}.mathtest.jsonl') for t in('c_base','b0_pod','b0_chk')]; X['old base']=np.array([[sc(r) for r in run] for run in D['old base']])[:,keep]
f=lambda a,b,p:'%+.2f [%+.2f, %+.2f]'%interval(a,b,p)
print('per run',{k:[round(100*z,1) for z in x.mean(1)] for k,x in X.items()})
print('mean(v,o)-other',f((X['voted']+X['outvoted'])/2,X['other'],True))
print('outvoted-other',f(X['outvoted'],X['other'],True)); print('voted-other',f(X['voted'],X['other'],True))
for a in('voted','outvoted'):
    print(a,'145-130',f(X[f'old {a} lora'],X[f'old {a} merged'],True)); print(a,'new - old lora',f(X[a],X[f'old {a} lora'],False))
print('gain diff old lora vs other', f(X['old voted lora'],X['other'],False))
b=X['base']
print('base vs base_b disagree %',100*(b[0]!=b[1]).mean())
ans=np.array([r['pred'] is not None for r in D['base'][0]])[keep]
for k,x in X.items():
    txt=[r['text'] if isinstance(r['text'],str) else r['text'][0] for run in D[k] for r in run]
    L=[len(t) for t in txt]; na=100*np.mean([r['pred'] is None for run in D[k] for r in run])
    fin=100*np.mean([r.get('finish',['?'])[0]=='length' for run in D[k] for r in run])
    print(f"{k:20s} blank {np.mean([t.strip().count(chr(10)+chr(10)) for t in txt]):.2f} median {np.median(L):.0f} mean {np.mean(L):.0f} noans {na:.1f} hitlimit {fin:.1f} acc|base answered {100*x[:,ans].mean():.1f} flips vs base {100*np.mean([(z!=b[0]).mean() for z in x]):.1f} sametext {100*np.mean([np.mean([r['text']==q['text'] for r,q in zip(run,D['base'][0])]) for run in D[k]]):.1f}")
L=Path('results/overnight_pod/logs')
for a in ('opsd2_voted','opsd2_outvoted','opsd2_other','opsd_voted','opsd_outvoted'):
    for s in range(3):
        st=rd(L/f'{a}_s{s}.steps.jsonl')
        if s==0: print(a,list(st[0].keys()))
        print(a,s,'loss',[round(x.get('loss',x.get('kl',0)),4) for x in st])
        if s==0: print({k:st[0][k] for k in st[0]},{k:st[-1][k] for k in st[-1]})
from dreamlite.answers import equiv, extract_math, normalize
for k in ('base','voted','other','old voted lora'):
    run=D[k][0]; m=sum(bool(equiv(normalize(extract_math(r['text'])),r['gold']))!=bool(r['correct']) for r in run[:1500]); print('regrade mismatches of 1500',k,m)
