"""Job 190: why round 2 fell. How often the sampled quiz tries agree, and how often the agreed answer is right."""
import json,numpy as np
from pathlib import Path
from collections import Counter
N=Path('results/overnight_pod/outputs');O=Path('../Dream-Lite-pod/results/overnight_pod/outputs')
def rows(t,k):
    p=N/f'{t}.{k}.jsonl'; p=p if p.exists() else O/f'{t}.{k}.jsonl'
    return [json.loads(l) for l in open(p)]
A={'untrained':['c2_base','c2_base_b','r2_untrained'],'round1':[f'p10_pair_s{s}_b2' for s in range(3)],'round2':[f'r2_pair_s{s}_b' for s in range(3)]}
print('quiz, 3 sampled tries: all agree %, right when all agree %, all agree on a wrong answer %')
for a,v in A.items():
    out=[]
    for t in v:
        q=rows(t,'quiz'); g=[r for r in q if r['answers'][0] is not None and len(set(r['answers']))==1]
        out.append((100*len(g)/500,100*np.mean([r['correct'][0] for r in g]),100*sum(not r['correct'][0] for r in g)/500))
    print(a,np.round(np.mean(out,0),1),np.round(out,1).tolist())
from consolidate_stats import M500
keep=[i for i in range(5000) if i not in M500]
for k in('level','subject'):
    c={a:[(lambda q:[q[i] for i in keep])(rows(t,'mathtest')) for t in v] for a,v in A.items()}
    for val in sorted({r[k] for r in c['untrained'][0]}):
        print(k,val,*[f"{a} {100*np.mean([r['correct'] for q in v for r in q if r[k]==val]):.1f}" for a,v in c.items()])
# right -> wrong and wrong -> right, round 1 to round 2
for s in range(3):
    x,y=c['round1'][s],c['round2'][s]
    f=[(p,q) for p,q in zip(x,y) if p['correct']!=q['correct']]
    print('seed',s,'lost',sum(p['correct'] for p,q in f),'won',sum(q['correct'] for p,q in f),'lost ones with an answer',sum(p['correct'] and q['pred'] is not None for p,q in f))
for a,v in c.items(): print(a,'steps (newlines) mean %.1f'%np.mean([r['text'].count('\n') for q in v for r in q]),'mean chars %d'%np.mean([len(r['text']) for q in v for r in q]),'right when answered %.1f'%(100*np.mean([r['correct'] for q in v for r in q if r['pred'] is not None])))
for s in range(3):
    b=json.load(open(f'results/overnight_pod/results/r2_s{s}.json'))['rehearse']; ag={k:v['n'] for k,v in b['by_agreement'].items()}; n=sum(ag.values()); print('round 2 dreams',s,n,{k:round(100*v/n) for k,v in ag.items()},'mean tokens',b['mean_output_tokens'],'cut off',b['hit_max_tokens'])
ag=Counter()
for i in range(4):
    for k,v in json.load(open(f'../Dream-Lite-pod/results/overnight_pod/results/big_c0{i}.json'))['rehearse']['by_agreement'].items(): ag[k]+=v['n']
n=sum(ag.values()); print('round 1 dreams (as first voted)',n,{k:round(100*v/n) for k,v in sorted(ag.items())})
