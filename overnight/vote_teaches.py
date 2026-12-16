import json,statistics as st
from collections import Counter,defaultdict
from dreamlite.answers import equiv,vote
L=lambda p:[json.loads(l) for l in open(p) if l.strip()]
B='../Dream-Lite/results/baselines/outputs/'
for name,num in (('math500',0),('gsm8k',1)):
    b0,b1=L(B+f'b0.{name}.jsonl'),L(B+f'b1.{name}.jsonl')
    T=defaultdict(Counter)
    for x,y in zip(b0,b1):
        if num:
            c=Counter(a for a in y['answers'] if a is not None); p,n=c.most_common(1)[0] if c else (None,0)
            same=x['pred'] is not None and p==x['pred']; ok=p is not None and abs(p-y['gold'])<1e-4
        else:
            p,ix=vote(y['answers']); n=len(ix); same=equiv(p,x['pred']); ok=equiv(p,y['gold'])
        k='1-3' if n<4 else '4-7' if n<8 else '8'
        T[k].update(n=1,same=same,vote_right=ok,greedy_right=x['correct'],vote_fixes=ok and not x['correct'],vote_breaks=x['correct'] and not ok)
    print(name); [print('  votes',k,dict(T[k])) for k in sorted(T)]
D='results/overnight_pod/nights/'
P={r['problem'] for s in('train','held') for r in L(D+f'pairs.{s}.jsonl')}
c=Counter()
for r in L(D+'big.greedy.jsonl'):
    if r['problem'] in P:
        P.discard(r['problem']); c['n']+=1; g=r.get('greedy_answer')
        c['greedy agrees with the vote' if g is not None and equiv(g,r['majority']) else 'greedy gave none' if g is None else 'greedy differs']+=1
print('our pairs',dict(c))
