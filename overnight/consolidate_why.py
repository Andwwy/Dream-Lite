"""What changed in the job-130 answers: length, why answers are missing, unboxed answers, fixed/broken.
Every accuracy is on one fixed set of problems chosen by the untrained model, never on the problems each run chose to answer.
  python overnight/consolidate_why.py [OUTPUT_DIR]
"""
import json, re, statistics as st, sys
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
H=Path(__file__).resolve().parent; O=Path(sys.argv[1]) if len(sys.argv)>1 else H.parent/"results/overnight_pod/outputs"
M5=set(json.loads((H/"math500_in_mathtest.json").read_text()))
tok=AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
rd=lambda t,n:[json.loads(l) for l in (O/f"{t}.{n}.jsonl").read_text().splitlines()]
T={"base":["c_base"],"voted":[f"opsd_voted_s{s}" for s in range(3)],"outvoted":[f"opsd_outvoted_s{s}" for s in range(3)],"pairs":[f"t_pair_s{s}_b" for s in range(3)]}
D={a:[rd(t,"mathtest") for t in ts] for a,ts in T.items()}
ix=[i for i in range(5000) if i not in M5]; B=D["base"][0]
def rep(t):
    w=t.split()[-60:]; return len(w)>=60 and len(set(w))<=20
ans=[i for i in ix if B[i]["pred"] is not None]; un=[i for i in ix if B[i]["pred"] is None]
print(f"arm | tokens median/mean | hit limit | stopped, no box | looping at the end | on the {len(ans)} the untrained model answered: "
      f"correct, no answer | on the {len(un)} it left unanswered: correct")
N={}
for a,rs in D.items():
    out=[]; N[a]=[]
    for r in rs:
        n=[len(x) for x in tok([r[i]["text"] for i in ix])["input_ids"]]; N[a].append(dict(zip(ix,n)))
        lim=[k>=1015 for k in n]; na=[r[i]["pred"] is None for i in ix]
        out.append((st.median(n),st.mean(n),100*st.mean(lim),100*st.mean(x and not l for x,l in zip(na,lim)),100*st.mean(rep(r[i]["text"]) for i in ix),
                    100*st.mean(r[i]["correct"] for i in ans),100*st.mean(r[i]["pred"] is None for i in ans),100*st.mean(r[i]["correct"] for i in un)))
    print(a,*[round(st.mean(c),1) for c in zip(*out)],sep=" | ")
for a in ("voted","outvoted","pairs"):
    f=[(sum(r[i]["correct"] and not B[i]["correct"] for i in ix),sum(B[i]["correct"] and not r[i]["correct"] for i in ix)) for r in D[a]]
    b=[Counter("unfinished" if r[i]["pred"] is None else "wrong" for i in ix if B[i]["correct"] and not r[i]["correct"]) for r in D[a]]
    print(a,"fixed/broken per seed",f,"broken as",[dict(x) for x in b])
print("\nby level (4,500): base / voted / outvoted / pairs")
for lv in range(1,6):
    j=[i for i in ix if B[i]["level"]==f"Level {lv}"]
    print(lv,len(j),*[round(100*st.mean(st.mean(r[i]["correct"] for r in rs) for i in j),1) for rs in D.values()])
print("\nshort base answers (<=60 tokens) vs longer: base / voted")
for nm,c in (("<=60",lambda k:k<=60),("61-200",lambda k:60<k<=200),(">200",lambda k:k>200)):
    j=[i for i in ix if c(N["base"][0][i])]; print(nm,len(j),*[round(100*st.mean(st.mean(r[i]["correct"] for r in rs) for i in j),1) for rs in D.values()],"| voted median tokens",st.median(N["voted"][0][i] for i in j))
