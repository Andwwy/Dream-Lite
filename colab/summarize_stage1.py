"""Summarize Stage 1 (matched-prompt) results against b0_colab, with answered/unanswered splits."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def split_vs_b0(out_dir, tag, subset, b0_tag="b0_colab"):
    fb = Path(out_dir) / "outputs" / f"{b0_tag}.{subset}.jsonl"
    ft = Path(out_dir) / "outputs" / f"{tag}.{subset}.jsonl"
    if not fb.exists() or not ft.exists():
        return None
    b, t = load_jsonl(fb), load_jsonl(ft)
    if len(b) != len(t):
        return None
    ans = [i for i, x in enumerate(b) if x["pred"] is not None]
    un = [i for i, x in enumerate(b) if x["pred"] is None]
    return dict(
        ans_delta=sum(t[i]["correct"] for i in ans) - sum(b[i]["correct"] for i in ans),
        ans_n=len(ans),
        unans_right=sum(t[i]["correct"] for i in un),
        unans_n=len(un),
        no_answer=sum(x["pred"] is None for x in t),
    )


def mean_sd(vals):
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return f"{m:.1f}"
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return f"{m:.1f} ± {sd:.1f}"


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/dream-lite/stage1")
    res_dir = out_dir / "results"
    if not res_dir.exists():
        print(f"No results yet in {res_dir}")
        return

    b0_path = res_dir / "b0_colab.json"
    b0 = json.loads(b0_path.read_text(encoding="utf-8")) if b0_path.exists() else {}
    b0_dev = b0.get("dev", {}).get("accuracy")
    b0_gsm = b0.get("gsmdev", {}).get("accuracy")

    groups = defaultdict(list)
    order = ["mp_null_80k", "mp_null_550k", "mp_gold_80k", "mp_gold_550k"]
    for p in sorted(res_dir.glob("*.json")):
        tag = p.stem
        if tag == "b0_colab":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "dev" not in d:
            continue
        grp = tag.rsplit("_s", 1)[0] if "_s" in tag else tag
        sp = split_vs_b0(out_dir, tag, "dev")
        groups[grp].append((tag, d, sp))
        if grp not in order:
            order.append(grp)

    print("\n=== STAGE 1 SUMMARY (matched 4-shot training prompt) ===")
    if b0_dev is not None:
        print(f"Anchor b0_colab: dev = {b0_dev:.2f}% (no_answer={b0['dev']['no_answer']}), "
              f"gsmdev = {b0_gsm:.2f}%\n")

    header = f"{'Config':<16} {'Seeds':>5} {'Steps':>5} {'SolTok':>8} {'dev':>11} {'vs B0':>7} {'ans Δ':>7} {'unans':>6} {'gsmdev':>11}"
    print(header)
    print("-" * len(header))
    for grp in order:
        items = groups.get(grp)
        if not items:
            continue
        devs = [d["dev"]["accuracy"] for _, d, _ in items]
        gsms = [d["gsmdev"]["accuracy"] for _, d, _ in items if "gsmdev" in d]
        steps = round(sum(d["train"]["steps"] for _, d, _ in items) / len(items))
        sol = round(sum(d["train"].get("sol_tokens", 0) for _, d, _ in items) / len(items))
        ans_d = [sp["ans_delta"] for _, _, sp in items if sp]
        unans = [sp["unans_right"] for _, _, sp in items if sp]
        dv = f"{(sum(devs)/len(devs) - b0_dev):+.1f}" if b0_dev is not None else "-"
        ad = f"{(sum(ans_d)/len(ans_d)):+.1f}" if ans_d else "-"
        un = f"{(sum(unans)/len(unans)):.1f}" if unans else "-"
        gs = mean_sd(gsms) if gsms else "-"
        print(f"{grp:<16} {len(items):>5} {steps:>5} {sol:>8} {mean_sd(devs):>11} {dv:>7} {ad:>7} {un:>6} {gs:>11}")

    print("\nPer-seed details:")
    for grp in order:
        for tag, d, sp in groups.get(grp, []):
            tr = d.get("train", {})
            sp_str = f"ansΔ={sp['ans_delta']:+d} unans={sp['unans_right']}/{sp['unans_n']}" if sp else ""
            print(f"  {tag:<18} dev={d['dev']['accuracy']:5.2f} gsmdev={d.get('gsmdev',{}).get('accuracy',0):5.2f} "
                  f"steps={tr.get('steps')} sol={tr.get('sol_tokens')} loss={tr.get('loss_first')}->{tr.get('loss_last')} "
                  f"peak={tr.get('peak_gpu_gb')}GB {sp_str}")


if __name__ == "__main__":
    main()
