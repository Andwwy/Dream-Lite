"""Thin wrappers around vLLM offline generation, with throughput bookkeeping."""
import atexit
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

BASE = "Qwen/Qwen3-1.7B-Base"
# bfloat16 on the RTX 4090. A T4 has no bfloat16 support: set DREAMLITE_DTYPE=float16 there.
DTYPE = os.environ.get("DREAMLITE_DTYPE", "bfloat16")


# vLLM allows ranks 1, 8, 16, 32, 64, 128, ...; 64 covers our rank-16 and rank-64 adapters.
MAX_LORA_RANK = 64


def load_llm(model, max_num_seqs=256, adapter=None):
    """A vLLM engine for `model`; `adapter` (a lora.save_adapter file) is applied beside the base weights, as in training.

    LoRA is enabled with or without an adapter, so untrained and trained models run through the same engine.
    """
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    llm = LLM(model=model, dtype=DTYPE, max_model_len=int(os.environ.get("DREAMLITE_MAX_LEN", 4096)), seed=0, enable_lora=True, max_lora_rank=MAX_LORA_RANK,
              gpu_memory_utilization=float(os.environ.get("DREAMLITE_GPU_FRAC", "0.90")),
              # beside a training run: a fixed cache, since free memory cannot be measured while the training's changes
              kv_cache_memory_bytes=int(float(os.environ.get("DREAMLITE_KV_GB", 0)) * 2**30) or None,
              max_num_seqs=int(os.environ.get("DREAMLITE_MAX_SEQS", max_num_seqs)))
    llm.lora_request = None
    if adapter:
        from .lora import to_peft
        path = to_peft(adapter, tempfile.mkdtemp(prefix="dreamlite_lora_"), model)
        atexit.register(shutil.rmtree, path, True)       # a rank-64 adapter in float32 is about 290 MB
        llm.lora_request = LoRARequest(Path(adapter).stem, 1, path)
    return llm


def _line_tqdm(*args, **kwargs):
    """A progress bar that prints one full line every 2 minutes, so `tail -n 1` of a log shows progress."""
    import sys
    from tqdm import tqdm

    class LineTqdm(tqdm):
        def display(self, msg=None, pos=None):
            print(self.__str__(), file=sys.stderr, flush=True)

    kwargs.pop("dynamic_ncols", None)
    return LineTqdm(*args, mininterval=120, ncols=100, **kwargs)


def generate(llm, prompts, with_finish=False, **sampling):
    """Returns (list of lists of completion texts, stats dict).

    with_finish=True returns (text, finish_reason) pairs instead of texts;
    finish_reason is "length" when the completion ran into max_tokens.
    """
    from vllm import SamplingParams
    t = time.time()
    outs = llm.generate(prompts, SamplingParams(**sampling), use_tqdm=_line_tqdm, lora_request=llm.lora_request)
    dt = time.time() - t
    comps = [c for o in outs for c in o.outputs]
    n_out = sum(len(c.token_ids) for c in comps)
    stats = dict(seconds=round(dt, 1), sequences=len(comps), output_tokens=n_out,
                 output_tokens_per_s=round(n_out / dt), mean_output_tokens=round(n_out / len(comps), 1),
                 hit_max_tokens=round(sum(c.finish_reason == "length" for c in comps) / len(comps), 3))
    if with_finish:
        return [[(c.text, c.finish_reason) for c in o.outputs] for o in outs], stats
    return [[c.text for c in o.outputs] for o in outs], stats


def update_json(path, **kw):
    """Merge keys into a JSON file (created if missing)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(path.read_text()) if path.exists() else {}
    d.update(kw)
    path.write_text(json.dumps(d, indent=2))
    return d
