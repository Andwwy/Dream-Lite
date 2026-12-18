# Dream-Lite

A small rebuild of the "dreaming" idea on Qwen3-1.7B-Base: the model writes its own math problems and trains itself on them
with LoRA. No correct answers are used in training.

**Trained model:** https://huggingface.co/Andwwy/dream-lite-qwen3-1.7b-lora

## Result

MATH test set (4,500 problems), one greedy answer per problem, mean of 6 training runs.

| Model | MATH | Change (95% range) |
|---|---|---|
| Untrained | 39.1 | |
| Untrained, "write a step-by-step solution" added to the prompt | 43.6 | +4.5 [+3.2, +5.7] |
| After dream cycle 1 | 45.6 | +6.5 [+5.3, +7.7] |
| After dream cycle 2 | **56.3** | **+17.1 [+15.2, +19.1]** |

The trained models are tested without the step-by-step line. A third cycle made them worse. On GSM8K and HumanEval there is
no change we can measure; MMLU is about 1 point lower.

## How it works

In each dream cycle the current model writes new problems, answers them from a plain 4-shot prompt, and is trained to match a
frozen copy of itself that reads the same answer with a step-by-step instruction in its prompt. The next cycle starts from the
model the last one produced. 500 MATH-train problems with answers pick the checkpoint; they are never trained on.

## Where things are

| What | Where |
|---|---|
| All results and what they mean | `overnight/RESULTS.md` |
| Run log, plans written before each run | `overnight/POD_LOG.md` |
| Dream cycles | `dreamlite/cycles.py` (dreaming `imagine.py`, training `opsd.py`, LoRA `lora.py`) |
| Evaluation | `dreamlite/longeval.py`, `dreamlite/mmlu.py`, `dreamlite/humaneval.py` |
| Google Cloud Run job | `pod/gcp_job.sh` |
| Result files and tables | `results/gcp/` |

Stack: vLLM for generation and evaluation, PyTorch for training, Google Cloud Run with one RTX PRO 6000 per run.
