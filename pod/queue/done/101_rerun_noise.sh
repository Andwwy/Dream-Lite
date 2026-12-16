# Run-to-run noise check (2026-12-13). The stack check in job 100 found that base on dev, with the same
# vLLM / torch / transformers versions as 2026-12-07, changes 33 of 500 right/wrong outcomes (45.8 -> 46.8).
# Re-run base on the other sets, and re-evaluate one stored recipe adapter and one stored control adapter,
# to measure how much a score moves when nothing but the run changes.
source /root/Dream-Lite/pod/lib.sh
eval_model b0_chk "$BASE" gsmdev,math500,gsm8k,mathtest
result b0_chk "base re-run 2026-12-13, same versions (run-to-run noise check)"
for t in big57_100k_s0 bigany_100k_s0; do
  rm -f $O/results/${t}_chk.json
  NOTE="re-evaluation 2026-12-13 of the stored adapter $t (run-to-run noise check)" \
    eval_adapter ${t}_chk $O/adapters/$t.pt dev,gsmdev,math500,gsm8k,mathtest
done
