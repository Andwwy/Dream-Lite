# Final check (choice written in POD_LOG 07:55 before any test number). Test sets only here.
source /root/Dream-Lite/pod/lib.sh
step "B0"; eval_model b0_pod $BASE math500,gsm8k,mathtest
has b0_pod mmlu || $PY -m dreamlite.mmlu --model $BASE --tag b0_pod --out $O
result b0_pod "final: B0 same stack"
test_one() {  # test_one <tag> <adapter> <sets> [mmlu]
  local tag=$1 ad=$2 sets=$3
  [ -d "$M/$tag" ] || $PY -m dreamlite.merge --adapter "$ad" --out "$M/$tag"
  step "test $tag $sets"; eval_model "$tag" "$M/$tag" "$sets"
  if [ "${4:-}" = mmlu ]; then has "$tag" mmlu || $PY -m dreamlite.mmlu --model "$M/$tag" --tag "$tag" --out $O; fi
  result "$tag" "final test"
  rm -rf "$M/$tag"
}
for s in 0 1 2 3 4 5 6 7; do test_one big57_100k_s$s $O/adapters/big57_100k_s$s.pt math500,gsm8k,mathtest mmlu; done
for s in 0 1 2; do test_one bigany_100k_s$s $O/adapters/bigany_100k_s$s.pt math500,gsm8k; done
test_one hard57_ep1 $O/adapters/hard57.ep1.pt math500,gsm8k
for s in 1 2; do test_one hard57_1p_s$s $O/adapters/hard57_1p_s$s.pt math500,gsm8k; done
for s in 0 1 2; do test_one bigany_100k_s$s $O/adapters/bigany_100k_s$s.pt mathtest; done
step "final done"
