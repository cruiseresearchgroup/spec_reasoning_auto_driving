#!/bin/bash
cd /path/to/demo; L=/path/to/demo/logs
wait_file() { until [ -f "$1" ] && grep -q "PULLED $(basename $1)" $L/pull_variants.log 2>/dev/null; do sleep 60; done; }
wait_data() { until grep -q "DATA_$1_OK" $L/pull_data.log 2>/dev/null; do sleep 60; done; }
for tv in "r1 3d" "r1 aarl" "r15 3d" "autovla 3d" "r15 aarl" "autovla aarl" "orion aarl"; do
  set -- $tv; source /path/to/demo/variant_map.sh $1 $2
  [ -f $CK ] && [ "$(stat -c %s $CK)" -gt 400000000 ] || wait_file $CK
  ~/demo/run_variant.sh $1 $2 > $L/variant_${1}_${2}.log 2>&1; echo "VARIANT_DONE $1 $2 $(date)"
done
echo "VARIANTS_ALL_DONE $(date)"
wait_data R15; for v in flat 3d aarl; do ~/demo/run_offshelf.sh r15 $v > /dev/null 2>&1; echo "OFFSHELF_DONE r15 $v $(date)"; done
wait_data ORION; for v in flat aarl; do ~/demo/run_offshelf.sh orion $v > /dev/null 2>&1; echo "OFFSHELF_DONE orion $v $(date)"; done
wait_data R1; for v in flat 3d aarl; do ~/demo/run_offshelf.sh r1 $v > /dev/null 2>&1; echo "OFFSHELF_DONE r1 $v $(date)"; done
wait_data AUTOVLA; for v in flat 3d aarl; do ~/demo/run_offshelf.sh autovla $v > /dev/null 2>&1; echo "OFFSHELF_DONE autovla $v $(date)"; done
echo "CHAIN_VARIANTS_DONE $(date)"
