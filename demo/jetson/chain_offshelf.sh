#!/bin/bash
cd /path/to/demo
for tv in "r15 flat" "r15 3d" "r15 aarl" "orion flat" "orion aarl" "r1 flat" "r1 3d" "r1 aarl" "autovla flat" "autovla 3d" "autovla aarl"; do
  set -- $tv
  ~/demo/run_offshelf.sh $1 $2 > /dev/null 2>&1; echo "OFFSHELF_DONE $1 $2 $(date)"
done
echo "CHAIN_OFFSHELF_DONE $(date)"
