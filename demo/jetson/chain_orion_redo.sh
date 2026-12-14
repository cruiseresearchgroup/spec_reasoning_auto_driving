#!/bin/bash
cd /path/to/demo
until grep -q CHAIN_OFFSHELF_DONE logs/chain_offshelf.log 2>/dev/null; do sleep 60; done
mkdir -p results_offshelf/failed_tuplecache; mv results_offshelf/orion_*Thor.* results_offshelf/failed_tuplecache/ 2>/dev/null
for v in flat aarl; do ~/demo/run_offshelf.sh orion $v > /dev/null 2>&1; echo "OFFSHELF_DONE orion $v $(date)"; done
echo "CHAIN_ORION_REDO_DONE $(date)"
