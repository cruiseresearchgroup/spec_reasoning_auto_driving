#!/bin/bash
S=user@cluster:/path/to/workspace/data
cd /path/to/demo; mkdir -p data
pull() { rsync -a --partial --info=progress2 "$S/$1/" "data/$2/" && echo "DATA_$3_OK $(ls data/$2 | wc -l) files $(date)"; }
pull target_coc_outputs_alpamayo15_offshelf target_coc_outputs_alpamayo15_offshelf R15
pull orion_splits/test_off orion_splits_test_off ORION
pull alpamayo_clips_offshelf alpamayo_clips_offshelf R1
until ssh -o BatchMode=yes user@cluster 'grep -q AVOFF_DONE /path/to/workspace/demo/logs/rsync_av_off.log' 2>/dev/null; do sleep 120; done
pull autovla_target_outputs_nuplan_test autovla_target_outputs_nuplan_test AUTOVLA
echo PULL_DATA_DONE
