# Multi-GPU demo and appendix measurements

Everything here measures the *same frozen inputs* on different GPUs (Jetson AGX Thor, L40S, H100 NVL) so that the videos
and figures compare hardware, not data.

* `code/run_demo_alpamayo.py` (`--target r1|r15`, `--rope 1d|3d`), `run_demo_autovla.py`, `run_demo_orion.py`: per-decision
  runners. For every decision they run the AR pass and the speculative pass (batch 1, greedy, bf16, SDPA), record prefill /
  reasoning / trajectory-head time, accepted tokens and the predicted trajectory into `out/<target>/<GPU>/<scene>/decisions.json`.
  Inputs are "packs": `<scene>/{meta.json, frames/f###.jpg, inputs/kXX/...}` (`build_autovla_pack.py`, `gen_orion_clip.py`).
* `code/render_demo_race.py`, `render_all.py`: stop-and-go race videos (think = measured latency, drive = footage) for one GPU
  (two panels) or a grid of GPUs; `summarize_demo.py` prints the per-cell table (ratio of means).
* `code/offshelf/`: test-off evaluators used for the appendix (R1, R1.5, ORION = the paper evaluators with an in-loop
  prefill timer; AutoVLA = fixed AR baseline). `offshelf_load.py` pools the AR baseline per GPU and the acceptance per draft
  across GPUs; `summarize_offshelf.py` and `plot_gpu_compare.py` (`--by gpu --zoom 1.0 --r15_flat16 --acc_all_gpus`) make the
  tables and the per-GPU figures; `compare_clip_traces.py` diffs two runs clip by clip.
* `jobs/`: SLURM scripts used on the cluster; `jetson/`: launchers for the Jetson (JetPack 7 / CUDA 13, torch 2.14 + sm_110).

Runners import the target code from `--code_root/<alpamayo_r1_src|alpamayo15_src|dflash_src|orion_src|autovla_src>`;
point those at `../alpamayo/src/alpamayo_r1`, `../alpamayo/src/alpamayo1_5`, `../alpamayo/src/dflash`, `../orion`,
and your AutoVLA checkout (symlinks are fine).
