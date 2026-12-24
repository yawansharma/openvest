# Scripts that ran on the GPU server

Copies of the shell, Python and recipe (`*.txt`, `*.alls` settings) files used to quantise, compile and retrain Depth Pro 2 on an x86 machine with two GPUs (2026-12-22/23). `work/` = quantise, score, compile; `train/` = retraining runs.

They are a record, not a package: paths point at `/var/tmp/dp2s_*` on that machine, and they need Hailo's Dataflow Compiler 3.34 (not included), the data files (`*.npz`) and the model weights (not in git). `qat.py` itself is in the folder above.
