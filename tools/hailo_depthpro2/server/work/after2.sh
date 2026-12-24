export CUDA_VISIBLE_DEVICES=
echo 900 > /proc/self/oom_score_adj
nice -n 10 ../venv/bin/python score_holdout.py score pf6 depthpro2s_256x192.onnx holdout.npz > hold_pf6.log 2>&1
nice -n 10 ../venv/bin/python score_holdout.py score p10n depthpro2s_256x192.onnx holdout.npz > hold_p10.log 2>&1
