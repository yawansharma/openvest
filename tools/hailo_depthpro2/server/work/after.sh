# score pf6 and p8 on the unseen pictures (p9 and p10 score themselves)
export CUDA_VISIBLE_DEVICES=
echo 900 > /proc/self/oom_score_adj
nice -n 10 ../venv/bin/python score_holdout.py score p8 depthpro2s_256x192.onnx holdout.npz > hold_p8.log 2>&1
nice -n 10 ../venv/bin/python score_holdout.py score p4 depthpro2s_256x192.onnx holdout.npz > hold_p4n.log 2>&1
while ! grep -qaE "^RESULT|^[A-Za-z_.]+(Error|Exception):" pf6.log; do sleep 20; done
grep -qa "^RESULT" pf6.log && nice -n 10 ../venv/bin/python score_holdout.py score pf6 depthpro2s_256x192.onnx holdout.npz > hold_pf6.log 2>&1
