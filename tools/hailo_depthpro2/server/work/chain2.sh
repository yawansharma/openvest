while ! grep -q NOISE-EXIT noise.log 2>/dev/null || pgrep -u "$USER" -f "sweep.py g1 " > /dev/null; do sleep 20; done
export CUDA_VISIBLE_DEVICES=0 TF_FORCE_GPU_ALLOW_GROWTH=true
export LD_LIBRARY_PATH=$(ls -d $PWD/../venv/lib/python3.10/site-packages/nvidia/*/lib | tr "\n" ":")
echo 800 > /proc/self/oom_score_adj
nice -n 10 ../venv/bin/python sweep.py v3 v3.txt 1 > v3.log 2>&1
