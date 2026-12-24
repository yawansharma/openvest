while pgrep -u "$USER" -f "sweep.py [stu]" > /dev/null; do sleep 20; done
export CUDA_VISIBLE_DEVICES=0 TF_FORCE_GPU_ALLOW_GROWTH=true
export LD_LIBRARY_PATH=$(ls -d $PWD/../venv/lib/python3.10/site-packages/nvidia/*/lib | tr "\n" ":")
echo 800 > /proc/self/oom_score_adj
nice -n 10 ../venv/bin/python noise.py s1 > noise.log 2>&1
echo NOISE-EXIT $? >> noise.log
