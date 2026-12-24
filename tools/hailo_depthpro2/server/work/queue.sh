# start the queued recipes one by one: at most 4 of my trials at a time and only with 35 GB still available
for s in "$@"; do
  while [ $(pgrep -u "$USER" -fc "^\.\./venv/bin/python sweep.py") -ge 8 ] || [ $(free -g | awk "NR==2{print \$7}") -lt 35 ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES= TF_NUM_INTRAOP_THREADS=16 TF_NUM_INTEROP_THREADS=2 OMP_NUM_THREADS=16 nohup setsid bash -c "echo 800 > /proc/self/oom_score_adj; exec nice -n 10 ../venv/bin/python sweep.py $s $s.txt 1" > $s.log 2>&1 < /dev/null &
  echo "started $s $(date +%T)"; sleep 90
done
