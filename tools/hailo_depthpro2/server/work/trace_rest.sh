cd /var/tmp/dp2s_dp2s/work; until [ $(grep -al FINISHED trace2_*_[01].log | wc -l) = 4 ] || ! pgrep -u user -f 'python trace2.py' >/dev/null; do sleep 5; done
CUDA_VISIBLE_DEVICES=0 ../venv/bin/python trace2.py rf1 2 3 > trace2_rf1_2.log 2>&1 & CUDA_VISIBLE_DEVICES=1 ../venv/bin/python trace2.py rg1 2 3 > trace2_rg1_2.log 2>&1 & wait
