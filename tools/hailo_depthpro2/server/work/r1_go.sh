cd /var/tmp/dp2s_dp2s/work; until [ $(grep -al FINISHED trace2_*_[01].log | wc -l) = 4 ] || ! pgrep -u $(id -u) -f "trace2.py r[fg]1 [01] 3" >/dev/null; do sleep 5; done
exec bash q3.sh r1 1
