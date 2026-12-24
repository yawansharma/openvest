#!/bin/bash
cd /var/tmp/dp2s_dp2s/train; export UV_HTTP_TIMEOUT=600
for i in 1 2 3 4; do ./inst.sh > inst.log 2>&1; grep -q "INST-END 0" inst.log && break; sleep 5; done
env/bin/python -c "import torch,timm,cv2;assert torch.cuda.is_available();print(torch.__version__,timm.__version__,cv2.__version__)" || { echo "GO FAILED"; exit 1; }
C="rot=rotn seed=0 lr=1e-4 steps=4000 batch=32 scale=3"
./run.sh 0 scale3 $C noise=0.1 & ./run.sh 1 scale3_n0.2 $C noise=0.2 & wait; echo GO-END
