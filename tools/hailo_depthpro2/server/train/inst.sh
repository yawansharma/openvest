#!/bin/bash
cd /var/tmp/dp2s_dp2s; export UV_CACHE_DIR=$PWD/uvcache UV_PYTHON_INSTALL_DIR=$PWD/python
uv pip install --python train/env/bin/python torch==2.9.1+cu128 torchvision==0.24.1+cu128 timm==1.0.32 opencv-python-headless "numpy<2.3" --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
echo "INST-END $?"
