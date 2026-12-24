CUDA_VISIBLE_DEVICES= nice -n 5 timeout 1500 ../venv/bin/python sim8.py smooth0.5.onnx depthpro2s_256x192.onnx calib_256x192.npz layers > layers.log 2>&1; echo EXIT $? >> layers.log
