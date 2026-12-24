export CUDA_VISIBLE_DEVICES=
for m in depthpro2s_256x192 smooth0.5 smooth0.8; do nice -n 5 ../venv/bin/python sim8.py $m.onnx depthpro2s_256x192.onnx calib_256x192.npz 2>&1 | grep -E "^SIM|Error"; done
nice -n 5 ../venv/bin/python sim8.py smooth0.8.onnx depthpro2s_256x192.onnx calib_256x192.npz layers 2>&1 | grep -E "^LAYER|Error"; echo SIM-DONE
