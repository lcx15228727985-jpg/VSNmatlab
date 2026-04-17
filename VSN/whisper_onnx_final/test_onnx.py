# 测试 ONNX 模型加载
import sys
import os
os.chdir(r"D:\MATLABsys\VSN\whisper_onnx_final")

# 添加 site-packages
for p in sys.path:
    if 'a2s' in p and 'site-packages' in p:
        if sys.path[0] != p:
            sys.path.remove(p)
            sys.path.insert(0, p)
        break

import onnxruntime as ort

model_path = "./whisper_onnx_final"
encoder_path = os.path.join(model_path, "encoder_model.onnx")
decoder_path = os.path.join(model_path, "decoder_model.onnx")

print(f"Checking files...")
print(f"  encoder exists: {os.path.exists(encoder_path)}")
print(f"  decoder exists: {os.path.exists(decoder_path)}")

sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

print("Loading encoder...")
encoder = ort.InferenceSession(encoder_path, sess_options, providers=['CPUExecutionProvider'])
print(f"Encoder inputs: {[inp.name for inp in encoder.get_inputs()]}")
print(f"Encoder outputs: {[out.name for out in encoder.get_outputs()]}")

print("\nLoading decoder...")
decoder = ort.InferenceSession(decoder_path, sess_options, providers=['CPUExecutionProvider'])
print(f"Decoder inputs: {[inp.name for inp in decoder.get_inputs()]}")
print(f"Decoder outputs: {[out.name for out in decoder.get_outputs()]}")

print("\nAll OK!")