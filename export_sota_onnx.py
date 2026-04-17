from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
from transformers import WhisperProcessor
import os

# 🛡️ 强制使用国内镜像拉取缺失的字典，杜绝网络报错
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

print("🚀 启动纯代码级 ONNX 转换流水线...")

model_dir = "D:/MATLABsys/VSN/whisper_sota_merged"
save_dir = "D:/MATLABsys/VSN/whisper_sota_onnx"

if not os.path.exists(model_dir):
    raise FileNotFoundError(f"❌ 找不到原始模型文件夹: {model_dir}")

os.makedirs(save_dir, exist_ok=True)

print(f"📥 [1/2] 正在将 PyTorch SOTA 权重烧制为 ONNX (出现 TracerWarning 是正常现象，说明正在成功构图)...")
# 这里会读取你本地的绝杀权重
model = ORTModelForSpeechSeq2Seq.from_pretrained(model_dir, export=True)

print(f"📥 [2/2] 正在拉取完整的官方 Tokenizer 字典进行拼装...")
# 核心魔法：直接从官方 base 底座拉取完整的字典 (Whisper 的中文字典是通用的)
processor = WhisperProcessor.from_pretrained("openai/whisper-base")

print(f"💾 正在将 ONNX 模型和完整字典物理固化至本地...")
model.save_pretrained(save_dir)
processor.save_pretrained(save_dir)

print("\n" + "="*50)
print(f"🎉 完美绝杀！SOTA ONNX 模型已成功生成至: {save_dir}")
print("="*50 + "\n")