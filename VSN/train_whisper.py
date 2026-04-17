import os
import torch
import wandb
import random
from pathlib import Path
from datasets import Dataset, Audio, load_metric
from transformers import (
    WhisperProcessor, 
    WhisperForConditionalGeneration, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ================= 1. 环境与路径配置 =================
MODEL_ID = "openai/whisper-small"
THCHS30_PATH = "/root/shared-nvme/Dataset/data_thchs30/data"
AISHELL_PATH = "/root/shared-nvme/Dataset/data_aishell/wav"
AISHELL_TXT  = "/root/shared-nvme/Dataset/data_aishell/transcript/aishell_transcript_v0.8.txt"
OUTPUT_DIR   = "/root/shared-nvme/whisper_v2_output"
MODEL_CACHE  = "/root/shared-nvme/hf_cache"

os.environ["WANDB_PROJECT"] = "whisper-v2-semantic-boost"
wandb.init(project="whisper-v2-semantic-boost", name="r64-semantic-test")

# ================= 2. 语义增强型数据加载 =================
def load_datasets_semantic():
    print("🔍 扫描音频并清洗文本内容...")
    data_list = []
    
    # THCHS-30
    thchs_wavs = list(Path(THCHS30_PATH).glob("*.wav"))
    for wav in thchs_wavs:
        trn = str(wav) + ".trn"
        if os.path.exists(trn):
            with open(trn, 'r', encoding='utf-8') as f:
                text = f.readline().strip().replace(" ", "") # 去空格，统一语义
                data_list.append({"audio": str(wav), "sentence": text})

    # AISHELL-1
    aishell_text_dict = {}
    if os.path.exists(AISHELL_TXT):
        with open(AISHELL_TXT, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) > 1:
                    aishell_text_dict[parts[0]] = "".join(parts[1:])
                    
    aishell_wavs = list(Path(AISHELL_PATH).rglob("*.wav"))
    for wav in aishell_wavs:
        text = aishell_text_dict.get(wav.stem)
        if text:
            data_list.append({"audio": str(wav), "sentence": text})

    print(f"✅ 数据规模: {len(data_list)} 条记录")
    ds = Dataset.from_list(data_list).cast_column("audio", Audio(sampling_rate=16000))
    return ds.train_test_split(test_size=0.01)

# ================= 3. 模型配置 (LoRA $r=64$ 语义强化) =================
processor = WhisperProcessor.from_pretrained(MODEL_ID, language="chinese", task="transcribe", cache_dir=MODEL_CACHE)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, device_map="auto", torch_dtype=torch.float16, cache_dir=MODEL_CACHE)

model = prepare_model_for_kbit_training(model)
config = LoraConfig(
    r=64,                # 增大秩，提升语义容量
    lora_alpha=128,      # 对应缩放
    target_modules=["q_proj", "v_proj", "out_proj"], # 增加 out_proj 强化特征融合
    lora_dropout=0.05,
    bias="none"
)
model = get_peft_model(model, config)

# 实时数据整理器 (方案 C)
class DataCollatorWhisperOnTheFly:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        input_features, label_features = [], []
        for feature in features:
            audio = feature["audio"]
            inputs = self.processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt")
            input_features.append({"input_features": inputs.input_features[0]})
            labels = self.processor.tokenizer(feature["sentence"]).input_ids
            label_features.append({"input_ids": labels})

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch

# ================= 4. 评估指标与训练参数 =================
metric = load_metric("cer", trust_remote_code=True)

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    cer = metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer}

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=5e-4,       # 降低学习率，收敛更精细
    warmup_steps=1000,
    max_steps=10000,          # 增加步数，让语义“发酵”
    fp16=True,
    eval_strategy="steps",    # 针对新版本 transformers 的修复
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=1000,
    eval_steps=1000,
    logging_steps=50,
    report_to="wandb",
    remove_unused_columns=False,
    push_to_hub=False,
)

# ================= 5. 启动训练 =================
raw_datasets = load_datasets_semantic()
trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=raw_datasets["train"],
    eval_dataset=raw_datasets["test"],
    data_collator=DataCollatorWhisperOnTheFly(processor),
    processing_class=processor, # 针对新版本 transformers 的修复
    compute_metrics=compute_metrics,
)

print("🔥 炼丹炉再次开火，正在向更强的语义理解进发...")
trainer.train()

# ================= 6. [新增] 识别测试环节 =================
print("\n🎯 训练完成！正在随机抽取验证集样本进行真实识别测试...")
model.eval()
test_samples = raw_datasets["test"].select(random.sample(range(len(raw_datasets["test"])), 5))

for i, sample in enumerate(test_samples):
    audio = sample["audio"]
    # 提取特征
    input_features = processor(audio["array"], sampling_rate=audio["sampling_rate"], return_tensors="pt").input_features.to("cuda").half()
    
    # 生成预测 (开启 Beam Search 提升语义)
    with torch.no_grad():
        predicted_ids = model.generate(input_features, num_beams=5, max_length=225)
    
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    
    print("-" * 30)
    print(f"测试样本 {i+1}")
    print(f"📄 参考真值: {sample['sentence']}")
    print(f"🤖 模型识别: {transcription}")

wandb.finish()