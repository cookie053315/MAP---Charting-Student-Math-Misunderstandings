import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed, \
    BitsAndBytesConfig, PrinterCallback
from datasets import Dataset
import torch
from peft import get_peft_model, LoraConfig


def set_global_seed(seed):
    random.seed(seed)
    # NumPy
    np.random.seed(seed)
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多GPU情况下
    # 确保CUDA卷积操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # HuggingFace Transformers
    set_seed(seed)
    # 设置环境变量（部分库可能依赖）
    os.environ["PYTHONHASHSEED"] = str(seed)


# 调用函数设置种子
set_global_seed(314)
torch.cuda.empty_cache()
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
model_root = "/root/autodl-tmp/gamma"
EPOCHS = 2
train_root='/root/autodl-tmp/MAP_DATA/map-charting-student-math-misunderstandings/train.csv'
le = LabelEncoder()
training_args = TrainingArguments(
    output_dir = "/root/autodl-tmp/saved_model/",
    do_train=True,
    do_eval=True,
    eval_strategy="steps",
    save_strategy="steps", #no for no saving
    num_train_epochs=3,
    per_device_train_batch_size=4,  # 单卡批次减半（从4→2）
    gradient_accumulation_steps=4,
    per_device_eval_batch_size=32,  # 评估批次从16减到8
    learning_rate=7e-5,
    logging_dir="/root/autodl-tmp/logs/",
    logging_steps=10,
    save_steps=500,
    eval_steps=500,
    save_total_limit=1,
    metric_for_best_model="map@3",
    greater_is_better=True,
    load_best_model_at_end=True,
    report_to="none",
    label_names=['labels'],
    max_grad_norm=50.0,
    warmup_ratio=0.1,
    weight_decay=0.01,
    lr_scheduler_type="cosine",  # 余弦调度器（替代默认的linear）
    bf16=True,
    fp16=False,
)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  # 4位量化（显存占用仅为FP16的1/4）
    bnb_4bit_use_double_quant=True,  # 双量化，进一步压缩
    bnb_4bit_quant_type="nf4",       # 推荐的4位量化类型（适配自然语言）
    bnb_4bit_compute_dtype=torch.bfloat16,  # 计算时用bfloat16保持精度
    llm_int8_skip_modules = ["score","classifier_head1", "classifier_head2"]
)
# 配置lora参数
lora_config = LoraConfig(
r=8,  # LoRA的秩，控制低秩矩阵的维度
lora_alpha=32,  # 缩放因子
target_modules=[ "q_proj", "k_proj", "v_proj",
                "down_proj","up_proj","o_proj","gate_proj"
                 ],
lora_dropout=0.2,
bias="none",  # 不训练偏置参数
task_type="SEQ_CLS",  # 序列分类任务
)

def format_input(row):
    x = "Yes"
    if not row['is_correct']:
        x = "No"
    return (
        f"Question: {row['QuestionText']}\n"
        f"Answer: {row['MC_Answer']}\n"
        f"Correct? {x}\n"
        f"Student Explanation: {row['StudentExplanation']}"
    )
"""题目误差函数"""
def compute_map3(eval_pred):
    logits, labels = eval_pred
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()

    top3 = np.argsort(-probs, axis=1)[:, :3]  # Top 3 predictions
    match = (top3 == labels[:, None])

    # Compute MAP@3 manually
    map3 = 0
    for i in range(len(labels)):
        if match [i, 0]:
            map3 += 1.0
        elif match [i, 1]:
            map3 += 1.0 / 2
        elif match [i, 2]:
            map3 += 1.0 / 3
    map3 /= len(labels)

    # 计算正确率（Accuracy）：Top1预测是否正确
    top1 = np.argmax(probs, axis=1)  # 取概率最高的标签（Top1）
    correct = (top1 == labels).sum()  # 统计正确的样本数
    accuracy = correct / len(labels)  # 正确率 = 正确样本数 / 总样本数

    # 返回包含两个指标的字典
    return {"map@3": map3, "accuracy": accuracy}

class MAPDATA:
    def __init__(self, file_path , model_name, max_len=256):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name,local_files_only=True)
        self.max_len = max_len
        self.train = pd.read_csv(file_path)
        self.num_labels=0
    def load_and_label_data(self):
        # 确定标签列并编码
        self.train.Misconception = self.train.Misconception.fillna('NA')
        self.train['target'] = self.train.Category + ":" + self.train.Misconception
        self.train['labels'] = le.fit_transform(self.train['target'])
        self.num_labels = len(le.classes_)
        return self.train
    def text_load(self):
        """文本列合并"""
        idx = self.train.apply(lambda row: row.Category.split('_')[0], axis=1) == 'True'
        correct = self.train.loc[idx].copy()
        correct['c'] = correct.groupby(['QuestionId', 'MC_Answer']).MC_Answer.transform('count')
        correct = correct.sort_values('c', ascending=False)
        correct = correct.drop_duplicates(['QuestionId'])
        correct = correct[['QuestionId', 'MC_Answer']]
        correct['is_correct'] = 1

        self.train = self.train.merge(correct, on=['QuestionId', 'MC_Answer'], how='left')
        self.train.is_correct = self.train.is_correct.fillna(0)
        self.train['text'] = self.train.apply(format_input, axis=1)
        cols = ['text', 'labels']
        self.train = Dataset.from_pandas(self.train[cols])
        return self.train
    def tokenize_text(self):
        """词元分词器"""

        def tokenize(batch):
            return self.tokenizer(batch["text"], padding="max_length", truncation=True, max_length=256)

        self.train = self.train.map(tokenize, batched=True)
        columns = ['input_ids', 'attention_mask', 'labels']
        self.train.set_format(type='torch', columns=columns)
        return self.train
    def run_pipeline(self):
        self.load_and_label_data()
        self.text_load()
        self.tokenize_text()
        return self.train


class CustomTrainer(Trainer):
    def training_step(self, model, inputs,num_items_in_batch):
        model.train()
        inputs = self._prepare_inputs(inputs)

        # 前向计算损失
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        # 计算梯度（反向传播）
        self.accelerator.backward(loss)

        # 只对可训练参数（LoRA适配器）进行梯度裁剪
        if self.args.max_grad_norm is not None and self.args.max_grad_norm > 0:
            # 筛选出需要训练的参数（requires_grad=True）
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if trainable_params:  # 确保存在可训练参数
                self.accelerator.clip_grad_norm_(
                    trainable_params,  # 仅裁剪可训练参数（LoRA）
                    self.args.max_grad_norm,
                    norm_type=2
                )

        return loss.detach() / self.args.gradient_accumulation_steps
math_processor=MAPDATA(train_root, model_root)
train=math_processor.run_pipeline()
split_ds=train.train_test_split(test_size=0.2,shuffle=True)
train_ds = split_ds['train']  # 训练集
val_ds = split_ds['test']    # 测试集

model = AutoModelForSequenceClassification.from_pretrained(
    model_root,
    num_labels=math_processor.num_labels,
    torch_dtype=torch.bfloat16,
    device_map="auto",

    quantization_config=bnb_config  # 启用量化
)
model = get_peft_model(model, lora_config)
trainer = CustomTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=math_processor.tokenizer,
    compute_metrics=compute_map3,
)
trainer.train()
trainer.save_model("/root/autodl-tmp/saved_model/")
math_processor.tokenizer.save_pretrained("/root/autodl-tmp/saved_model/")
