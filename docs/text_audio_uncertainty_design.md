# 文本-音频跨模态对比学习与不确定性融合实现方案

本文档基于当前 `speech-emotion` 项目的代码结构，整理如何在原 CA-MSER 音频模型基础上加入文本模态、文本-音频跨模态对比学习，以及基于不确定性的多模态融合。目标不是重写整个项目，而是在现有复现代码上做一条清晰、可验证、可消融的改进路线。

实现状态：当前仓库的 `--use_text_model` 训练路径已经按本文 A5 Full Model 主线改造，即音频 + 文本 + CLIP 对齐 + 不确定性融合一起训练；消融实验入口后续可在此基础上继续拆分。

## 1. 目标设计

原始 CA-MSER 主要使用三类音频信息：

- 语谱图分支：`AlexNet` 提取谱图特征。
- MFCC 分支：`BiLSTM` 提取时序声学特征。
- Wav2Vec2 分支：预训练语音模型提取高层语音表征。

你的改进目标可以定义为：

1. 为每个 utterance 引入文本模态表示 `h_t`。
2. 将多个音频 segment 聚合成 utterance 级音频表示 `h_a`。
3. 用跨模态对比学习约束 `h_a` 和 `h_t` 在语义空间对齐。
4. 分别估计音频模态和文本模态的不确定性。
5. 根据不确定性动态融合两种模态，得到最终情感分类结果。

推荐的整体结构：

```text
audio segments
  -> spectrogram encoder
  -> mfcc encoder
  -> wav2vec2 encoder
  -> segment embeddings h_seg
  -> masked attention pooling
  -> utterance audio embedding h_a

utterance transcript
  -> BERT / pre-extracted BERT CLS
  -> projection
  -> text embedding h_t

h_a, h_t
  -> contrastive projection z_a, z_t
  -> CLIP / InfoNCE alignment loss

h_a, h_t
  -> gaussian heads: mu_a, var_a, mu_t, var_t
  -> uncertainty-aware fusion
  -> classifier
```

## 2. 当前代码实现概览

当前项目里已经开始实现这条路线，主要分布在这些文件：

- `features_extraction/extract_text.py`：解析 IEMOCAP transcript，并用 BERT 提取文本特征。
- `features_extraction/extract_features.py`：提取音频特征后合并文本特征。
- `data_utils.py`：包含旧的 segment-level 数据集，以及新的 `TextAudioUtteranceDataset`。
- `models/ser_text_audio_model.py`：新增 TAU-CA-MSER，包含音频 segment encoder、attention pooling、文本 encoder、CLIP loss、不确定性融合。
- `train_ser.py`：`--use_text_model` 分支训练新的 utterance-level 多模态模型。
- `crossval_SER.py`：留一说话人交叉验证入口。

从设计方向看，当前新增代码已经包含了正确的基本模块：

- 用 utterance 作为文本-音频对齐单位，而不是把同一句文本粗暴复制到所有 segment 后直接对齐。
- 先对音频 segment 编码，再用 mask attention pooling 得到 utterance-level 音频表示。
- 使用对称 InfoNCE / CLIP loss 做文本-音频表示对齐。
- 为音频和文本分别建 Gaussian head，再根据方差进行融合。
- 保留 audio/text/fusion/segment 多个分类头，方便辅助监督和消融。

这些方向是合理的。但当前实现里有一些会影响实验可信度和模型效果的问题，需要优先修正。

## 3. 当前实现中的关键问题

### 3.1 交叉验证入口参数传递错误

`crossval_SER.py` 构造了 `argv_list`，但实际调用时使用的是当前脚本的 `sys.argv[1:]`：

```python
train_ser.sys.argv = argv_list
stat = train_ser.main(parse_arguments(sys.argv[1:]))
```

这会导致 `python crossval_SER.py` 时没有把 `features_file` 等参数传给 `train_ser`。应改为：

```python
stat = train_ser.main(parse_arguments(argv_list[1:]))
```

这是最先要修的运行级问题。

### 3.2 文本 transcript 路径解析错误

当前 `extract_text.py` 中：

```python
parts = wav_path.split(os.sep)
session_name = parts[-5]
conversation_folder = parts[-3]
speaker_letter = parts[-1][7]
```

对于典型 IEMOCAP wav 路径：

```text
.../Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav
```

`parts[-3]` 是 `wav`，不是 `Ses01F_impro01`；`parts[-1][7]` 也不是稳定的说话人 `F/M`。这会导致 transcript 文件路径错误，文本为空，BERT 提取的是空字符串 embedding。文本模态会表面存在，实际没有有效语义。

推荐改成从 wav 文件名解析：

```python
utt_id = os.path.splitext(os.path.basename(wav_path))[0]
conversation_folder = "_".join(utt_id.split("_")[:2])
speaker_letter = utt_id.split("_")[-1][0]
session_idx = utt_id[4:5]
session_name = f"Session{session_idx}"
```

然后 transcript 路径为：

```python
transcript_path = os.path.join(
    database_dir,
    session_name,
    "sentences",
    "wav",
    conversation_folder,
)
```

注意：IEMOCAP 的 transcriptions 实际常见路径是：

```text
SessionX/dialog/transcriptions/<conversation>.txt
```

或在一些整理版本中放在：

```text
SessionX/sentences/<conversation>/transcriptions/<conversation>_<F/M>.txt
```

这里必须以本地数据集目录为准写一个鲁棒查找函数，按多个候选路径尝试，并在找不到时打印 warning，而不是静默返回空文本。

### 3.3 TAU 数据归一化不能按 split 单独 fit

当前 `_build_utterance_dataset(features_data, speaker_ids)` 内部会自己 fit `MinMaxScaler`。训练、验证、测试分别调用该函数时，val/test 会使用自己的分布归一化：

```python
train_dataset = _build_utterance_dataset(features_data, train_speakers)
val_dataset = _build_utterance_dataset(features_data, [val_id])
test_dataset = _build_utterance_dataset(features_data, [test_id])
```

这会让验证/测试预处理依赖各自 split 的统计量，实验口径不干净，也会让 train 和 eval 的输入分布不一致。旧的 `SERDataset` 是更合理的：只在训练集 fit scaler，再 transform val/test。

推荐改成：

1. 先 merge train speakers，fit scaler。
2. 用同一个 scaler transform train/val/test。
3. 把 scaler 对象或每个 channel 的 scaler 保存下来，供所有 split 使用。

### 3.4 验证和测试不应该随机采样 segment

`TextAudioUtteranceDataset(max_seg_per_utt=8)` 会在 `__getitem__` 中随机抽 segment：

```python
indices = np.random.choice(K, self.max_seg_per_utt, replace=False)
```

当前 train/val/test 都用了 `max_seg_per_utt=8`。这意味着验证集和测试集每次前向可能看到不同 segment，指标不可重复，也不是完整 utterance 评估。

推荐：

- 训练集：可以随机采样，控制显存，也有数据增强效果。
- 验证/测试集：必须使用全部 segment，或者使用固定 deterministic 策略。

接口建议：

```python
TextAudioUtteranceDataset(..., max_seg_per_utt=8, random_sample=True)   # train
TextAudioUtteranceDataset(..., max_seg_per_utt=None, random_sample=False) # val/test
```

### 3.5 跨模态对比学习存在 false negative 风险

当前 CLIP loss 默认把 batch 内非同一 utterance 的文本-音频都当负样本。语音情感识别里，同一 batch 中常常有多个相同情感类别的 utterance，它们在语义和情感上可能相近。直接当负样本会出现 false negative：

```text
audio(angry utterance A) vs text(angry utterance B)
```

它们不是同一句话，但可能都是愤怒表达。强行推远会和情感分类目标冲突。

可选解决方案：

1. 基础版先保留 CLIP loss，用较小权重 `lambda_clip=0.05~0.1`。
2. 进阶版使用 label-aware contrastive loss：同类样本不作为强负样本，或同类样本作为额外正样本。
3. 使用 supervised contrastive 形式，让同类跨模态样本成为正样本集合。

推荐先做基础 CLIP，跑通后再加入 label-aware 版本做消融。

### 3.6 不确定性融合目前缺少足够约束

当前模型通过 `GaussianHead` 得到 `mu` 和 `var`，再用 `softmax(-uncertainty)` 得到音频/文本权重。这个思路成立，但要注意：如果只用普通 CE loss，方差未必能学成真实不确定性，可能退化成任意缩放的 gating signal。

当前代码还有一个实现问题：`lambda_kl` 参数在训练脚本里解析了，但没有传给 `TextAudioSERModel`；模型内部使用默认 `kl_weight=1e-5`。

推荐做法：

- `GaussianHead` 返回 `mu` 和 `logvar` 或 `var`。
- KL 正则返回 raw KL，训练脚本统一乘 `lambda_kl`。
- 加入 modality dropout，让模型学会在某个模态缺失/低质量时依赖另一个模态。
- 监控 `weight_a`、`weight_t` 的分布，确认不是长期固定在 0.5 或某一边。

更直接的 precision fusion 公式：

```text
precision_a = 1 / (var_a + eps)
precision_t = 1 / (var_t + eps)
mu_f = (precision_a * mu_a + precision_t * mu_t) / (precision_a + precision_t)
var_f = 1 / (precision_a + precision_t)
```

这比只用 `softmax(-mean(var))` 更贴近“不确定性越低，权重越高”的概率解释。

### 3.7 modality dropout 应该按样本而不是按 batch

当前训练中：

```python
drop_a = random.random() < p_drop_audio
drop_t = random.random() < p_drop_text
```

这会让整个 batch 同时丢音频或同时丢文本。更推荐做成 batch 内每个样本独立 dropout mask：

```python
audio_keep = torch.rand(B, 1, device=device) > p_drop_audio
text_keep = torch.rand(B, 1, device=device) > p_drop_text
h_a = h_a * audio_keep
h_t = h_t * text_keep
```

同时要避免音频和文本同时被 drop，可以在 mask 后做一次修正。

### 3.8 旧多模态模型没有真正做文本融合

`models/ser_model.py` 中的 `Ser_Model_MultiModal` 计算了 text embedding 和 contrastive loss，但最终 `output_att` 仍然只来自音频分支。也就是说旧 `--multimodal` 分支本质上是“音频分类 + 文本对比辅助”，不是文本-音频融合分类。

真正符合你设计目标的是 `models/ser_text_audio_model.py` 里的 `TextAudioSERModel`。后续建议以这个新模型为主线，不再扩展旧 `Ser_Model_MultiModal`。

## 4. 推荐实现路线

### 阶段 0：稳定音频 baseline

目的：确认原始 CA-MSER 在当前环境和数据上能复现合理结果。

需要做：

- 修复硬编码路径，改成 CLI 参数。
- 固定随机种子。
- 保证 train/val/test speaker 划分正确。
- 输出每 fold 的 WA、UA、loss、best epoch。
- 保存一份 audio-only baseline 结果。

如果 audio-only 都不稳定，后续多模态提升很难判断。

### 阶段 1：修好文本特征管线

目的：保证每个 utterance 都有正确 transcript 和文本 embedding。

建议实现：

```python
def get_transcript_candidates(database_dir, wav_path):
    utt_id = os.path.splitext(os.path.basename(wav_path))[0]
    parts = utt_id.split("_")
    conversation = "_".join(parts[:2])
    speaker = parts[-1][0]
    session = f"Session{utt_id[4]}"

    return [
        os.path.join(database_dir, session, "dialog", "transcriptions", f"{conversation}.txt"),
        os.path.join(database_dir, session, "sentences", conversation, "transcriptions", f"{conversation}_{speaker}.txt"),
        os.path.join(database_dir, session, "sentences", "wav", conversation, "transcriptions", f"{conversation}_{speaker}.txt"),
    ]
```

然后：

- 优先从候选路径中找到存在的 transcript 文件。
- 支持不同 transcript 格式的解析。
- 对每个 speaker 统计空文本比例。
- 如果空文本比例超过阈值，例如 5%，直接报错或显式 warning。
- 保存 `utt_text`、`text_features`、`utter_label`，并 assert：

```python
assert len(utt_text) == len(utter_label) == text_features.shape[0] == len(seg_num)
```

### 阶段 2：重构 TAU 数据构建

目的：让 utterance-level 数据集严格按 split 处理，同时支持训练随机采样和测试完整评估。

推荐拆分函数：

```python
def merge_speakers(features_data, speaker_ids):
    ...

def fit_spec_scaler(train_data):
    ...

def transform_spec_with_scaler(data, scaler):
    ...

def build_tau_datasets(features_data, train_speakers, val_id, test_id):
    train_data = merge_speakers(features_data, train_speakers)
    val_data = merge_speakers(features_data, [val_id])
    test_data = merge_speakers(features_data, [test_id])

    scaler = fit_spec_scaler(train_data)
    train_data = transform_spec_with_scaler(train_data, scaler)
    val_data = transform_spec_with_scaler(val_data, scaler)
    test_data = transform_spec_with_scaler(test_data, scaler)

    train_ds = TextAudioUtteranceDataset(train_data, max_seg_per_utt=8, random_sample=True)
    val_ds = TextAudioUtteranceDataset(val_data, max_seg_per_utt=None, random_sample=False)
    test_ds = TextAudioUtteranceDataset(test_data, max_seg_per_utt=None, random_sample=False)
    return train_ds, val_ds, test_ds
```

注意：

- train 可以随机采样 segment。
- val/test 不随机。
- spec normalization 只 fit train。
- text feature 不应该被 normalization 的音频逻辑影响。
- `seg_num` 的总和必须等于 `seg_spec/seg_mfcc/seg_audio` 的 segment 数。

### 阶段 3：实现可靠的音频 utterance encoder

当前 `AudioSegmentEncoder` 思路可保留：

```text
seg_spec -> AlexNet -> audio_spec_p
seg_mfcc -> BiLSTM -> audio_mfcc_p
seg_audio -> Wav2Vec2 -> audio_wav_p
concat -> h_seg
```

建议调整：

1. Wav2Vec2 是否冻结做成参数：

```python
if freeze_wav2vec2:
    for p in self.wav2vec2_model.parameters():
        p.requires_grad = False
```

2. co-attention 权重建议使用 softmax：

当前：

```python
att_p = F.relu(self.post_spec_mfcc_att_layer(att_d))
```

建议：

```python
att_logits = self.post_spec_mfcc_att_layer(att_d)
att_weights = F.softmax(att_logits, dim=-1).unsqueeze(1)
```

这样 `att_weights` 更像真正的时间注意力分布。

3. 不要在模型里写死 `.cuda()`，统一使用输入 tensor 所在 device。

### 阶段 4：文本 encoder 设计

推荐先使用预提取 BERT `[CLS]` 特征：

```text
text_features: [B, 768]
TextEncoder: 768 -> 256 -> 128
```

优点：

- 训练成本低。
- 便于先验证跨模态设计。
- 避免每次训练都加载 BERT。

后续可选升级：

- 微调 BERT 后几层。
- 使用 RoBERTa 或 DeBERTa。
- 使用 transcript token-level pooling，而不是只用 `[CLS]`。

但第一版不建议把 BERT 一起端到端训练，变量太多，显存也更难控。

### 阶段 5：跨模态对比学习

基础版对比学习：

```python
z_a = normalize(W_a(h_a))
z_t = normalize(W_t(h_t))
sim = z_a @ z_t.T / temperature
labels = torch.arange(B, device=device)
loss_a2t = cross_entropy(sim, labels)
loss_t2a = cross_entropy(sim.T, labels)
loss_clip = 0.5 * (loss_a2t + loss_t2a)
```

总 loss 中加入：

```text
L = L_fusion
  + beta_audio * L_audio
  + beta_text * L_text
  + beta_seg * L_seg
  + lambda_clip * L_clip
  + lambda_kl * L_kl
```

建议默认权重：

```text
beta_audio = 0.2
beta_text = 0.2
beta_seg = 0.05 ~ 0.1
lambda_clip = 0.05 ~ 0.1
lambda_kl = 1e-5 ~ 1e-4
```

注意：

- batch size 太小会削弱 InfoNCE，因为负样本少。
- 如果 batch size 为 1，contrastive loss 应跳过。
- 若同类 false negative 明显，可以做 label-aware 版本。

label-aware 版本思路：

```text
same_label[i, j] = labels[i] == labels[j]
positive set = same utterance pair + same emotion cross-modal pairs
negative set = different emotion pairs
```

也可以更保守：只是不把 same-label 样本作为负样本，而不把它们加入正样本。

### 阶段 6：不确定性融合

推荐实现两个 Gaussian heads：

```python
mu_a, logvar_a = gaussian_audio(h_a)
mu_t, logvar_t = gaussian_text(h_t)
var_a = softplus(logvar_a) + eps
var_t = softplus(logvar_t) + eps
```

precision fusion：

```python
precision_a = 1.0 / (var_a + eps)
precision_t = 1.0 / (var_t + eps)
mu_f = (precision_a * mu_a + precision_t * mu_t) / (precision_a + precision_t)
```

分类：

```python
logits_fusion = classifier_fusion(mu_f)
logits_audio = classifier_audio(mu_a)
logits_text = classifier_text(mu_t)
```

KL 正则：

```python
kl_a = 0.5 * (var_a + mu_a.pow(2) - var_a.log() - 1).mean()
kl_t = 0.5 * (var_t + mu_t.pow(2) - var_t.log() - 1).mean()
kl_loss = kl_a + kl_t
```

训练脚本中统一：

```python
loss = ce_fusion \
     + beta_audio * ce_audio \
     + beta_text * ce_text \
     + beta_seg * ce_seg \
     + lambda_clip * clip_loss \
     + lambda_kl * kl_loss
```

不要在模型内部和训练脚本里重复乘 `lambda_kl`。

监控指标：

- `weight_a.mean()`、`weight_t.mean()`。
- 每类情感上的模态权重。
- 错误样本的不确定性是否更高。
- 文本为空或极短时，文本不确定性是否更高。
- 加噪音频时，音频不确定性是否更高。

如果这些现象完全不成立，说明 uncertainty 只是学成了普通 gating，不具备可解释性。

## 5. 推荐文件级改动清单

### `crossval_SER.py`

- 修复 `parse_arguments(argv_list[1:])`。
- 每个 fold 用独立 checkpoint 名称，例如：

```python
fold_label = f"{save_label}_rep{repeat}_val{v_id}_test{t_id}"
```

- 汇总时正确使用 `best_epoch = stat[1]`。
- 输出 CSV 或 JSON，便于后续做表。

### `features_extraction/extract_text.py`

- 修复 transcript 路径解析。
- 增加候选路径查找。
- 增加空文本比例统计。
- 对 `utt_id -> transcription` 做可检查日志。
- 保证 `utt_text` 顺序与 `speaker_files` 顺序严格一致。

### `features_extraction/features_util.py`

- 不要在每个 utterance segment 内重复创建 `Wav2Vec2Processor`。
- 确认所有 waveform 都是 16k。如果不是 16k，要 resample 或报错。
- 把 hard-coded Wav2Vec2 路径改成参数传入。

### `data_utils.py`

- 增加 split-aware TAU 数据构建。
- `TextAudioUtteranceDataset` 增加 `random_sample` 参数。
- val/test 使用所有 segment。
- 修复或暂时禁用旧 `oversampling`，因为当前实现会破坏多模态对齐。

### `models/ser_text_audio_model.py`

- 加入 `freeze_wav2vec2` 参数。
- attention 权重改成 softmax。
- 不确定性融合改成 precision fusion，或至少保留当前 softmax fusion 并做消融。
- `kl_loss` 返回 raw KL，不在模型内部乘权重。
- modality dropout 改成 per-sample mask。
- 输出 `weight_a/weight_t` 供日志统计。

### `train_ser.py`

- 使用新的 `build_tau_datasets`。
- 正确传入 `lambda_kl` 或在训练端乘权重。
- 计算并返回 test loss。
- 保存 best checkpoint 到明确目录。
- CPU 环境不要调用 `torch.cuda.get_device_name()`。
- 统一 `.to(device)`，不要让模型内部 `.cuda()`。

## 6. 训练与评估协议

推荐沿用 IEMOCAP leave-one-speaker-out：

```text
10 speakers: 1M, 1F, ..., 5M, 5F
test = speaker[i]
val = speaker[(i + 1) % 10]
train = remaining 8 speakers
```

每个 fold：

1. 只用 train speakers fit scaler。
2. 用 val speaker 选 best epoch。
3. best checkpoint 只在 test speaker 上评估一次。
4. 报告 WA 和 UA。
5. 最终报告 10 folds 平均 WA/UA。

指标：

- WA：weighted accuracy，即整体 accuracy。
- UA：unweighted accuracy，即每类 recall 的平均。

建议额外保存：

- confusion matrix。
- 每 fold best epoch。
- fusion/audio/text 三个 head 的 WA/UA。
- 平均模态权重。
- 空文本比例。

## 7. 消融实验设计

为了证明你的设计每一部分都有贡献，建议至少做这些实验：

| 实验 | 音频 | 文本 | 对比学习 | 不确定性融合 | 目的 |
| --- | --- | --- | --- | --- | --- |
| A0 Audio-only | yes | no | no | no | 原 CA-MSER baseline |
| A1 Text-only | no | yes | no | no | 文本模态单独能力 |
| A2 Late concat | yes | yes | no | no | 简单融合 baseline |
| A3 Audio+Text+CLIP | yes | yes | yes | no | 验证跨模态对齐作用 |
| A4 Audio+Text+Uncertainty | yes | yes | no | yes | 验证不确定性融合作用 |
| A5 Full model | yes | yes | yes | yes | 完整方案 |
| A6 Full model no modality dropout | yes | yes | yes | yes | 验证 dropout 作用 |
| A7 Label-aware contrastive | yes | yes | label-aware | yes | 验证 false negative 修正 |

论文或报告中可以这样组织贡献：

1. 文本模态补充语义信息。
2. 跨模态对比学习让音频和文本的情感语义空间对齐。
3. 不确定性融合提升在噪声、模态冲突或弱文本样本下的鲁棒性。

## 8. 建议的最终模型接口

推荐 `TextAudioSERModel.forward` 返回：

```python
{
    "M": logits_fusion,
    "A": logits_audio,
    "T": logits_text,
    "S": logits_segment,
    "z_a": z_a,
    "z_t": z_t,
    "mu_a": mu_a,
    "var_a": var_a,
    "mu_t": mu_t,
    "var_t": var_t,
    "weight_a": weight_a,
    "weight_t": weight_t,
    "clip_loss": clip_loss,
    "kl_loss": kl_loss,
}
```

训练端负责组合 loss：

```python
loss_f = ce(outputs["M"], labels)
loss_a = ce(outputs["A"], labels)
loss_t = ce(outputs["T"], labels)
loss_s = masked_segment_ce(outputs["S"], labels, seg_mask)
loss_clip = outputs["clip_loss"]
loss_kl = outputs["kl_loss"]

loss = loss_f \
     + beta_audio * loss_a \
     + beta_text * loss_t \
     + beta_seg * loss_s \
     + lambda_clip * loss_clip \
     + lambda_kl * loss_kl
```

## 9. 开发顺序建议

推荐按以下顺序推进，不要一次性把所有东西都改完：

1. 修 `crossval_SER.py`，保证训练入口能稳定跑。
2. 修 `extract_text.py`，确认文本不是空的。
3. 重构 TAU 数据构建，修 train-only scaler 和 val/test deterministic segment。
4. 跑一个最小 forward smoke test，检查 batch shape、loss、输出 key。
5. 跑单 fold 小 epoch，确认 loss 能下降。
6. 跑 audio-only 和 text-only baseline。
7. 加 CLIP loss，比较 A2 vs A3。
8. 加 uncertainty fusion，比较 A3 vs A5。
9. 加 label-aware contrastive 和 modality dropout 消融。

## 10. 最小验收标准

在认为完整方案可用前，至少满足：

- `crossval_SER.py` 可以无手动改代码跑完指定 fold。
- 每个 utterance 的 `text_features` 数量和 `seg_num` 数量一致。
- 空文本比例被打印并低于可接受阈值。
- train scaler 只在 train speakers 上 fit。
- val/test 不随机抽 segment。
- `lambda_kl`、`lambda_clip`、`beta_*` 参数真实生效。
- CPU/单 GPU 环境都不会因为 `.cuda()` 写死而崩。
- full model 至少和 late concat / audio-only baseline 做过公平比较。
- 日志中能看到 `weight_a`、`weight_t`，并能解释模型什么时候更依赖音频或文本。

## 11. 总结

你的设计思路是成立的：文本提供语义信息，音频提供韵律和声学情绪线索，跨模态对比学习用于对齐两者，不确定性融合用于处理不同样本中模态可靠性不同的问题。

当前代码最大的问题不是方向错，而是工程链路里有几处会让实验结论不可靠：文本解析可能全空、交叉验证入口参数没传对、TAU 数据归一化按 split 单独 fit、验证测试随机采样 segment、`lambda_kl` 没真正接入。先修这些，再做消融，才能证明新方法确实有效。
