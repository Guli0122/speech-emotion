# CA-MSER 项目实验方案与代码审查

> 审查日期：2026-07-17  
> 项目目录：`/data/yxf/CA-MSER`  
> 数据目录：`/data/yxf/IEMOCAP`  
> 当前主实验：`a5_full`，音频 CA-MSER + BERT 文本 + 跨模态对比学习 + 不确定性融合

## 1. 审查结论摘要

当前项目已经形成一条可以完整运行的多模态语音情感识别链路：

1. 从 IEMOCAP 读取 4 类情感数据。
2. 每句话提取频谱、MFCC、原始波形和 BERT 文本特征。
3. 将音频切成约 3 秒的 segment，按 segment 训练。
4. 使用 AlexNet、BiLSTM、Wav2Vec2 提取多层声学表示。
5. 使用预提取的 BERT `[CLS]` 表示作为文本模态。
6. 通过对比损失对齐音频和文本，并使用基于方差的精度加权融合。
7. 在验证/测试阶段聚合同一句话的所有 segment，计算 utterance 级 WA 和 UA。
8. 对 10 名说话人做两轮遍历，共输出 20 个 fold 的平均结果。

目前最好两次完整结果为：

| 实验 | 平均 Loss | 平均 WA | 平均 UA |
|---|---:|---:|---:|
| 有效文本 PKL，第 1 次 | 0.9474 | 76.50 | 77.34 |
| 有效文本 PKL，第 2 次 | 0.9987 | 76.28 | 77.40 |

这两次结果具有较好的重复性，但必须注意：当前 `val_id` 和 `test_id` 完全相同，最佳 epoch 是在最终被称为 test 的同一批说话人数据上选出的。因此，这些数字适合与仓库原始协议做对比，但不能当作严格独立测试集上的无偏性能。

## 2. 项目文件与真实调用链

### 2.1 主要文件

| 文件 | 作用 | 当前主实验是否使用 |
|---|---|---|
| `crossval_SER.py` | 配置参数、遍历 20 个 fold、汇总与记录结果 | 是 |
| `train_ser.py` | 参数解析、训练、验证、测试、早停 | 是 |
| `data_utils.py` | 数据划分、归一化、segment 数据集和 utterance 聚合 | 是 |
| `models/ser_model.py` | 原始音频模型、旧多模态模型、当前 A5Full 模型 | 是 |
| `models/ser_spec.py` | AlexNet 频谱分支 | 是 |
| `models/text_encoder.py` | BERT 特征投影网络 | 是 |
| `models/contrastive_module.py` | 投影头与对称 InfoNCE | 是 |
| `features_extraction/database.py` | IEMOCAP 文件和标签读取 | 生成 PKL 时使用 |
| `features_extraction/features_util.py` | 音频特征提取与切段 | 生成 PKL 时使用 |
| `features_extraction/extract_text.py` | 转录解析和 BERT 特征提取 | 生成/修复 PKL 时使用 |
| `repair_text_features.py` | 保留旧音频特征，仅重建并校验文本字段 | 修复 PKL 时使用 |
| `models/ser_text_audio_model.py` | 新的话语级 TAU-CA-MSER 原型 | 当前未使用 |

### 2.2 当前实际执行路径

```text
crossval_SER.py
  -> train_ser.main()
     -> 读取 PKL
     -> data_utils.SERDataset
        -> segment 级 TrainDataset
        -> segment 级 TestDataset + utterance 聚合
     -> train_ser.train()
        -> models.ser_model.Ser_Model_A5Full
        -> 每轮验证、早停、保存最佳权重
        -> 用最佳权重执行 TEST
  -> 汇总 20 个 fold
  -> experiment_results_record.md
```

`train_ser.py` 中虽然实现了 `train_tau_ca_mser()`，`data_utils.py` 也实现了 `TextAudioUtteranceDataset`，但 `main()` 第 80-84 行始终创建 `SERDataset` 并调用 `train()`。所以当前实验不是话语级 TAU 管线，而是“segment 级训练 + utterance 级聚合”的 A5Full 管线。

## 3. 数据集方案

### 3.1 IEMOCAP 设置

数据读取代码位于 `features_extraction/database.py` 和 `features_extraction/extract_features.py`。

- 共 5 个 Session、10 名说话人：`1M, 1F, ..., 5M, 5F`。
- 当前包含 improvised 和 scripted 对话。
- 使用 4 类情感：
  - `ang -> 0`
  - `sad -> 1`
  - `hap + exc -> 2`
  - `neu -> 3`
- 当前配置对应 5531 条 utterance。

从服务器原始目录重新索引得到的精确分布为：

| 类别 | 标签 | Utterance 数 |
|---|---:|---:|
| angry | 0 | 1103 |
| sad | 1 | 1084 |
| happy + excited | 2 | 1636 |
| neutral | 3 | 1708 |

说话人样本数为：`1M=557, 1F=528, 2M=542, 2F=481, 3M=629, 3F=522, 4M=503, 4F=528, 5M=651, 5F=590`。类别和说话人均不完全平衡，所以必须同时报告 WA 与 UA，不能只看总体准确率。

这里的结果只能与同样使用 5531 条、合并 happy/excited、包含 scripted 的工作直接比较。只用 improvised 的 4 类结果不能直接横向比较。

### 3.2 当前 PKL

当前训练文件：

```text
/data/yxf/IEMOCAP/IEMOCAP_multi345_regen200.pkl
```

每个说话人包含以下字段：

| 字段 | 典型形状 | 含义 |
|---|---|---|
| `seg_spec` | `[Nseg, 1, 200, 300]` | log spectrogram segment |
| `seg_mfcc` | `[Nseg, 300, 40]` | 40 维 MFCC segment |
| `seg_audio` | `[Nseg, 48000]` | 3 秒原始波形 |
| `seg_label` | `[Nseg]` | segment 标签 |
| `utter_label` | `[Nutt]` | utterance 标签 |
| `seg_num` | `[Nutt]` | 每句话的 segment 数 |
| `utt_text` | 长度 `Nutt` | 原始转录文本 |
| `text_features` | `[Nutt, 768]` | BERT `[CLS]` 特征 |

此前检查该文件得到：5531 条文本、空文本为 0、`text_features` 形状和标签一致，文本向量不再是常量。旧文件 `IEMOCAP_multi345200.pkl` 的转录字段为空且文本向量基本恒定，不适合多模态实验。

需要特别区分两种 PKL 生成方式：

- `extract_features.py`：从原始 wav 完整重建音频和文本特征。
- `repair_text_features.py`：加载已有 PKL，校验标签顺序后只替换 `utt_text` 和 `text_features`，不会重提取音频。

因此，如果 `regen200.pkl` 是由修复脚本产生，它证明文本已正确重建，但音频特征仍继承自旧 PKL。若要排除旧音频特征本身的问题，应从 `/data/yxf/IEMOCAP` 完整重新执行 `extract_features.py`，生成一个独立命名的新文件并做字段校验。

## 4. 特征提取方案

### 4.1 音频预处理

每条 wav 先按原采样率读取，再应用 pre-emphasis。IEMOCAP 通常为 16 kHz，当前 segment 长度由 300 帧和每帧 10 ms 得到，约为 3 秒。

### 4.2 三路声学特征

1. **Log spectrogram**
   - Hamming 窗。
   - 窗长 40 ms，步长 10 ms。
   - `n_fft=800`。
   - 取最低 200 个频率 bin。
   - 转为 dB，得到 `[1, 200, T]`。

2. **MFCC**
   - 40 维 MFCC。
   - hop length 为 160 个采样点，在 16 kHz 下为 10 ms。
   - 每个 segment 固定为 `[300, 40]`。

3. **Raw waveform / Wav2Vec2 输入**
   - 每个 segment 为 48000 个采样点。
   - 通过本地 `wav2vec2-base-960h` processor 标准化后写入 PKL。

### 4.3 切段

- 每个 segment 300 帧，约 3 秒。
- 长句按不重叠的连续窗口切分。
- 最后不足 300 帧的 segment 补零。
- 同一句话的所有 segment 继承相同情感标签。
- utterance 级 BERT 特征在训练前按 `seg_num` 复制到每个 segment。

## 5. 当前 A5Full 模型

### 5.1 音频分支

音频分支尽量保留原始 CA-MSER 结构。

#### 频谱分支

```text
log spectrogram
  -> train-only MinMaxScaler
  -> 灰度复制成 3 通道
  -> Resize(256) + ImageNet Normalize
  -> ImageNet 预训练 AlexNet features
  -> flatten 9216
  -> Linear 9216 -> 128 + ReLU
```

#### MFCC 分支

```text
MFCC [300, 40]
  -> 每个时间步 L2 normalize
  -> 2 层双向 LSTM，单方向 hidden=256
  -> [300, 512]
  -> flatten 153600
  -> Linear 153600 -> 128 + ReLU
```

#### Wav2Vec2 分支及声学协同注意力

```text
concat(spec_128, mfcc_128)
  -> Linear 256 -> 149
  -> ReLU 时间权重（当前未使用 softmax）

raw waveform [48000]
  -> Wav2Vec2 -> [约 149, 768]
  -> 使用上述时间权重加权
  -> 768 -> 128
```

三路 128 维特征拼接为 384 维，再经 `384 -> 128 -> 128 -> 4` 得到音频 logits `A` 和音频表示 `h_a`。

### 5.2 文本分支

文本不是在训练时微调 BERT，而是读取 PKL 中预提取的 768 维 `[CLS]`：

```text
BERT CLS 768
  -> Linear 768 -> 256
  -> ReLU + Dropout(0.1)
  -> Linear 256 -> 128
  -> text logits T
```

因此，`crossval_SER.py` 里的 `text_model_name` 和 `text_version` 在当前训练路径中不会改变文本编码器；真正决定文本内容的是生成 PKL 时使用的 BERT。

### 5.3 跨模态对比学习

音频和文本 128 维表示分别经过投影头并 L2 归一化，使用温度 `tau=0.07` 的对称 InfoNCE：

```text
L_clip = 0.5 * (L_audio_to_text + L_text_to_audio)
```

一个 batch 中来自同一 utterance 的多个 segment 会通过 `seg_utt_id` 被视为多个正样本，避免同一句话的重复文本互相成为负样本。当前 `label_aware_contrastive=False`，所以不同 utterance 即使情感标签相同，仍会互相作为负样本。

### 5.4 不确定性融合

音频和文本表示分别预测对角高斯分布：

```text
(mu_a, var_a) = GaussianHead(h_a)
(mu_t, var_t) = GaussianHead(h_t)
precision = 1 / variance
w_a = precision_a / (precision_a + precision_t)
w_t = precision_t / (precision_a + precision_t)
mu_f = w_a * mu_a + w_t * mu_t
```

融合分类器输出 `fusion_delta`。当前最终 logits 不是完全替换音频结果，而是保守残差：

```text
M = A + 0.2 * fusion_delta
```

融合分类器最后一层以全零初始化，所以训练开始时 `M=A`，之后逐步学习文本修正量。这是当前结果比早期激进融合更稳定的重要原因。

## 6. 损失函数与优化

当前 A5Full 的总损失为：

```text
L = CE(M, y)
  + 0.001 * L_clip
  + 0.2   * CE(A, y)
  + 0.02  * CE(T, y)
  + 1e-6  * L_KL
```

其中：

- `M`：融合 logits。
- `A`：音频分支 logits。
- `T`：文本分支 logits。
- `L_KL`：音频和文本两个高斯分布相对标准正态的 KL 正则。

当前 `beta_seg=0.05` 不参与这条训练路径；它只在未被 `main()` 调用的 `train_tau_ca_mser()` 中使用。类似地，`p_drop_audio`、`p_drop_text`、`max_seg_per_utt` 在当前 A5Full 路径也不生效。

优化设置：

- Optimizer：AdamW，未显式指定时使用 PyTorch 默认 `weight_decay=0.01`。
- 基础网络学习率：`1e-5`。
- 新增文本、投影、高斯和融合头：`1e-4`，即 10 倍学习率。
- Batch size：64。
- Wav2Vec2：当前不冻结，全量微调。
- 类别权重：`none`。
- 无学习率调度器。
- 无梯度裁剪。
- 最大 100 epoch。
- A5Full 最少训练 20 epoch，连续 20 个 epoch 未刷新最佳结果后早停。
- 最佳模型判据：`Val WA + Val UA` 最大。

当前服务器实际环境为 PyTorch 2.4.1、CUDA 11.8、RTX 4090，模型可训练参数约 1.75 亿。README 记录的参考环境是 PyTorch 1.8/CUDA 11.1/V100，因此复现实验时必须记录实际版本，不能只引用 README。

## 7. 交叉验证方案

### 7.1 当前实现

`crossval_SER.py` 中：

```text
val_id  = [1M,1F,2M,2F,3M,3F,4M,4F,5M,5F]
test_id = [1M,1F,2M,2F,3M,3F,4M,4F,5M,5F]
repeat_kfold = 2
```

每个 fold 留出一个说话人，其余 9 人用于训练。两轮随机种子分别为 111 和 211，所以总共：

```text
10 个说话人 x 2 个随机种子 = 20 个 fold
```

### 7.2 关键问题：验证集和测试集相同

在每个 fold 中 `val_speaker_id == test_speaker_id`。`SERDataset` 为 validation 和 test 分别创建对象，但它们引用的是同一个说话人的同一组 segment 和标签。

训练过程每个 epoch 都在这组数据上计算 WA/UA，并用 `WA+UA` 选择最佳 checkpoint；最后又在同一组数据上输出 TEST。也就是说：

- 该说话人的标签没有参与梯度更新。
- 但该说话人的结果参与了 epoch 选择。
- 最终 TEST 不是独立于模型选择的测试集。

这与仓库原始代码协议保持一致，适合做“同协议复现”，但报告时建议写成 `legacy held-out-speaker protocol`，不要宣称为严格独立测试。

## 8. 评估与结果汇总

### 8.1 Segment 到 utterance 的聚合

模型先对每个 segment 输出 `log_softmax`。对一句话的所有 segment 逐类取平均，再做 `argmax`：

```text
utt_score[c] = mean_i(log p_i[c])
prediction = argmax_c(utt_score[c])
```

这在数学上对应概率的几何平均，而不是代码注释中容易理解成的普通概率平均。后续应显式比较：

1. 平均 log probability（当前）。
2. 平均 probability。
3. log-sum-exp。
4. 学习式 attention pooling。

### 8.2 指标

- **WA**：所有 utterance 的总体准确率，即 weighted accuracy。
- **UA**：4 个类别 recall 的宏平均，即 unweighted accuracy。
- **Loss**：当前是 segment 级未加权交叉熵的 batch 平均，不是 utterance 级 loss。
- 每个 fold 还会输出 confusion matrix，以及融合、音频、文本三个 head 的 WA/UA 诊断。

20 个 fold 最终简单平均 BestEpoch、Loss、WA、UA，但当前没有输出标准差、置信区间和按说话人的统计。

## 9. 已完成实验结果

| 时间/方案 | 关键设置 | Loss | WA | UA | 解释 |
|---|---|---:|---:|---:|---|
| 2026-07-08 原始结果 | 旧方案 | 1.3510 | 71.87 | 73.24 | 初始基线 |
| 2026-07-09 激进改动 | inverse-sqrt、label-aware、softmax attention | 1.3972 | 67.12 | 67.81 | 多项同时改变，明显退化 |
| 2026-07-09 稳定基线 | 无类别权重、普通对比、ReLU attention | 1.2804 | 72.22 | 73.48 | 旧文本异常时保护分支生效 |
| 2026-07-15 有效文本，第 1 次 | 新文本、`delta=0.2` | 0.9474 | 76.50 | 77.34 | 当前最好 WA |
| 2026-07-15 有效文本，第 2 次 | 同配置复跑 | 0.9987 | 76.28 | 77.40 | 当前最好 UA |

两次有效文本复跑的 WA 仅差 0.22，UA 仅差 0.06，说明在当前协议下结果比较稳定。有效文本相对 72.22/73.48 基线提升约 `+4.2 WA / +3.9 UA`，但由于实验协议存在上述模型选择偏差，这个提升仍需要在独立测试协议上验证。

## 10. 代码审查发现

### P0：验证/测试同源，最终指标偏乐观

这是实验结论可信度最高优先级的问题。当前最佳 epoch 直接根据最终 test 说话人的 WA+UA 选择。建议保留现协议用于复现，同时增加独立验证协议作为主结果。

### P0：三路音频的补零方向不一致

`features_util.py` 中：

- spectrogram 和 MFCC 在尾部补零，即有效信号靠前。
- raw waveform 在头部补零，即有效信号靠后。

对于短句和最后一个不足 3 秒的 segment，三种模态的时间位置不一致，但模型又用 spec+MFCC 生成 Wav2Vec2 的时间注意力。这个错位可能直接削弱协同注意力。建议统一为尾部补零，并从原始 wav 完整重建 PKL 后重新跑音频基线。

### P1：不确定性权重没有表现出可靠性校准

当前日志常见 `W_a` 约 0.06、`W_t` 约 0.94，但同一验证集上文本 head 往往只有约 60%-66%，音频 head 常高于文本。这说明较小方差目前不等价于较高分类可靠性。`fusion_delta_scale=0.2` 限制了它对最终结果的破坏，但不能证明不确定性估计本身有效。

建议增加：

- 每个 fold 的 `W_a/W_t` 均值、标准差和分类别统计。
- 模态方差与预测正确率、置信度、熵之间的相关性。
- 去掉 uncertainty，仅用 concat/gate 的对照实验。
- 显式的 variance calibration 或 modality reliability 监督。

### P1：多个参数在当前主路径中不生效

当前 A5Full 不使用：

- `beta_seg`
- `p_drop_audio`
- `p_drop_text`
- `max_seg_per_utt`
- `text_model_name`
- `text_version`
- `contrastive_weight`

其中前四项属于备用的 utterance 级 TAU 管线；`text_model_name` 只应在生成 PKL 时决定 BERT。实验记录若列出这些参数，必须说明是否真正进入计算图。

### P1：当前训练缺少大模型常用稳定措施

- Wav2Vec2 约 9500 万参数与其它基础层统一使用 `1e-5`。
- 无 warmup 和学习率 scheduler。
- 无梯度裁剪。
- 全部 Wav2Vec2 层一开始就解冻。

更稳妥的方案是：Wav2Vec2 使用 `1e-6~5e-6`，其余音频层 `1e-5`，新 head `1e-4`；前若干 epoch 冻结 Wav2Vec2，再逐层解冻；加入 5%-10% warmup、cosine decay 和 `clip_grad_norm_=1.0`。

### P1：segment 聚合策略未经消融

当前采用平均 log probability，长 utterance 的 segment 数更多，但最终仍只形成一个 utterance 预测。它没有显式学习哪些片段更重要，也可能因某个极低概率片段受到过强惩罚。建议至少与平均 probability 和 attention pooling 对比。

### P2：oversampling 代码当前不可安全启用

`SERDataset` 的 oversampling 分支把 segment 数量的频谱数组与 utterance 数量的 `train_labels` 一起传入，并且只重采样频谱，不同步重采样 MFCC、waveform、text 和 segment 标签。当前 `oversampling=False`，所以未影响现有结果；在修复前不要打开。

### P2：结果记录不足以完全复现

当前记录有 fold 结果和部分超参数，但还缺少：代码 commit/hash、完整命令、PKL hash、运行环境、每折说话人、随机种子、每类 recall、标准差。中断实验也只保留日志，不会自动形成结构化的 partial result。

## 11. 推荐的正式实验方案

建议同时维护两条协议。

### 协议 A：Legacy 对比协议

目的：与原始 CA-MSER 仓库和现有 76.5/77.4 结果保持可比。

- 保持 `val_id == test_id`。
- 明确标记为 `legacy held-out-speaker`。
- 只用于代码复现和历史消融，不作为严格泛化结果。

### 协议 B：独立验证/测试协议

推荐优先采用 5-fold leave-one-session-out：

```text
外层 test：1 个完整 Session（2 名从未见过的演员）
内层 val：从其余 4 个 Session 固定轮换 1 个 Session
train：剩余 3 个 Session
```

优点：

- test 完全不参与模型选择。
- 同一 Session 的男女演员不会分别落入 train/test，避免会话背景泄漏。
- 与 IEMOCAP 常见 session-independent 评估更接近。

如果训练样本不足，可以采用 10-fold speaker-independent 方案：test 为第 `i` 个说话人，val 为第 `i+1` 个说话人，其余 8 人训练。无论选择哪一种，都应固定 split 文件，禁止根据 test 表现调整超参数。

## 12. 推荐消融矩阵

所有实验必须固定同一 PKL、split、种子和训练预算，每次只改变一个因素。

| 编号 | 模型 | 目的 |
|---|---|---|
| A0 | 原始 audio-only CA-MSER | 声学基线 |
| A1 | text-only | 判断文本上限和数据质量 |
| A2 | audio + text residual fusion | 验证文本融合本身 |
| A3 | A2 + InfoNCE | 验证跨模态对齐贡献 |
| A4 | A2 + uncertainty fusion | 单独验证不确定性融合 |
| A5 | residual + InfoNCE + uncertainty | 完整模型 |
| A6 | A5 + utterance attention pooling | 验证话语级建模 |

每个模型至少报告：

- 5/10 folds 的 WA、UA、macro-F1、每类 recall。
- mean、standard deviation、95% bootstrap confidence interval。
- confusion matrix。
- 2-3 个随机种子的结果。
- audio/text/fusion 三个 head 的结果。
- 参数量、训练时间和显存。

## 13. 建议的调参顺序

不要再一次同时打开类别权重、label-aware contrastive 和 softmax attention。建议按以下顺序：

1. 修复 raw waveform 补零方向，完整重建 PKL，先复跑 A0。
2. 建立独立验证/测试 split，冻结为 JSON/CSV 文件。
3. 在验证集比较 segment 聚合：mean-log、mean-prob、attention pooling。
4. 固定最佳音频基线，再加入文本 residual fusion。
5. 搜索 `fusion_delta_scale`：`0.05, 0.1, 0.2, 0.4`。
6. 搜索 `beta_text`：`0, 0.01, 0.02, 0.05`。
7. 搜索 `lambda_clip`：`0, 1e-4, 5e-4, 1e-3`。
8. 最后加入 uncertainty，比较 `lambda_kl`：`0, 1e-6, 1e-5, 1e-4`。
9. 类别权重只在独立验证集确认 UA 提升且 WA 不明显下降后使用。

调参应采用逐阶段小网格，而不是所有参数的笛卡尔积。所有选择仅看 validation，test 在最终配置锁定后只运行一次。

## 14. 下一版代码建议

优先级从高到低：

1. 增加独立 split 配置，禁止 `val_id == test_id` 时把输出命名为独立 TEST。
2. 统一 spec、MFCC、waveform 的补零方向并完整重建音频 PKL。
3. 将 active pipeline 与 TAU prototype 明确分目录或使用显式 `pipeline_mode`。
4. 对未生效参数启动时打印 `[UNUSED]`，防止误判消融结果。
5. 增加 Wav2Vec2/backbone/head 三组学习率、warmup、scheduler 和梯度裁剪。
6. 保存每 fold 的结构化 JSON，包括配置、hash、最佳 epoch、分支指标和混淆矩阵。
7. 输出 mean/std/CI，而不是只有 20 fold 算术平均。
8. 增加 PKL audit 脚本，启动训练前检查文本为空、常量向量、字段长度、NaN/Inf 和 segment 对齐。

## 15. 当前结论

当前 WA 最高 76.50、UA 最高 77.40。提升主要来自两件事：有效的真实转录 BERT 特征，以及将融合改为以音频为起点的 `0.2` 残差修正。结果在两次完整复跑之间很稳定，说明改动不是单次随机波动。

不过，目前还不能把提升完全归因于“对比学习 + 不确定性融合”，因为尚缺少严格的 A0-A5 单因素消融；也不能把 76.5/77.4 当成完全独立测试性能，因为 validation 和 test 使用同一说话人数据。

最值得先做的不是继续盲目调损失权重，而是：修复音频补零对齐、完整重建 PKL、建立独立验证协议、复跑 audio-only 基线，然后按 A1-A5 顺序逐项加入文本、对比学习和 uncertainty。这样下一轮提升才既有数值，也有可信的实验结论。
