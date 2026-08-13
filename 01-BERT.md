# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding —— 论文阅读笔记

## 1. 论文信息

**论文**：Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.*  
**Venue**：NAACL-HLT 2019，pp. 4171–4186。  
**文献编号**：arXiv:1810.04805。  
BERT 将 NLP 的主要建模单位从任务专用网络转向“预训练表示 + 轻量任务接口”。深层双向预训练构成论文最稳固的贡献；NSP 的有效性则受到句段构造、序列长度和训练预算等条件的制约。

## 2. 研究动机

论文把此前的预训练迁移分为两条路线。feature-based 方法以 ELMo 为代表：在无标注语料上训练表示，再把表示作为固定或可学习特征交给任务模型。它的优点是灵活，问题是下游仍需设计较重的任务网络。fine-tuning 方法则以 GPT-1 为代表：预训练与下游共享 Transformer，任务只增加小输出层，但自回归注意力只能使用左侧上下文。

这里存在一个结构性矛盾。语言理解任务常要求当前位置同时依赖左右证据，例如抽取式问答中的答案 token 必须同时受问题和完整段落制约；而标准 left-to-right LM 为保持生成概率分解，无法在同一层看到右侧 token。ELMo 虽把两个方向拼接，但左右信息直到顶层才相遇，不能形成“每一层都双向”的表征。BERT 的问题意识因此很明确：能否在不牺牲 Transformer 深度交互的前提下，预训练一个真正双向的编码器，并让它以几乎相同的结构服务句级、token 级和 span 级任务。

## 3. 模型结构与预训练目标

![BERT 方法机制图](assets/bert_mechanism.png)

**图 1　BERT 的预训练信号与下游接口（据论文第 3 节及后续结果整理绘制）。** 橙色部分是预训练监督；灰色部分说明同一编码器在微调时只需增加不同输出头。图末的判断结合了 RoBERTa 对 NSP 的后续检验。

### 3.1 模型与输入

BERT 使用 Transformer encoder，允许任一位置关注序列内全部位置。论文给出两种主配置：

| 配置 | 层数 (L) | 隐藏维 (H) | 注意力头 (A) | 参数量 |
|---|---:|---:|---:|---:|
| BERT_BASE | 12 | 768 | 12 | 110M |
| BERT_LARGE | 24 | 1024 | 16 | 340M |

输入向量是 token embedding、segment embedding 与 position embedding 之和。`[CLS]` 放在序列首部，其最终向量 (C) 用于句级判断；`[SEP]` 分隔句子；segment A/B embedding 标示 token 属于哪一段。值得注意的是，这些特殊符号在**预训练阶段**已经出现，而 GPT-1 在微调时才引入部分任务符号。这减少了预训练与微调的接口错位。

### 3.2 Masked Language Model（MLM）

训练器随机选择 15% 的 WordPiece 位置作为预测目标。被选位置中：80% 替换为 `[MASK]`，10% 换成随机词，10% 保持原词；损失只在这 15% 的位置计算。若原序列为 (x)，掩码位置集合为 (M)，可把目标写成

\[
\mathcal L_{\mathrm{MLM}}=-\sum_{i\in M}\log p(x_i\mid x_{\setminus M}).
\]

80/10/10 设计不是随意的：全部使用 `[MASK]` 会加剧预训练—微调不一致；保留和随机替换迫使模型对所有输入位置维护有用表示。附录 Table 8 显示，多种比例在 MNLI 微调上差异很小（约 83.6–84.4），但对 feature-based NER 的影响更明显；因此它更像稳健的工程折中，而不是决定 BERT 成败的理论核心。

MLM 的代价也很具体：每个 batch 只有 15% token 提供直接预测损失。附录明确指出其收敛略慢于 left-to-right LM，论文用更大 batch 和更长训练弥补。这个低“预测密度”后来成为 ELECTRA 等工作的切入点。

### 3.3 Next Sentence Prediction（NSP）

输入由句段 A 与 B 构成；50% 的 B 是原文中紧随 A 的片段，50% 从语料随机抽取。模型用 (C) 预测 `IsNext/NotNext`。作者希望借此学习问答和自然语言推断所需的句间关系。问题在于，随机负例往往同时改变主题，任务可能被简化为“主题是否一致”，并未真正学习细致的篇章连贯性。BERT 自身 Table 5 的确显示移除 NSP 会使 QNLI、MNLI、SQuAD 下降，但 RoBERTa 后来证明，这一结果与句段构造、序列长度和训练预算耦合，不能独立解释为“NSP 必须存在”。

### 3.4 数据与训练

预训练语料为 BooksCorpus（约 8 亿词）和英语 Wikipedia（约 25 亿词），强调使用文档级连续文本。训练 batch 为 256 个序列，共 100 万步，约相当于在 33 亿词语料上 40 epoch；Adam 学习率峰值 (10^{-4})，前 10,000 步 warm-up 后线性衰减。为降低自注意力的二次复杂度，前 90% 步只用长度 128，最后 10% 才用长度 512 学习长位置表示。BASE 与 LARGE 均训练约 4 天，分别使用 16 与 64 块 TPU 芯片。

![BERT 预训练—微调框架原图](assets/bert_framework.png)

**图 2　BERT 论文 Figure 1（论文原图，PDF 第 3 页）。** 图完整呈现预训练与三类下游任务的同构关系。需要注意：图中 `NSP + Mask LM` 是原始 BERT 配方，而不是后来所有双向编码器的必要组成。

## 4. 下游任务适配

BERT 的统一性体现在“主干不变，读取位置不同”。GLUE 分类读取 `[CLS]`；NER 对各 token 的最终隐状态分类；SQuAD 将问题和段落拼接，分别学习开始向量 (S) 与结束向量 (E)，span (i,j) 的分数为 (S\cdot T_i+E\cdot T_j)。所有层共同微调。GLUE 通常 batch 32、训练 3 epoch，并在 (2\times10^{-5}) 至 (5\times10^{-5}) 中选择学习率。论文也报告 BERT_LARGE 在小数据集微调不稳定，需要多次随机重启并按开发集选模型——这是主结果常被忽略但很重要的复现信息。

## 5. 实验结果与消融分析

主结果覆盖 11 个任务。BERT_LARGE 在论文报告时取得 GLUE 80.5、MultiNLI 86.7、SQuAD v1.1 Test F1 93.2（含 TriviaQA 与集成设置）、SQuAD v2.0 Test F1 83.1。单个 BERT_LARGE 在 SQuAD v1.1 开发集为 90.9 F1；加入额外数据和集成后才达到更高数字，因此引用结果时必须区分 single、ensemble 与 additional data。

相比榜单，更有诊断力的是消融：

![BERT 预训练目标消融](assets/bert_ablation.png)

**图 3　BERT 论文 Table 5（论文原表，PDF 第 8 页）。** “No NSP”仍是双向 MLM；“LTR & No NSP”则改为单向语言模型。后者在 SQuAD 从 87.9 降到 77.8，表明深层双向性对 span 预测尤其重要。

Table 6 进一步显示，层数/隐藏维增加时，MLM 困惑度从 5.84 降到 3.23，MNLI 从 81.4 升至 86.6，MRPC 从 84.9 升至 87.8。更值得注意的是 MRPC 只有约 3,600 个标注样本，大模型仍受益；这说明模型容量可在预训练阶段吸收知识，而不必完全靠小型下游集估计。

## 6. 对论文结论的再判断

### 6.1 实验支持的主要结论

第一，深层双向 self-attention 是 BERT 相对同规模 GPT-1 的关键差异之一。Table 5 对 LTR 的显著下降提供了直接证据。第二，统一主干确实可同时支持句级、token 级与 span 级任务，而且新增参数极少。第三，充分预训练后，增加模型容量对小数据任务也能产生收益。

### 6.2 证据仍不充分之处

论文把 BERT 与 GPT-1 对比时，不只改变注意力方向：BERT 多用了 Wikipedia，batch 更大，特殊符号在预训练中出现，还对每个下游任务搜索学习率。作者在附录 A.4 主动列出这些差异，虽用消融减轻混杂，却没有完全做到单因素控制。NSP 的结论后来被 RoBERTa 修正，正说明训练配方之间存在交互。

此外，SQuAD 与 GLUE 的测试集结果不能等同于开放域语言理解。BERT 的输出空间仍由任务头限定；它没有展现生成能力，也没有证明对分布外扰动鲁棒。用“人类水平”概括个别基准结果会过度外推。

## 7. 心得与思考

BERT 最深远的贡献并非 MLM 这一单独目标，而是建立了新的研究分工：昂贵的通用表征学习集中于预训练阶段，下游研究主要定义输入输出接口。此后大量 NLP 工作不再从零设计编码器，而是在预训练目标、数据与适配方法三个层面推进。

但这篇论文也提供了一个很好的科研方法反例：原始消融在自身设置中是正确的，却容易被读成跨设置的普遍规律。NSP 在 BERT 配方中有效，不推出 NSP 对所有双向模型必要。阅读基础论文时，应该把“观察到的因果”限定在它控制住的变量范围内。BERT 的核心遗产因此应表述为**深层双向预训练与统一微调范式**，而非固定不变的“MLM+NSP”方法。

## 8. 与后续论文的关系

- **RoBERTa** 保留架构，移除 NSP、改用动态掩码并增加数据/训练量，验证 BERT 严重欠训练。
- **T5** 将 BERT 式去噪目标推广到 encoder-decoder，并把下游输出也统一为文本。
- **LoRA** 针对 BERT 范式留下的部署问题：每个任务全参数微调会复制整个模型。
- 对生成式 LLM 而言，BERT 证明了双向编码器的理解优势，但 decoder-only 路线因生成接口和规模化上下文学习最终成为另一条主线。

## 参考文献

1. Devlin, J. et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT, 2019. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
2. Vaswani, A. et al. Attention Is All You Need. NeurIPS, 2017.
3. Radford, A. et al. Improving Language Understanding by Generative Pre-Training. 2018.
