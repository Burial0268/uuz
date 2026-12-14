# UUZ — Resource-Efficient Music Automixing via Structural Audio Analysis and Hybrid Evolutionary Optimization

> 面向资源受限设备，融合音乐结构分析、乐理约束、混合进化优化与非神经知识蒸馏的自动混音研究。

## 1. Research Objective｜研究目标

UUZ 旨在构建一个低资源消耗、可解释、具有音乐结构与上下文感知能力的自动混音系统。在尽可能保留原曲音色、动态、节奏特征和情绪表达的前提下，自适应地选择歌曲之间的过渡位置、时长、节奏同步方式及混音策略。

核心问题并非如何使两首歌曲尽可能相似，而是：**在满足适用的乐理约束并保证过渡听感的前提下，如何以最小的信号变换代价和计算资源开销实现自然的音乐衔接？**

### Design Principles｜设计原则

- **Musically Informed**：以节拍、重拍、乐句、调性、和声及音乐结构为决策依据，而非仅依赖全局 BPM。
- **Perceptually Oriented**：优先保证过渡自然度、节奏连贯性、音色保真与情绪表达，避免以数值匹配代替听感评价。
- **Resource-Efficient**：面向纯 CPU 部署，控制运行时间、峰值内存、实时延迟及能耗；优先采用 Rust、传统 DSP 和轻量级优化算法。
- **Minimal Intervention**：不默认改变原曲速度、音高或动态；仅在过渡收益足以抵消信号失真时执行变换。
- **Non-Neural Runtime**：允许离线使用神经网络或高成本优化器作为 Teacher，但部署端不依赖 CNN、RNN、GPU/NPU 或神经网络推理框架。
- **Adaptive & Explainable**：混音策略随音乐结构、分析置信度及设备预算变化，并保留可解释的决策依据与降级路径。

## 2. Research Directions｜主要研究方向

### 2.1 Structural Audio Analysis（SAA）

基于传统 Music Information Retrieval（MIR）与 DSP 建立多尺度音乐表示，为后续混音提供结构化信息。

| 特征层级 | 分析内容 | 候选方法 |
| --- | --- | --- |
| Rhythm | Onset、Beat、Downbeat、Meter、局部 Tempo、节拍置信度 | 多频带 Spectral Flux、Autocorrelation、Tempogram、DP、HMM |
| Harmony | 局部 Key、Chroma、调性变化、和声兼容性 | HPCP / Chroma、调性模板匹配、时序平滑 |
| Structure | Intro、Outro、乐句边界、重复段落、结构转折 | Self-Similarity Matrix、Novelty Function、重复模式分析 |
| Dynamics | Loudness、Energy Envelope、Dynamic Range、Onset Density | RMS、LUFS、分频带能量、动态统计 |
| Timbre | 音色、频谱分布、低频冲突、打击乐成分 | Spectral Centroid、Spectral Contrast、MFCC、可选 HPSS |
| Mood | 局部唤醒度、氛围、情绪连续性 | 传统声学特征及离线蒸馏所得的轻量代理模型 |

重点从全曲单值特征转向**局部、时序化和多尺度特征**，避免全局 BPM、Key 或 Emotion 掩盖歌曲内部变化。Intro / Outro 是候选过渡区，而非假定每首歌都拥有固定形式的前奏与尾奏。

通过 Beat Grid、Downbeat Grid 与乐句边界生成候选区间；对变拍、自由节奏、弱节奏或分析置信度不足的歌曲，避免强制量化与节拍同步。对长音频采用分块或稀疏/降采样结构表示，避免完整 Self-Similarity Matrix 的平方级存储开销。

### 2.2 Musically Constrained Transition Planning

建立由乐理与感知约束共同指导的 Transition Planner。乐理作为策略相关的约束和先验，而非适用于所有曲风的绝对规则。

| 约束维度 | 设计要求 |
| --- | --- |
| Rhythm & Meter | 检查半拍/倍拍 BPM 歧义、节拍相位、重拍、拍号兼容性；仅在适用时强制 beat matching |
| Phrase & Structure | 优先在完整乐句或合理结构边界进入/退出，避免截断重要旋律或歌词 |
| Harmony | 评价重叠区间的局部调性与和声冲突，不仅比较全局 Key；必要时选择非和声重叠策略 |
| Dynamics & Energy | 控制能量变化趋势、感知响度、低频堆叠与削波；允许有意的能量释放或提升 |
| Timbre & Vocals | 降低频谱遮蔽、主旋律与人声竞争；不将低成本声学代理误当成可靠的 stem separation |
| Mood & Context | 保持或有意引导情绪轨迹，避免无目的的氛围突变；不强求情绪完全一致 |

安全的信号边界（合法区间、单调时间映射、峰值控制、资源预算等）作为硬约束；音乐兼容性主要作为软约束或策略条件，防止优化器为了满足某个指标而破坏整体听感。

### 2.3 Adaptive Temporal and Harmonic Transformation

将音频变换视为可选的 Transition Operator，而非固定的预处理流程。

- **Time-Scale Modification (TSM)**：在尽量保持音高的前提下匹配局部 Tempo。
- **Beat / Downbeat Alignment**：对齐节拍相位及适用的重拍和乐句位置，处理合理的 half-time / double-time 关系。
- **Adaptive Time Warping**：根据 Beat Grid 构建连续、单调的分段时间映射与平滑变速曲线。
- **Pitch Shifting**：仅在局部和声兼容性明显改善且预计音色损失可接受时启用；必要时考虑 formant preservation。
- **Frequency-Selective Mixing**：通过 EQ、分频带增益与 Envelope 控制频谱遮蔽、低频冲突及响度变化。
- **Perceptual Mood Matching**：通过候选区间及过渡策略调整情绪连续性，而非假设 Stretch 可以直接改变音乐情绪。

对于局部恒定速度的两首歌，可采用加权几何平均数构造候选共同 Tempo：

$$
B_* = B_A^{1-\alpha}B_B^{\alpha}, \qquad \alpha\in[0,1]
$$

若 $r_i$ 表示播放速度倍率，则 $r_i=B_*/B_i$。对动态速度歌曲使用局部时间映射；考虑变速进入、重叠期间同步以及退出后恢复原速的完整轨迹，避免过渡边缘产生新的节奏断裂。

候选 DSP Backend 包括 resampling（允许音高随速度改变时）、WSOLA、phase-vocoder 类方法及 `audio-stretch` / Signalsmith Stretch 类实现。具体选择依据目标平台的实测性能、音质、延迟和动态变速能力，而非预先假定某一算法最优。

### 2.4 Hybrid Evolutionary Optimization（HEO）

将自动混音建模为混合离散—连续、多目标、带约束的优化问题。

```text
TransitionPlan
├── exit / entry position
├── overlap duration / phrase length
├── mix strategy
├── target tempo / time-warp parameters
├── pitch shift (optional)
├── gain envelope / EQ parameters
└── rendering backend (optional)
```

通过结构约束缩小搜索空间，再使用 Genetic Algorithm 进行全局候选搜索，结合确定性启发式、局部搜索或低成本代理模型进行细化。以固定预算、早停和候选剪枝保证运行成本可控。

候选策略包括 Direct / Hard Cut、Beat-Matched Crossfade、Adaptive Warp、Harmonic Blend、Ambient / Phrase Blend、Frequency-Selective Crossfade 和 Echo Out。不同策略采用不同的约束权重；节拍不可可靠估计时，不强行使用 Beat-Matched 策略。

统一优化目标可表示为：

$$
\min_{z\in\Omega}\; J(z) =
\sum_{k\in\mathcal K} w_kD_k(z)
+ \lambda_t C_{\mathrm{warp}}(z)
+ \lambda_p C_{\mathrm{pitch}}(z)
+ \lambda_a C_{\mathrm{artifact}}(z)
+ \lambda_c C_{\mathrm{compute}}(z)
$$

其中 $\Omega$ 表示可行域，$\mathcal K$ 包含节奏、乐句、和声、能量、音色与氛围等维度。$D_k$ 衡量与所选过渡目标的偏差或冲突风险，而非一律要求两个特征相等。

动态变速的正则项可写为：

$$
C_{\mathrm{warp}} =
\frac{1}{T}\sum_{i\in\{A,B\}}\int_0^T
\left[(\ln r_i(t))^2+\beta\left(\frac{d\ln r_i(t)}{dt}\right)^2\right]dt
$$

变速比例偏离原速、变化过快、移调、预测失真及资源开销均应付出代价。可先采用归一化加权目标，后续研究 Pareto Front，以刻画听感与计算成本之间的权衡。权重、阈值和代理误差均需实验校准。

### 2.5 Non-Neural Knowledge Distillation（NKD）

通过离线 Teacher 学习高成本音乐分析与优化过程中的知识，并将其压缩为部署端可执行的轻量函数、传统时序模型或决策规则。

```text
Neural MIR Teacher / High-Budget Offline Optimizer
                        ↓
             Pseudo-labels / Scores / Plans
                        ↓
    Symbolic Regression / GP / Lightweight Regression
                        ↓
      DSP Functions / Small Trees / Temporal Models
                        ↓
             Pure-CPU Rust Runtime
```

| 蒸馏目标 | Teacher | Student |
| --- | --- | --- |
| Transition Quality | 人类偏好标注、经验证的评价模型或高成本渲染评价器 | 低成本质量评分函数、排序代理模型 |
| Transition Policy | 大预算离线 HEO | 决策树、参数化规则、符号表达式或轻量候选预测器 |
| Beat / Downbeat | BeatNet 等成熟模型 | 多频带 DSP 特征 + 拟合后的 onset/beat activation + DP/HMM |
| Structural Segmentation | 深度音乐结构模型 | Novelty、重复度及边界评分函数 |
| Mood Compatibility | 情绪标注或音乐情绪 Teacher | 低维声学代理模型、轻量回归或符号表达式 |

研究重点包含：

1. **Fitness Function Distillation**：学习候选过渡质量的低成本代理，减少高成本 Fitness Evaluation。
2. **Transition Policy Distillation / Amortized Optimization**：将离线大规模搜索所得的知识转化为在线初值或多个候选，再由小规模 HEO 修正。
3. **Evolutionary Symbolic Distillation**：利用 Genetic Programming / Symbolic Regression 演化可解释的数学表达式，并考虑特征提取、表达式复杂度与目标平台运行成本。
4. **MIR Model Distillation**：逐步将节拍、结构或情绪分析模型替换为非神经 Student；保留时序信息和预测置信度。

资源约束蒸馏目标：

$$
\min_{f_S,\,\phi}\;\mathbb E_x\big[\mathcal L(f_T(x),f_S(\phi(x)))\big]
+\lambda_f C_{\mathrm{features}}(\phi)
+\lambda_s C_{\mathrm{model}}(f_S)
+\lambda_r C_{\mathrm{runtime}}(f_S,\phi)
$$

其中 $\phi$ 为部署端可负担的特征映射。根据任务选择回归、分类、排序或时序损失；不能假设 Teacher 的行为一定能被低维特征充分表达。Student 的学习属于广义机器学习，但不要求部署神经网络。Teacher 输出也并非真实标签，须使用独立标注和真实听感进行验证。

情绪分析尤其需要谨慎：传统特征通常更适合作为 Arousal / Energy 的代理，对 Valence 的推断受曲风、文化和听者差异影响较大。置信度低时降低其决策权重，优先将其描述为 Acoustic Mood Compatibility，而非完整情绪识别。

## 3. System Architecture｜系统架构

```mermaid
flowchart TD
    subgraph Offline[Offline Knowledge Distillation]
        T[Neural Teachers / High-Budget Optimizer] --> D[Training Data and Pseudo-labels]
        D --> S[Symbolic / Non-Neural Student]
    end
    subgraph Runtime[Resource-Efficient Runtime]
        A[Audio Input] --> B[Shared DSP Feature Extraction and Cache]
        B --> C[Music Structure and Beat Grid]
        C --> P[Constrained Transition Candidates]
        P --> O[Hybrid Evolutionary Optimization]
        O --> V[Feature-Domain Virtual Transformations]
        V --> F[Surrogate Fitness Evaluation]
        F -->|Iterate within budget| O
        F -->|Top-K| R[Signal-Domain Rendering and Re-ranking]
        R --> Q[Quality and Resource Guard]
        Q -->|Accepted| M[Streaming Mix Output]
        Q -->|Rejected| H[Conservative Fallback Transition]
        H --> M
    end
    S -.-> C
    S -.-> O
    S -.-> F
```

### Feature-Domain Optimization + Signal-Domain Rendering

优化阶段不对每个个体执行完整 PCM 渲染：使用 Beat Timestamp Mapping 近似时域变换、Chroma Rotation 近似整数半音移调、分频带能量和 Envelope 估计混音效果。

仅对预算允许的 Top-K 候选进行真实 DSP 渲染与重排序，检查瞬态模糊、相位失真、响度异常、削波及其他代理模型难以预测的问题。能量混合的近似无法充分表达波形相位相关性，因而不能代替最终信号验证。

运行时共享 FFT 与特征缓存，采用分块分析、预分配缓冲区及异步准备过渡区间；实时音频线程避免高成本搜索、阻塞和动态分配，并在设备预算不足时降级到简单可靠的过渡策略。

## 4. Evaluation Methodology｜实验设计

### Research Questions

- **RQ1**：局部结构与乐理约束是否比全局 BPM / Key 匹配更能改善跨歌曲过渡质量？
- **RQ2**：受约束的混合进化优化是否优于传统启发式混音及相同资源预算下的替代搜索方法？
- **RQ3**：自适应时域与和声变换是否能改善衔接，同时维持可接受的原曲保真度？
- **RQ4**：非神经蒸馏能否降低音乐分析和过渡规划的资源消耗，并保持足够的预测与听感质量？
- **RQ5**：在不同硬件、曲风、节奏稳定性和 Tempo 差异下，质量—资源权衡是否仍然成立？

### Evaluation Metrics

| 评价维度 | 指标 |
| --- | --- |
| Rhythm | Beat alignment error、downbeat alignment、节拍/重拍检测 F-measure（具备参考标注时） |
| Structure & Harmony | 边界检测 F-measure、乐句完整性、局部和声冲突代理及人工核验 |
| Perceptual Quality | 随机化盲听 A/B、自然度、节奏连贯性、音色保真度、氛围连续性及总体偏好 |
| Signal Quality | True Peak、LUFS 变化、削波率、瞬态与频谱失真；变速保真度需采用适当对齐或参考 |
| Distillation Quality | Teacher–Student agreement、排序相关性、独立真值误差、相对大预算 Teacher 的优化差距 |
| Computational Cost | CPU time、RTF、Peak RSS、首个方案延迟、渲染延迟、P95/P99 音频块处理时间、实时 deadline miss、可测时的能耗 |

实验应覆盖恒定 BPM 电子音乐、流行音乐、真实乐器与动态 Tempo、弱节拍/环境音乐、不同拍号、不同速度差和调性组合。训练、验证与测试按曲目（尽量按艺术家或作品簇）隔离，避免同一音频的片段泄漏。尽量采用合法授权的音频及符合许可证的 Teacher 和数据集。

### Baselines & Ablation Study

| 实验组 | 目的 |
| --- | --- |
| Fixed Crossfade | 基础自动衔接参照 |
| Conventional Beat-Matched Mix | 传统节拍匹配参照 |
| UUZ-S | 仅结构分析与确定性乐理约束 |
| UUZ-SE | 增加混合进化优化 |
| UUZ-SET | 增加受约束的自适应时间变换 |
| UUZ-SETH | 增加可选和声变换及频段混音 |
| UUZ-Full | 增加非神经蒸馏、代理评价和预算感知策略 |

除逐步增加模块外，对完整系统分别移除蒸馏、时域变换、和声变换、乐理约束和 Top-K 渲染，并在相同搜索预算或相同质量目标下对比。比较非神经 Student 与人工规则、简单回归及小型神经模型等基线，避免预设符号回归一定更优。报告多个随机种子、误差分布及听感—资源 Pareto 曲线。

## 5. Implementation Roadmap｜实施路线

| 阶段 | 内容 | 验证目标 |
| --- | --- | --- |
| I | DSP 特征、Beat Grid、结构候选区间、传统混音基线 | 可重复的特征分析与基本自然过渡 |
| II | 乐理约束、HEO、Feature-Domain Fitness | 相同预算下的搜索效率及过渡质量 |
| III | Time Stretch、Pitch Shift、EQ、Top-K 渲染 | 变换收益是否大于听感损失与运行开销 |
| IV | 大预算离线 Teacher、Fitness / Policy Distillation | 蒸馏能否减少在线评价与搜索成本 |
| V | MIR Teacher 蒸馏、符号回归、预算适配与降级 | 非神经运行时的精度、鲁棒性与资源效率 |
| VI | 多设备基准、盲听、消融实验与可复现材料 | 系统性验证研究假设并界定适用范围 |

## 6. Expected Contributions｜预期研究贡献

- **Structure-aware automixing**：以局部音乐结构、乐理约束与听觉目标共同定义过渡可行性。
- **Resource-aware adaptive transformation**：联合选择混音策略及最小必要的时域/和声变换，显式考虑变换失真和计算预算。
- **Feature-domain evolutionary optimization**：以低成本虚拟变换进行大部分搜索，通过少量真实渲染弥补代理评价偏差。
- **Non-neural knowledge distillation for automixing**：探索将复杂 MIR Teacher 与离线优化器的知识转化为可解释的传统 DSP 函数、时序模型和轻量决策策略。

上述贡献是待验证的研究假设，并非已证明的创新点或实验结论；TSM、GA、符号回归、知识蒸馏等单项技术本身均不应被视为 UUZ 的独有创新。后续需通过文献调研明确与既有 Automixing、MIR、资源感知优化及蒸馏工作的差异。

## 7. Research Positioning｜研究定位

> UUZ investigates a musically informed, perceptually oriented, and resource-efficient approach to automatic music mixing. It integrates structural audio analysis, constrained evolutionary optimization, adaptive temporal and harmonic transformations, and non-neural knowledge distillation to achieve natural musical transitions while minimizing signal degradation and deployment-time computational costs.

**Keywords:** Automatic Music Mixing, Music Information Retrieval, Structural Audio Analysis, Hybrid Evolutionary Optimization, Time-Scale Modification, Harmonic Mixing, Symbolic Regression, Non-Neural Knowledge Distillation, Amortized Optimization, Resource-Efficient Audio Processing.

---

*Document status: Research direction / proposed design. 算法、超参数、Backend 及实施顺序均为研究设计建议；尚未进行代码审计、文献查新或实测验证。*
