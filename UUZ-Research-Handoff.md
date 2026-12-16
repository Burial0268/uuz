# UUZ 研究交接

更新时间为 2026-12-17。本文记录 artist-disjoint v2 的冻结配置、代码修复、完整 holdout 运行和仍受外部条件限制的评测。所有输入音频和生成结果都留在本机。代码改动已提交并推送到 `main`（`3885d68`）。

## 研究问题与评测边界

本轮研究比较固定真实渲染预算下的过渡搜索方法。SAA 提取节拍与结构等特征，NKD Student 只用 tuning 数据预测冻结的 J7，HEO 在受约束的候选域内搜索。最终比较仍使用已渲染候选的 J7 成本。独立 YAMNet 和波形审计用于检查候选的额外性质，不参与训练、配置选择或本轮候选筛选。

每个 holdout 统计单位是一首歌曲对。方法的多个 seed 先在歌曲对内取平均，再进行配对 bootstrap 和精确双侧 sign-flip 检验。8 对样本仍然较少，结果应按本地语料上的有限证据解读。

## 本轮已修复的问题

- `build-manifest` 按艺人连通组分配 split，并校验艺人、曲目身份和解码来源哈希不会跨 split。跨 split 候选会跳过。
- downbeat 未知时，`bar_structure.rs` 不再推测小节线。短语线索只在节拍锚点可信时使用。
- `stage2 --export-blind` 为随机搜索方法导出预先规定的中位 seed 结果。
- 未知的 uuz 命令会返回参数错误，不会启动完整 benchmark。
- youmu 的越界选项会显式报错，帮助文本不再声称运行时间低于 0.5 秒。
- `audit-vocals` 默认可在 Linux 上解析 uuz 可执行文件，无需手动传入 `--uuz-bin`。
- NKD 数据导出和训练要求使用显式 manifest。训练、预处理和模型选择只读取 tuning 行。Student 报告包含 MAE、Kendall tau-b、Top-K recall、regret 和逐歌曲对 holdout 指标。

## 冻结实验

正式清单为 `artifacts/research_20261217/artist_disjoint_v2/manifest.json`。清单包含 8 个 tuning 歌曲对和 8 个 holdout 歌曲对。艺人、曲目和文件内容均隔离，并排除旧清单来源。SHA-256 为 `4bc1b56e321e0345f1cd4458794026fa2cf750fe7c2dccf85ccab45ea33e1f9c`。

冻结 Student 位于 `artifacts/research_20261217/artist_disjoint_v2/frozen/uuz_nkd_student_v7.json`。SHA-256 为 `56bd6d6902f815a79a6159e974a21a1deb3e9d2c2ef1b96f10635c43407cf7e7`。它只用 8 个 tuning pair 和 256 条教师记录训练，权重为 `[0.75, 0.08, 0.06, 0.07, 0.04]`。

冻结记录位于 `artifacts/research_20261217/artist_disjoint_v2/frozen/experiment_freeze.json`。冻结时 HEAD 为 `6db31d658f9064636d59f9a916ee8da16ff21459`，release 二进制 SHA-256 为 `070c7179b8050ea5e0cfb13edc37d66afe411917904cc6259fb928ca376bb81b`。工作区当时已有未提交改动。各运行元数据记录了二进制、源码、清单、模型和来源文件哈希。

Student 在 256 条 holdout 教师记录上的 MAE 为 0.0380，平均逐 pair Kendall tau-b 为 0.5361，Top-4 regret 为 0.0129、recall 为 0.4063，Top-8 regret 为 0.0030、recall 为 0.6406。该结果衡量 Student 对 J7 教师标签的排序预测能力，不代表人类听感。

## Holdout 预算网格

使用固定的 10 个 seed、J7、同一 artist-disjoint 清单，分别运行 B=4、8、16、32 的冷缓存和热缓存 replay。所有运行均输出 88 个盲化 WAV，即 11 种方法各覆盖 8 个 holdout pair。冷、热运行的 J7 均值一致。

| B | UUZ NKD HEO | Compact GA | Two-stage Top-K | Current Planner |
|---:|---:|---:|---:|---:|
| 4 | 0.1510 | 0.1688 | 0.1756 | 0.2268 |
| 8 | 0.1336 | 0.1588 | 0.1756 | 0.2268 |
| 16 | 0.1207 | 0.1513 | 0.1694 | 0.2268 |
| 32 | 0.1172 | 0.1430 | 0.1663 | 0.2268 |

这些是运行摘要中的平均 J7 成本，数值越低越好。完整逐运行指标、缓存命中、CPU、墙钟时间、渲染音频秒数和内存记录在每个预算目录的 `simple_runs.jsonl`、`simple_comparison.json` 和 `run_metadata.json`。汇总索引为 `artifacts/research_20261217/artist_disjoint_v2/holdout_experiment_summary.json`。

## 配对统计

预先指定的主比较是 B=16 冷缓存下 UUZ NKD HEO 对 Compact GA。先在每个歌曲对内平均 seed，HEO 减去 GA 的平均差为 -0.03063，95% 配对 bootstrap 区间为 [-0.05105, -0.01223]，精确双侧配对置换 p 值为 0.015625。方向有利于 HEO。该结论限于当前 8 个 holdout pair 和冻结的 J7。

次要比较覆盖 B=4、8、16、32 下 HEO 对 Two-stage Top-K 和 Current Planner，共 8 项。按预设 Holm 校正后，调整 p 值均为 0.0625，因此本轮没有次要比较通过 0.05 阈值。8 对样本的精确检验最小 p 值为 2/2⁸ = 0.0078，乘以 8 项后为 0.0625，所以该检验在设计上无法通过，不能据此判断差异是否存在。各项原始 p 值、区间和歌曲对明细保存在 `artifacts/research_20261217/artist_disjoint_v2/holdout_cold_secondary_holm.json` 及各预算目录的 `stats_heo_vs_*.json`。

固定 CPU 敏感性运行使用 B=16、每次方法运行 250 ms 线程 CPU 上限和相同的 10 个 seed。命令显式加载冻结 Student。运行元数据显示每条记录都带有 250 ms 限额。HEO 减去 Compact GA 的均值差为 -0.03157，95% 配对 bootstrap 区间为 [-0.05909, -0.00767]，精确双侧 p 值为 0.0625。区间和置换检验在 8 对样本上给出不同的阈值判断，应同时报告，不能称为确认性优势。

## 独立评估

B=16 冷缓存报告已完成 Eval v2 YAMNet 评估和 waveform-only 物理审计，分别保存为 `holdout_b16_cold/ml_blind_eval.json` 和 `holdout_b16_cold/physical_audit.json`。YAMNet 平均分中 HEO 为 72.33，Compact GA 为 63.44，Current Planner 为 51.95。HEO 对 Current Planner 的逐 pair 结果为 7 胜、0 平、1 负。跨 88 个盲化片段的 `-J_optimizer` 与 YAMNet 分数相关系数为 0.052，fade 时长相关系数为 0.050。该独立评分与 J7 的一致性很弱，不能代替听者评测或推广为总体听感结论。

HEO 波形审计的平均超额声像漂移为 0.0198，P90 为 0.0379，平均声道宽度跳变为 0.0141，平均立体声塌缩为 0.0132，平均 crest drop 为 0.12 dB、P90 为 0.31 dB，AW mid 和 side 超额阶跃分别为 0.00 dB 与 0.17 dB。这些是 8 个 pair 上的描述性物理检查。

B=4 的 YAMNet 与物理审计也已运行，分别位于 `holdout_b4_cold/ml_blind_eval.json` 和 `holdout_b4_cold/physical_audit.json`。外部 MUSDB18-HQ 和 MTG-Jamendo 数据在本机不可用，因此本轮没有相应的跨语料结果，也没有运行 MUSDB stem/vocal 评测。

## 盲听试包

B=16 HEO 对 Current Planner 的盲听 pilot 已生成。入口为 `artifacts/research_20261217/artist_disjoint_v2/blind_b16_heo_vs_current/listen/index.html`。试包含 8 个 pair 的主试验和 2 个左右翻转重复试验，共 10 轮，生成 seed 固定为 `20261217`。听者只需访问 `listen` 目录。`key.json` 含方法和歌曲对映射，需单独保管。

已收到并计分一份 10 轮答卷。单人结果为 HEO 1 票、Current Planner 3 票、平局 4 票。2 个重复试次的一致数为 0。逐歌曲对评分保存在 `blind_b16_heo_vs_current/ballot_score.json`。这是一个重复一致性不足的单人 pilot，不可推断总体听感偏好。

原始冻结清单同时包含 tuning 和 holdout。打包工具要求清单范围与报告严格一致，因此试包使用 `manifest_holdout_for_blind_b16.json` 作为只含 8 个 holdout pair 的视图。该视图保存原始清单 SHA-256，原清单未修改。

## 验证和工作区

本轮验证通过 `cargo fmt --all --check`、`cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、`git diff --check` 和 Python 脚本测试。最近完整 Rust 测试为 uuz 36 项、uuz CLI 6 项、uuz-saa 38 项、youmu 3 项。Python 全量测试 28 项通过，其中统计与物理审计脚本有 7 项定向测试。

代码已提交为 `3885d68`，冻结 Student 尚未入库。继续处理时先运行 `git status --short --branch`，并保留已有修改。Holdout 结果已公开用于本轮报告，不应再据此更改 Student、J7 权重、搜索配置或方法定义。若进行结果驱动的调整，应使用新版本和未触碰过的 holdout。

## 仍待外部条件满足的事项

- 扩大听者与歌曲对数量，预注册确认性盲听研究，并按配对双盲、重复一致性和预设统计规则分析评分。
- 获取合规的 MUSDB18-HQ 与 MTG-Jamendo 数据后，建立新的艺人隔离清单并运行零样本评测。
- 扩充艺人隔离 holdout，再进行有足够统计功效的复验。
