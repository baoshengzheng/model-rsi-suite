# Shopping 与 Countdown 的统一 SFT 闭环

在 Linux 上从 Model-RSI 仓库根目录执行。配置见 [configs/iterative.yaml](../configs/iterative.yaml)。实验目录为 `../rsi-workspace/runs/iterative/<场景>/<系列>/`，Shopping 默认系列名为 `teacher`，Countdown 为 `main`。旧 Shopping `main` 可用 `--series main` 只读查看。每个系列单独登记初始模型 R00、Best 和连续未晋级次数。

## Shopping 的起点

模型默认位于外部 Shopping 项目的 `outputs/models/sft-merged`，可通过[场景路径配置](../README.md#3-指定模型和题单位置)单独指定。它已经合并原 SFT 的 LoRA，勿重复加载原适配器。原实验冷启动实际训练 799 条，任务 4526 使用原模板需 25,675 个 token，超过冷启动上限 24,576。每轮仍从原题单读取全部 800 题。

| 文件（相对 Shopping 根目录） | 题数 | 用途 |
|---|---:|---|
| `data/sft/train.jsonl` | 800 | 从模拟器初始页面自主执行。只有失败后才读同题参考动作 |
| `data/sft/validation.jsonl` | 200 | 仅用任务 ID 评测晋级与正确题保持率 |
| `data/evaluation/tasks.jsonl` | 200 | Final-200 Clean，仅在送验时执行 |

不从 GRPO 目录读取数据。初始化检查三份题单的数量、任务 ID 互斥和训练参考动作结构。评测不传参考解、不做纠正。三种用途都沿用 ShopSimulator Reward v3 严格成功口径，要求完整终局、有效奖励、成功购买且奖励和终止类型均为 `gold_purchase`。

## 操作

```bash
bash scripts/server.sh loop shopping check
bash scripts/server.sh loop shopping dry-run
bash scripts/server.sh loop shopping status
```

顶层 `bash scripts/server.sh status` 自动列出已登记的自定义系列。`loop shopping status --series 名称` 可查看单个系列。教师阶段读取 `teacher/progress.json`，日志路径只在文件实际存在时显示。

`check` 核对依赖、文件、冻结协议和已注册的 Best。`dry-run` 额外展示生效的训练参数、父模型、下轮种子和输出路径。两者均不写状态、不访问环境、不加载模型。新系列可用 `register` 冻结协议并初始化状态。首次正式执行时才会计算 R00 的 Validation 基线。旧评测不导入晋级链。

真实交互需要端口 5700 上的 ShopSimulator。若服务未启动，可在 Shopping 仓库执行 `bash scripts/start_environment.sh`。模型由当前项目单独加载，使用本地 Transformers 和原项目观测投影，本地学生无需端口 8000。Shopping 初采结束后，针对可判分的错例调用 DeepSeek，仅在交互终端隐藏读取凭据。不要与其他模型作业抢占显存。

```bash
# 预览 20% 直接成功的独立系列，不调用教师
bash scripts/server.sh loop shopping dry-run --config configs/experiments/shopping_p20.yaml

# 以下示例的 N 为每轮已获批准的教师调用上限。probe 只采样和纠正，不训练、不晋级
bash scripts/server.sh loop shopping probe --limit 3 --allow-calls N
# 默认使用当前 Best。需要对比冷启动时可显式指定 R00
bash scripts/server.sh loop shopping probe --version 0 --limit 3 --allow-calls N
# 指定上次输出的 sample- 目录名，复用同一次探测的初采和教师回执
bash scripts/server.sh loop shopping probe --resume-probe sample-实际目录名 --allow-calls N

# 以下命令会实际采样、训练并在达到门槛时执行验收，按需要选择一种
bash scripts/server.sh loop shopping run --rounds 1 --allow-calls N
bash scripts/server.sh loop shopping run --series teacher-p20 --direct-success-ratio 0.2 --allow-calls N --rounds 1
```

未指定 `--allow-calls` 时额度为零。常规迭代保存初采后核对可判分错例数，额度不足会在派发前暂停。恢复时保持相同系列与配比，并传入本轮批准的总上限。已登记的请求不会自动重发。

长任务建议在 tmux 或已有作业调度器里启动。`--rounds N` 表示本次最多完成 N 轮，包括恢复的未完成轮。验收失败后若已达到本次轮数上限，再次运行即可从现有 Best 继续。`--until-stop` 持续到验收通过、连续未晋级暂停或服务异常。服务中断后重复原运行命令；逐题复用已提交的初采和续写。训练中断且尚未导出候选时，从父模型重跑该轮训练。连续未晋级暂停需显式使用 `run --resume-stalled`，验收通过后不会自动重开。

修改固定配置、权重来源或题单后，用 `--config 路径 --series 新名称` 创建独立实验。原目录的 `protocol.json` 保留配置、三份数据的 SHA-256 与底座文件元信息。底座不做每轮全量哈希，LoRA 通过内容摘要绑定采样与评测缓存。

## 配置顺序

同名参数依次使用通用配置、场景、实验和命令行中的值，后者覆盖前者。`--config` 接受独立的完整场景清单，或只写差异的[实验文件](../configs/experiments/shopping_p20.yaml)。实验文件中的 `scene` 必须匹配命令，`series` 可以用 `--series` 覆盖。旧协议独立补齐默认值，新的场景设置不会写回历史记录。

[教师配置](../configs/teachers/deepseek.yaml) 路径相对于引用它的 YAML 文件，常规迭代不读旧实验的 `shopping_teacher.yaml`。未覆盖的训练参数由 [Settings](../rsi/training/iterative.py) 补齐，`dry-run` 展示实际传给训练器的全部参数。例如下面的文件沿用 Shopping 每轮 3 个 epoch，只调整配比、教师并发和学习率。

```yaml
scene: shopping
series: shop-p20-lr1
direct_success_ratio: 0.2
teacher: {concurrency: 4}
training: {learning_rate: 0.00001}
```

每个新系列的首轮从合并后的 R00 开始。已通过独立验收的候选权重仍保存在实验目录中。`--rounds` 控制完整迭代次数，`training.epochs` 控制每次迭代对同一份训练数据的学习遍数。单轮 128 条、全局批次 8、3 个 epoch 时共更新 48 步。

## Shopping 训练样本配比

`direct_success_ratio` 在 [场景配置](../configs/scenes/shopping.yaml) 中默认是 0，可用 `--direct-success-ratio` 临时覆盖。它表示直接成功样本占最终训练文件的条数比例。固定所有纠正成功样本，若有 R 条纠正成功，目标比例 p 满足 0 ≤ p < 1，则从当轮直接成功池无放回抽取 R × p / (1 − p) 条，按最接近的整数取整，正好半条时向上取整。候选不足时全部使用并记录实际比例，纠正成功为零时跳过训练。种子与题号确定顺序，单题只有一个训练样本。改变比例要换系列，旧目录按原配置恢复。

`train/mix.json` 记录目标和实际配比、缺额以及入选的直接成功轨迹来源。每轮 `decision.json` 的 `trained_mix` 按实际参与训练的样本重新统计。若要用历史教师结果直接对照不同配比，见[配比实验说明](TEACHER_SFT.md)。

## 参数和统计口径

[通用配置](../configs/iterative.yaml) 引用 [Shopping 配置](../configs/scenes/shopping.yaml) 和 [Countdown 配置](../configs/scenes/countdown.yaml)。场景文件相对于通用配置文件解析，`training`、`sampling` 和 `promotion` 按字段覆盖通用值。改动先用 `dry-run --config 路径 --series 新名称` 检查。两份已登记的 R00 协议保留原文。读取旧协议时补齐当时的默认参数再比较，任何实际参数变化都需新系列。

Shopping 的默认值为单机单卡、全局批次 8、微批次 1、3 个 epoch、AdamW 恒定学习率 2e-5、预热 0 步、权重衰减 0.01、梯度裁剪 1.0。LoRA rank 为 16，alpha 为 32，当前 FSDP 路径只支持 dropout 0。完整目标模块列表见预览。每轮有效步数为每个 epoch 的可训练条数除以全局批次后向上取整，再乘以 epoch 数。全局批次必须能被总卡数与微批次的乘积整除。多卡尾批用零监督占位符对齐。

| 统计字段 | 含义 |
|---|---|
| `initial_success`、`initial_accuracy` | 自主成功数及其占全部初采题的比例 |
| `repair_attempted`、`repair_success` | 有可统计纠正分支的题数、其中严格成功的题数 |
| `repair_success_rate` | 纠正成功数除以可统计分支数，无分支时为空 |
| `unmatched` | 缺少有效参考、无法对齐或判分无效等未形成可统计纠正分支的题数 |
| `examples`、`accepted_rate` | 配比后训练文件条数及其占全部训练题的比例 |
| `trained`、`overlength` | 决策文件中实际训练条数和因超长隔离的条数 |

主评和验收继续使用 `accuracy` 和 `correct`，不计算纠正指标。Shopping 的 `train/tasks/` 只记录初采，教师结果见 `train/teacher/`，纠正分支见 `train/repaired/tasks/`。

## 数据怎样流转

1. 每轮用 Best 执行全部训练题，包括以前答对的题。初采温度为 0.6，种子由全局种子、轮次和任务 ID 确定。已完成的题会在同一轮断点恢复时跳过。续写、主评和验收均贪心解码。
2. Shopping 初采成功后进入候选池。对可判分的失败轨迹，教师依据原始需求和当时可见页面给出首错位置、证据和一次替换动作。重新执行前缀并核对页面，执行纠正动作后由当前 Best 续写一次。没有有效诊断时跳过，不回退到共同前缀。
3. 每题至多产生一条训练数据。自主成功监督题内全部助手动作，修复成功从纠正动作开始监督。纠正即终局时仅监督这一个动作。示范、纠正前的历史、工具观察不计入损失。失败、无法对齐和无效判分不会作为正样本。环境连接和租约释放异常会中断，修复后同轮恢复。
4. 使用按上述比例组装的当轮训练文件，不混历史轨迹。复用仓库内 verl 的 SFTTrainer、FSDP 与 SFT 损失，初轮新建 LoRA，后续加载当前 Best 的 LoRA，优化器按轮重新创建。保留尾批。超过长度上限的轨迹保留在训练文件中，编码时整条隔离，题号与长度写入 `masks.json`。掩码错位会中止。若本轮没有可入库样本，跳过训练并记一次未晋级。
5. 主评净增至少 2 个百分点，且保留父模型原正确题的至少 50% 才晋级。分母为零时保持率按 1 处理。主评 200 题需净增至少 4 题。复用同一 Best 的主评结果。连续 4 轮未晋级暂停，晋级清零。
6. 经过首轮后，Best 主评达到 120/200 时可送验，每个版本只送一次。Final-200 达到 140/200 即通过，否则保留该 Best 继续迭代。验收结果不进入训练集。反复送验会使同一套验收题参与停止决策，报告时应披露验收次数。

## 查看结果

| 路径 | 内容 |
|---|---|
| `state.json` | Best、当前阶段、已完成轮次、连续未晋级次数及已送验版本 |
| `r000/validation/` | 初始模型的主评结果 |
| `r001/train/tasks/00000/` | 按题单位置记录的初采轨迹和初采结果 |
| `r001/train/summary.json` | 自主成功、纠正成功、失败、无法纠正、纠正位置分布和监督动作数 |
| `r001/train/train.jsonl` | 当轮唯一训练输入，含 `supervise_from_step` |
| `r001/fit/` | 训练配置、掩码审计、训练摘要和候选 LoRA |
| `r001/validation/`、`r001/test/` | 此版本的主评及可选验收 |
| `r001/decision.json` | 轮次指标、父版本、晋级理由和验收结果 |

各 GPU 阶段的 `run.log` 记录实际运行信息。采样阶段另写 `progress.json`，`status` 会显示阶段和路径。

## 最终合并与恢复

独立验收通过后，先保存 `decision.json` 和 `state.json`，再将验收时的 Best LoRA 与初始完整底座合并。常规晋级仍然只保存 LoRA。R00 通过时直接返回底座路径。

导出使用 BF16。工作进程在临时目录保存模型与分词器或处理器，离线重新加载成功后才发布到系列的 `rsi-final-merged/`。其中 `merge_manifest.json` 记录 Best 版本、底座与 LoRA 路径、输入摘要及输出文件的 SHA-256。验收分数来自合并前的挂载模型，合并后可能有浮点舍入差异。

当 `status=accepted` 且 `phase=merge` 时，查看 `merge/run.log` 和 `merge_error`。若合并中断，执行 `bash scripts/server.sh loop shopping merge --series teacher`，或按原参数恢复 `run`。命令只补做导出。成功后 `phase=idle`，`final_model` 指向可部署的完整模型。若已有成品的来源或摘要不符，程序会停止并保留原文件。

## 其他场景与维护

Countdown 每轮仍训练 1 个 epoch，保留原有参考动作纠正和全部成功样本入库流程，从已有固定语料按历史训练、主评、验收题组边界导出三份题单，默认 800/200/200。只在训练题中写入参考解。新系列从原始 Qwen2.5-1.5B 开始，不继承历史 R07 适配器。

```bash
bash scripts/server.sh module scripts.data.prepare_iterative_countdown \
  --source ../rsi-workspace/datasets/countdown/data/train-00000-of-00001.parquet \
  --output ../rsi-workspace/datasets/countdown/iterative
bash scripts/server.sh loop countdown check
bash scripts/server.sh loop countdown status
```

增加场景时在 YAML 中指定适配器与推理客户端工厂。适配器构造函数接收环境配置和关键字参数 `strategy`，实现 [TaskAdapter](../rsi/tasks/base.py) 的 `question`、`validate_reference`、`sample`、`success`、`infrastructure_error` 和 `supervision`，参考纠正策略还需 `repair`，教师纠正策略还需 `apply_correction`。参考 [Shopping 适配器](../rsi/tasks/shopping/adapter.py)。推理工厂接收模型、模板、环境配置和温度。训练格式需能按聊天模板定位每个动作边界。当前支持单机多卡启动参数和独立训练进程的分布式参数，自动调度只在单台服务器上验证。
