# Model-RSI Agent

[Model-RSI 工作流 Skill](../.agents/skills/model-rsi-workflow/SKILL.md) 规定 Shopping 的执行顺序和停止条件。外部 Agent 读取状态，每次调用一个工具并核对回执。Python 校验依赖、权限和实验协议，执行当前工具后返回。控制端不需要额外的模型 API。教师模型仍负责首错定位和单步纠正。

部署好后，直接告诉 Agent 要做的训练，例如下面这条请求。路径按目标服务器填写。

> 用 $model-rsi-workflow 新建实验 shop-v2。购物项目在 /data/shopping，起始模型在 /models/shop-sft。开始一轮训练，其余参数用默认值。

实验名由 `--series` 指定，未指定时读取配置中的 `series`，都没有时使用第 7 节的 `runtime.series`。Agent 用 `--set base=/models/shop-sft` 指定起始模型。未指定时读取 Skill 中 `base` 的绝对路径。`R000` 是程序给这份起始模型的编号，无需另建目录。

本项目复用 [Model-RSI](https://github.com/baoshengzheng/model-rsi) 的学生推理、Shopping 判定、教师回放、数据混合、verl SFT 和晋级协议。

## Agent 按 Skill 逐步执行

~~~mermaid
flowchart TD
    B[评测或复用 Best 主评] --> S[学生初采并保存完整轨迹]
    S --> G[按题单顺序合并为 trajectories.jsonl]
    G --> J[逐行判分并筛选可验证错例]
    J --> D[教师定位首错并替换一步]
    D --> C[回放与学生续写]
    C --> M[按冻结配比组装 SFT 数据]
    M -->|有样本| T[从 Best 训练候选 LoRA]
    T --> V[候选主评与保持率比较]
    V --> GATE{选定版本符合送验条件}
    M -->|无样本 选原 Best| GATE
    GATE -->|是| A[单独调用独立验收]
    A --> P[核对已有结果并提交本轮]
    GATE -->|否| P
    P -->|仍可迭代| B
    P -->|验收通过| E[合并导出]
    P -->|连续未晋级达到上限| H[暂停]
~~~

| 顺序 | 工具 | 完成标志 |
| --- | --- | --- |
| 1 | `evaluate_best` | 当前 Best 的固定晋级集结果可用 |
| 2 | `sample` | 训练题每题初采一次，保存 `tasks/00000/sample.json` 等原文和 `raw.json` |
| 3 | `get_trajectories` | 核对题号、轨迹 ID、数量与结构，按题单顺序合并为 `train/trajectories.jsonl`，每行一条完整轨迹 |
| 4 | `score_trajectories` | 逐行读取合并文件并按 `gold_purchase` 判分，校验通过后写出逐题 `result.json`、统计 `initial.json` 和错例清单 `selection.json` |
| 5 | `diagnose` | 每条可验证错例最多一次教师请求，保存首错证据与替换动作 |
| 6 | `continue_trajectories` | 回放前缀并执行纠正动作，必要时由 Best 续写一次，保留严格成功分支 |
| 7 | `build_sft` | 复用原混合逻辑和监督掩码，生成 `train.jsonl` 与 `mix.json` |
| 8 | `train_sft` | 从当前 Best 训练一个 LoRA 候选 |
| 9 | `evaluate_candidate` | 计算增益、保持率和未晋级原因，返回选定版本 `selected_version` 及其送验资格 `eligible_for_acceptance` |
| 10 | `evaluate_acceptance` | 仅对达到门槛且未验过的选定版本执行独立验收，返回版本和完成标志 |
| 11 | `commit_round` | 只读取已有结果，按原规则更新 Best、停滞次数和验收状态 |
| 12 | `merge` | 仅验收通过后导出完整模型，若 Best 为 R000 则直接使用底座 |

原始轨迹可能已经含有模拟器返回的终局奖励。第 4 步才使用这些字段判定是否符合 `gold_purchase` 严格标准。此拆分仅涉及训练初采，晋级与独立验收仍走原评测入口。训练集为空时跳过第 8、9 步。

## 部署与检查

在 Linux 训练服务器上使用 Python 3.11+ 和原项目的训练环境。启动器用已指定的 `RSI_VENV`、同级训练环境或系统 `python3` 读取 Skill，读取环境需安装 PyYAML。从整合仓库根目录执行以下命令。默认安装见[总说明](../README.md)，仅当资源位于其他位置时才使用下方覆盖项。项目目录树和各项配置位置见 [Skill 第 2 节](../.agents/skills/model-rsi-workflow/SKILL.md#2-项目目录结构与配置位置)。

~~~bash
export MODEL_RSI_ROOT=/code/model-rsi
export RSI_VENV=/envs/rsi
bash model-rsi-agent/scripts/agent.sh params --series shop-v2 --output-dir /data/experiments \
  --set root=/data/shopping --set base=/models/shop-sft
bash model-rsi-agent/scripts/agent.sh check --series shop-v2 --output-dir /data/experiments \
  --set root=/data/shopping --set base=/models/shop-sft
bash model-rsi-agent/scripts/agent.sh test
~~~

`--set root=/data/shopping` 会一起切换购物客户端、默认模型和三份题单。单独指定的模型或题单优先。预览和检查结果中的 `series_dir` 是最终实验目录，本例为 `/data/experiments/shop-v2`。同一实验的所有调用都要使用相同的输出父目录和实验名。未指定输出目录时使用 `runtime.output_dir`。

以上操作不加载学生权重或访问外部模型。`check` 核对题单、参考轨迹与底座文件。真实采样、回放与评测前需启动 Shopping 模拟器，默认地址为 `http://127.0.0.1:5700`。`tools` 列出当前满足依赖且可执行的工具，不决定下一步。测试模拟购物环境、网络与训练计算。

## 使用 Skill

在支持 Skill 的 Agent 中用自然语言指定参数。完整流程、命令、恢复方法和默认参数均在 [SKILL.md](../.agents/skills/model-rsi-workflow/SKILL.md) 中。[第 7 节](../.agents/skills/model-rsi-workflow/SKILL.md#7-统一参数入口) 是统一的默认参数入口。`params` 返回本次生效的 `runtime` 和实验配置 `config`。

> $model-rsi-workflow 只预览 shop-v2，跑 5 轮，每轮 2 个 epoch，学习率 1e-5，直接成功占 20%，教师并发 4，验收线 75%。

`params` 和 `check` 可用 `--rounds` 指定新增轮数。Agent 记录第一次预览返回的 `runtime.target_completed`，每轮检查是否达标。预览不会创建实验或加载模型。

~~~bash
bash model-rsi-agent/scripts/agent.sh params --rounds 5 --series shop-v2 --output-dir /data/experiments \
  --set root=/data/shopping --set base=/models/shop-sft \
  --set training.epochs=2 --set training.learning_rate=1e-5 \
  --set direct_success_ratio=20% --set teacher.concurrency=4 --set promotion.accept=75%
~~~

新系列优先使用 `--set`，其次为 `--config` 中的原项目实验配置，最后采用 Skill 默认值。直接成功比例统一用 `--set direct_success_ratio=20%`，旧命令 `--direct-success-ratio 20%` 仍兼容，二者只选一个。首次执行时把预览通过的覆盖项同时传给 `check` 和第一个 `call`，之后只保留实验名和输出父目录。已登记系列的 `params` 读取冻结值，改参需使用新系列。教师授权仍由操作者通过 `--allow-calls` 独立提供，默认 0。

### 逐步调用示例

> 使用 $model-rsi-workflow 在 pilot 系列合并本轮全部初采轨迹，然后逐行判分。先不调用教师。

以下沿用上文的迁移路径，使用实验名 `pilot`。首次执行前先预览配置并检查输入。Agent 逐步调用以下四个工具，每次核对回执后再继续。

**第一次**，确认 `registered` 为假或已核实原系列进度。即使 `available` 同时包含主评和初采，Skill 要求先评测 Best。

~~~bash
bash model-rsi-agent/scripts/agent.sh call evaluate_best --execute --series pilot --output-dir /data/experiments --expected-round 1 \
  --set root=/data/shopping --set base=/models/shop-sft
~~~

**第二次**，确认返回的 `receipt.tool` 为 `evaluate_best`、`receipt.round` 为 1，检查晋级集数量和成绩，再采样。

~~~bash
bash model-rsi-agent/scripts/agent.sh call sample --execute --series pilot --output-dir /data/experiments --expected-round 1
~~~

**第三次**，确认初采完成，将本轮所有轨迹合并到一个文件。

~~~bash
bash model-rsi-agent/scripts/agent.sh call get_trajectories --execute --series pilot --output-dir /data/experiments --expected-round 1
~~~

回执中的 `file` 为 `trajectories.jsonl`，`total` 为轨迹条数，`sha256` 和 `job_sha256` 分别校验合并文件与采样配置。只需获取轨迹时停在这里。本例的完整文件位于 `/data/experiments/pilot/r001/train/trajectories.jsonl`。

**第四次**，确认条数与初采一致后调用判分工具。它自动遍历本轮合并文件，校验通过后才写出判分结果。

~~~bash
bash model-rsi-agent/scripts/agent.sh call score_trajectories --execute --series pilot --output-dir /data/experiments --expected-round 1
~~~

逐题 `sample.json` 仍用于断点恢复、教师纠错和 SFT 来源复核。请保留这些文件。已提交旧索引的历史轮次仍按原回执读取。

### 只读取完整轨迹

第 3 步完成后，可按训练任务 ID 或题单顺序从合并文件读取原始 JSON。查询只访问指定轮次的训练初采，不推进状态、不触发判分或模型调用。

~~~bash
# 读取 R001 的第一条完整轨迹
bash model-rsi-agent/scripts/agent.sh trajectories --series pilot --output-dir /data/experiments --round 1 --offset 0 --limit 1

# 按训练题号查找。将 1535 换为该轮真实 task_id
bash model-rsi-agent/scripts/agent.sh trajectories --series pilot --output-dir /data/experiments --round 1 --task-id 1535
~~~

返回的 `total` 为整轮轨迹数，`items` 包含完整的 `messages`、`steps`、终局信息和其他原始字段。`offset` 从 0 开始，每页 1 至 20 条。校验失败时先核对合并文件和回执，保留原始文件及冻结记录。

### 进入纠错、训练和提交

判分后读取 `results.score_trajectories.selected`。默认教师额度为 0，缺少凭据或整批授权不足时 `teacher_blocked` 为真。若操作者已批准本轮教师调用，使用该上限再次查询状态，并在单独调用 `diagnose` 时传入同一额度。第 7 节的 `runtime.teacher_call_limit` 可额外限制每轮上限。执行主机通过 `teacher.api_key_env` 指定的变量提供凭据，缺省为 `DEEPSEEK_API_KEY`。只写环境变量名，密钥值留在主机上。

~~~bash
bash model-rsi-agent/scripts/agent.sh call diagnose --execute --series pilot --output-dir /data/experiments --expected-round 1 \
  --allow-calls "${APPROVED_CALLS:?}"
~~~

纠正完成后，由 Agent 按 Skill 分别调用续写、组装、训练和评测工具。查看当前或最近已完成回放的分类统计可使用 `bash model-rsi-agent/scripts/agent.sh analyze_failures --series pilot --output-dir /data/experiments`，不会触发其他计算。

满足送验条件时必须显式调用 `evaluate_acceptance`，再单独提交。提交只读取已生成的产物，缺少必要评测会拒绝提交。提交后 `receipt.round` 仍是本轮，`round` 可能已前移。多轮任务由 Agent 根据用户授权的轮数、`completed` 和暂停条件决定是否开始下一轮。验收通过后需要单独调用 `merge`。

## 配置、日志与恢复

- 默认训练 800 题、晋级 200 题、独立验收 200 题。每轮从当前 Best 对全量训练题重新采样。学生只通过任务 ID 获取模拟器中的需求和页面，初采看不到参考成功轨迹。
- 默认直接成功比例为 0，SFT 为 3 个 epoch。纠正成功轨迹只监督纠正动作及之后的动作，直接成功轨迹从第一步监督。
- 默认要求至少提升 2 个百分点、保持原 Best 答对题目的 50%。Best 达 60% 才送验，同一版本只验一次。验收达 70% 后才合并。验收失败则继续从当前 Best 迭代，连续 4 轮未晋级暂停。
- 系列目录的 `protocol.json` 保存输入和配置，`r001/agent.json` 记录工具、参数、结果和时间。训练轨迹在 `r001/train/`，运行日志见 `controller.log` 和各阶段 `run.log`。
- `pending` 非空时先检查执行进程。进程退出且故障排除后，使用 `bash model-rsi-agent/scripts/agent.sh retry --execute --series pilot --output-dir /data/experiments` 恢复原工具。若仍有未派发的教师请求，需提供本批次授权。已发出但无回执的请求不会重发。训练尚未生成完整适配器时可能需要重训该轮。
- 手工暂停或连续未晋级暂停后，使用 `bash model-rsi-agent/scripts/agent.sh resume --execute --series pilot --output-dir /data/experiments` 解除暂停。重新读取状态后，从 Skill 中最早未完成的适用阶段继续。每个系列只允许一个写入进程。

## 实现入口

| 文件 | 职责 |
| --- | --- |
| [SKILL.md](../.agents/skills/model-rsi-workflow/SKILL.md) | 外部 Agent 的执行和停止规则 |
| [defaults.py](rsi_agent/defaults.py) | 从 Skill 读取统一默认值并检查运行设置 |
| [parameters.py](rsi_agent/parameters.py) | 实验参数覆盖、校验和冻结配置恢复 |
| [tools.py](rsi_agent/tools.py) 和 [session.py](rsi_agent/session.py) | 输入依赖、权限、互斥、断点和回执 |
| [sample_worker.py](rsi_agent/sample_worker.py) | 学生初采、保存原始轨迹和逐题恢复 |
| [trajectories.py](rsi_agent/trajectories.py) | 合并完整轨迹、逐行判分、分页查询 |
| [shopping.py](rsi_agent/shopping.py) 和 [teacher.py](rsi_agent/teacher.py) | 原项目适配、教师调用、回放、训练与提交 |
| [__main__.py](rsi_agent/__main__.py) | CLI、系列目录与操作者参数 |
