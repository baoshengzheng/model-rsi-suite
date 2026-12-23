# Model-RSI Suite

用外部 Agent 驱动 Shopping 的迭代式监督微调。Agent 读取[工作流 Skill](.agents/skills/model-rsi-workflow/SKILL.md)，根据工具回执逐步执行。训练使用仓库内的 verl 源码和 LoRA。教师模型只负责定位首错和给出一个纠正动作。

## 系统架构

**外部 Agent 选择下一步，`model-rsi-agent` 校验并执行这一步。** Agent 用 `status` 查看进度，再按 [Skill 第 4 节](.agents/skills/model-rsi-workflow/SKILL.md#4-一轮训练的工具调用链)从 `available` 中选择工具。图中的 1–6 表示一次 `call` 的内部处理过程。工具返回后，外部 Agent 根据回执决定是否继续。

![model-rsi-agent 单次调用架构。解析参数、读取实验状态、检查工具依赖、记录待执行操作、调用指定工具、返回回执和可用工具。下方展示模拟器、教师 API 和 model-rsi 训练框架。](docs/architecture.svg)

参数由 [defaults.py](model-rsi-agent/rsi_agent/defaults.py) 和 [parameters.py](model-rsi-agent/rsi_agent/parameters.py) 解析。新实验按 `--set`、`--config`、Skill 第 7 节的优先级取值。续跑使用已冻结的配置。

**判分后，Agent 怎么知道可以调用教师？**

1. **核对前置步骤。** Agent 指定 `score_trajectories`。[session.py](model-rsi-agent/rsi_agent/session.py) 加锁并读取当前轮次和工具记录，[tools.py](model-rsi-agent/rsi_agent/tools.py) 检查 `get_trajectories` 是否已完成。
2. **执行判分。** [shopping.py](model-rsi-agent/rsi_agent/shopping.py) 调用 [trajectories.py](model-rsi-agent/rsi_agent/trajectories.py)，逐行读取 `get_trajectories` 生成的 `train/trajectories.jsonl`，按 `gold_purchase` 判分，将可核验错例写入 `train/selection.json`。工具回执中的 `receipt.result.selected` 给出错例数。
3. **决定下一步。** 假设筛出 5 道错题。已配置教师密钥且本次命令的授权覆盖这 5 题时，`available` 会列出 `diagnose`。Agent 单独调用它后，[teacher.py](model-rsi-agent/rsi_agent/teacher.py) 才会读取错例清单并请求教师。若 `teacher_blocked=true`，补齐密钥或授权后重新查询 `status` 即可，无需重新判分。

**中断恢复。** `protocol.json` 保存冻结配置，`state.json` 记录轮次与当前最优模型（Best），每轮的 `agent.json` 保存待执行记录和已完成事件。若 `pending` 非空，确认原进程已经退出并排除故障后，用 `retry` 恢复该工具。已暂停的实验用 `resume` 解除暂停。

## 项目结构

~~~text
model-rsi-suite/
├── .agents/skills/model-rsi-workflow/SKILL.md   # 调用顺序与默认参数，见第 7 节
├── scripts/prepare_shop.sh                     # 安装模拟器依赖、解压商品并构建索引
├── model-rsi-agent/                            # Agent 工具、状态、权限与中断恢复
├── model-rsi/                                  # 回放、监督掩码、训练、晋级、合并
│   └── third_party/verl/                       # 完整源码及原始许可文件
├── shopping-grpo-longhorizon-main/             # 购物场景
│   ├── src/shopping_grpo/                      # 环境客户端
│   ├── environments/ShopSimulator/             # 本地服务、商品压缩包
│   ├── data/sft/                               # 训练题与晋级题
│   ├── data/evaluation/                        # 独立验收题
│   └── outputs/models/sft-merged/              # 自备或冷启动生成
├── rsi-env/.venv/                              # 本机创建的训练环境
└── rsi-workspace/agent-runs/<实验名>/           # 运行时创建，保存日志、回执和权重
~~~

## 快速开始

以下命令从仓库根目录执行。训练需要 Linux、Bash、兼容 CUDA 的 PyTorch、GPU 和支持本地 Skill 的外部 Agent。仓库提供代码、三份题单与商品压缩包。首次运行还需准备 Python 环境、完整起始模型和教师服务。

### 1. 准备训练环境

已有可用环境时，设置 `RSI_VENV` 为它的绝对路径。新建环境可使用下列命令，前提是基础 Python 已安装匹配 GPU 的 PyTorch 和 torchvision。训练服务器使用 Python 3.12、PyTorch 2.12.1+cu130、torchvision 0.27.1+cu130。

~~~bash
python3.12 -m venv --system-site-packages rsi-env/.venv
rsi-env/.venv/bin/python -m pip install -r model-rsi/requirements-venv.txt PyYAML==6.0.3
rsi-env/.venv/bin/python -c 'import torch, torchvision; print(torch.__version__, torch.cuda.is_available())'
bash model-rsi-agent/scripts/agent.sh test
~~~

依赖表记录训练镜像上增加的包。工具会将 `model-rsi/third_party/verl` 加入 Python 搜索路径。模拟器使用单独的环境，避免引入 Shopping 独立 GRPO 流程的另一套 PyTorch 和 verl 依赖。

### 2. 启动模拟器

在第一个终端执行下列命令。首次准备会安装依赖、校验解压结果并生成 SQLite 搜索索引。已有模拟器环境时可用 `bash scripts/prepare_shop.sh --data-only` 仅重建数据。准备完成后，日常启动只需第二条命令。

~~~bash
bash scripts/prepare_shop.sh
bash shopping-grpo-longhorizon-main/scripts/start_environment.sh
~~~

保持服务运行，在另一个终端确认响应头的 `Allow` 包含 `POST`。该检查不会创建购物任务。

~~~bash
curl -fsSI -X OPTIONS http://127.0.0.1:5700/api/shop_agent
~~~

模拟器默认只监听本机。改变端口时，为启动命令设置 `SHOPSIM_PORT`，同时调整 Skill 的 `environment.base_url`。地址只写协议、主机与端口。

### 3. 准备起始模型

使用已合并的完整 Shopping SFT 模型。默认目录是 `shopping-grpo-longhorizon-main/outputs/models/sft-merged/`，至少包含 `config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`。应一并保留处理器配置与聊天模板。单独的 LoRA 适配器不能直接作为起始模型。

若已有其他目录下的完整模型，在第 7 节将 `base` 写成绝对路径，或在首次请求中指定。没有现成模型时，可按下列命令单独训练并合并冷启动模型。这一步需要 uv、GPU 和基础模型访问权限，已有模型则跳过。

~~~bash
(
  cd shopping-grpo-longhorizon-main
  uv sync --python 3.12 --extra sft
  BASE_MODEL=Qwen/Qwen3.5-2B bash scripts/sft.sh
)
~~~

### 4. 检查配置并交给 Agent

~~~bash
bash model-rsi-agent/scripts/agent.sh params
bash model-rsi-agent/scripts/agent.sh check
bash model-rsi-agent/scripts/agent.sh status
~~~

使用外部模型时，可先执行 `bash model-rsi-agent/scripts/agent.sh check --set base=/models/shop-sft`。预览和检查不会登记实验。首次正式调用也需要带上相同参数。新服务器的仓库路径由工具自动解析，外部路径使用绝对路径。

默认教师读取 `DEEPSEEK_API_KEY`。通过运行 Agent 的进程环境或密钥管理器注入，不要把值写进仓库或对话。付费教师调用默认额度为 0，需按轮明确授权。兼容服务可调整 Skill 的 `teacher.provider`、`teacher.base_url`、`teacher.model` 和 `teacher.api_key_env`。

在仓库根目录启动外部 Agent，确认加载本仓库的 [SKILL.md](.agents/skills/model-rsi-workflow/SKILL.md)。在对话中输入以下指令。

~~~text
$model-rsi-workflow
~~~

也可以在同一条指令中指定训练目标、参数和授权。

~~~text
$model-rsi-workflow 新建 shop-v1，从 /models/shop-sft 开始，训练 1 轮，每轮 3 个 epoch，直接成功样本比例为 0。先检查环境，教师调用前向我确认额度。
~~~

工具执行完一次调用即返回。外部 Agent 负责继续调用下一步、遵守轮数和暂停条件。查看已有实验可用 `bash model-rsi-agent/scripts/agent.sh status --series shop-v1`。更多命令见[工具说明](model-rsi-agent/README.md)。

## 数据与训练

| 用途 | Shopping 项目内路径 | 数量 | 使用规则 |
| --- | --- | ---: | --- |
| 训练 | `data/sft/train.jsonl` | 800 | 每轮从当前 Best 全量重新采样，每题一次 |
| 晋级 | `data/sft/validation.jsonl` | 200 | 在同一题单上计算增益和原正确题保持率 |
| 独立验收 | `data/evaluation/tasks.jsonl` | 200 | 仅对达到送验线且从未验收过的选定版本执行 |

1. 学生逐题保存初采结果。`get_trajectories` 按题单顺序合并为 `trajectories.jsonl`，每行一条完整轨迹。`score_trajectories` 逐行读取该文件，按 `gold_purchase` 严格判分。
2. 对可核验的失败轨迹，教师定位首错并替换一个动作。环境回放成功后学生自主续写一次。纠正动作直接成功也可入库。
3. 默认只训练纠正成功轨迹，从纠正步开始监督。可用 `direct_success_ratio` 加入直接成功样本。每轮从 Best 续训 3 个 epoch。
4. 候选准确率至少提升 2 个百分点且原正确题保持率至少 50% 才晋级。选定版本达到 60% 可送验，验收达到 70% 后结束并导出。验收失败继续迭代，同一版本不重复送验，连续 4 轮未晋级暂停。

## 发布范围与来源

本仓库保留 [Model-RSI](model-rsi/README.md)、[Shopping](shopping-grpo-longhorizon-main/README.md)、[ShopSimulator 来源记录](shopping-grpo-longhorizon-main/environments/ShopSimulator/EMBEDDED_SOURCE.json)、[verl 许可](model-rsi/third_party/verl/LICENSE) 和 [Notice](model-rsi/third_party/verl/Notice.txt)。Shopping 独立 GRPO 题单、历史轨迹样例和旧实验未收录。安装环境、模型、凭据、生成索引及训练产物均在本地管理。
