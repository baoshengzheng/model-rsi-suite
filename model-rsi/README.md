# Model-RSI

> 本文介绍核心框架的独立入口。通过 Agent 训练 Shopping 请按[整合项目快速开始](../README.md)操作。两个入口不要同时写同一个实验目录。

**用模型自己的失败轨迹做下一轮监督微调。** Model-RSI 基于 [verl](https://github.com/verl-project/verl) 和 LoRA，把任务采样、单步纠正、环境回放、训练和模型晋级串成可恢复的迭代流程。

主场景 **Shopping** 让学生模型在购物模拟器中搜索、选规格并下单。学生失败后，教师指出首个有证据的错误动作，只替换这一步。学生接手剩余任务，购买结果符合严格判分标准后，从纠正步开始计算训练损失。**Countdown** 提供一个无需外部教师的算术场景。

[快速开始](#快速开始) · [工作流程](#工作流程) · [轨迹示例](#一条轨迹如何变成训练数据) · [实验结果](#实验结果) · [训练环境](#训练环境) · [运行 Shopping](#运行-shopping) · [参数与配比](#参数与配比) · [运行 Countdown](#运行-countdown) · [恢复与排错](#恢复与排错)

## 快速开始

在 Linux 仓库根目录执行。以下测试使用模拟任务和模型替身，验证迭代决策、配置优先级、样本配比、回放接口与状态查询。只需要 Python 3.12 和 PyYAML，无需 GPU、模型权重、购物环境或教师密钥。

```bash
python3.12 -m venv ../rsi-env/.venv-check
../rsi-env/.venv-check/bin/python -m pip install PyYAML==6.0.3
../rsi-env/.venv-check/bin/python -B -m unittest -q \
  tests.test_loop tests.test_config_layers tests.test_teacher_mixture \
  tests.test_series_status tests.test_replay_interfaces
```

测试通过后，可按目标选择入口。

| 目标 | 入口 | 需要准备 |
|---|---|---|
| 训练长轨迹购物助手 | `loop shopping` | 合并后的冷启动模型、Shopping GRPO 源码、ShopSimulator、教师 API |
| 在本地算术任务验证闭环 | `loop countdown` | Qwen2.5-1.5B、固定版 Countdown 语料 |
| 用同一批历史轨迹对比配比 | `repairs` | 已完成的历史初采、教师纠正和实验记录 |

首次运行请选择 `loop`。仅有源码时，`repairs` 缺少复用历史轨迹所需的实验目录。

## 工作流程

```mermaid
flowchart TD
    A["当前最佳模型 Best"] --> B["对全部训练题各采样一次"]
    B -->|直接成功| C["直接成功候选池"]
    B -->|失败且可判分| D["教师定位首错并给出一个替换动作"]
    D --> E["回放原前缀，执行替换动作"]
    E -->|任务未结束| F["学生自主续写一次"]
    E -->|任务已结束| G{"严格购买成功？"}
    F --> G
    G -->|是| H["保留纠正步及其后续动作的监督"]
    G -->|否| I["记录失败，跳过该样本"]
    C -->|按比例抽取，默认 0%| J["组装当轮 SFT 数据"]
    H --> J
    J --> K["从 Best 训练候选 LoRA"]
    K --> L["晋级集比较，更新或保留 Best"]
    L --> M{"满足送验条件？"}
    M -->|是| N["独立验收"]
    N -->|通过| O["导出 Best 完整模型并结束"]
    M -->|否| A
    N -->|未通过，保留 Best| A
```

### 一条轨迹如何变成训练数据

以[教师单步纠正实验](docs/TEACHER_SFT.md)中的 Shopping 训练题 `18986` 为例。下面按实验记录简化展示，省略商品 ID 和页面原文。

> 用户想买夏天喝的冰椰香草风味胶囊咖啡，**10 粒装**，价格在 90 元左右。

**1. 学生初采失败。** 前 7 步，学生搜索商品、打开候选并查看详情。到第 8 步，学生还没核实包装数量就调用了 `buy_now`。购买会结束任务，这次没有达到严格成功标准。

**2. 教师只改第 8 步。** 教师对照需求、当时可见的页面和同题成功示范，判断首次有证据的错误是过早下单。下面用实际接口格式示意诊断，理由和证据仅供核查。

```json
{
  "step": 8,
  "reason": "尚未确认当前规格是 10 粒装，直接购买会结束任务，应返回搜索页重新选品。",
  "evidence": "10粒装",
  "tool": "back_to_search",
  "arguments": {}
}
```

**3. 回放前缀，学生接手。** 系统重置模拟器，重放前 7 步并逐步核对页面。在第 8 步执行教师给出的 `back_to_search`，学生看到新的搜索页后，自主完成剩余 6 步。

| 动作序号 | 执行者 | 成功分支上的工具调用 | 参与 SFT 损失 |
|---|---|---|---|
| 1–7 | 系统回放学生原动作 | 搜索、选品、查看详情 | 否，保留上下文 |
| 8 | 教师纠正 | `back_to_search` 返回搜索页 | 是 |
| 9 | 学生 | `search_products` 重新搜索 | 是 |
| 10 | 学生 | `open_product` 打开候选商品 | 是 |
| 11 | 学生 | `select_option` 选择规格 | 是 |
| 12 | 学生 | `view_description` 查看商品描述 | 是 |
| 13 | 学生 | `prev_page` 返回商品页 | 是 |
| 14 | 学生 | `buy_now` 下单，模拟器判定为 `gold_purchase` | 是 |

**4. 生成一条 SFT 样本。** 回放通过后，系统将成功分支写入 `train/train.jsonl`。原第 8 步的 `buy_now` 被替换，第 14 步在核实规格后执行的 `buy_now` 被保留。以下是这行数据的关键字段，完整记录还包含 `messages` 和 `tools`。

```json
{"task_id": 18986, "supervise_from_step": 8, "supervised_actions": 7}
```

**5. 用成功分支训练 LoRA。** 这条样本与另外 127 条纠正成功的样本一起，从 R00 开始训练 3 个 epoch。步号从 1 开始，只数助手动作。[训练掩码](rsi/training/iterative.py)只让第 8–14 步的助手回复参与损失计算，即 **1 个教师纠正动作 + 6 个学生续写动作**。系统消息、用户需求、工具观察和前 7 步只提供上下文。教师的诊断理由不会发给学生。

如果纠正动作直接完成购买，只监督这一个动作。若教师无法给出有效诊断、前缀回放不一致或新分支未达到 `gold_purchase`，该题不进入 SFT。回放成功能验证新分支完成了任务，首错位置仍是教师依据当时证据作出的判断。

### 三份固定题单

Shopping 的文件路径相对于外部购物项目的根目录。训练入库、晋级和验收统一采用模拟器的严格成功标准 `gold_purchase`。

| 数据集 | 题数 | 路径 | 用途 |
|---|---:|---|---|
| Train | 800 | `data/sft/train.jsonl` | 每轮重新初采全部题，包括上一轮已答对的题 |
| Validation | 200 | `data/sft/validation.jsonl` | 对同一题单比较候选与 Best，计算正确题保持率 |
| Final-200 Clean | 200 | `data/evaluation/tasks.jsonl` | 对达到送验条件的 Best 独立验收 |

启动前检查题数和题号互斥。两套评测均使用贪心解码，每题一次，不提供参考答案、教师提示或纠正机会。没有额外的回归集、复核集或关键题硬门槛。

### 晋级和停止规则

- **晋级**要求 Validation 净提升至少 2 个百分点，同时保留至少 50% 的原正确题。200 题中需净增至少 4 题。保持率为两版都答对的题数除以原 Best 答对的题数。
- **未晋级**时保留原 Best。下一轮更换采样种子，重新执行训练题。连续 4 轮未晋级暂停。
- **送验**发生在一轮决策完成后。当前 Best 的 Validation 达到 60% 且该版本尚未送验时，执行 Final-200 Clean。达到 70%（140/200）即通过。
- **验收未通过**时从当前 Best 继续迭代，同一版本只送验一次。若用验收结果反复选择方案，报告结果时应说明送验次数。

## 实验结果

一次 Shopping 独立实验复用了同一个冷启动模型 R00 在四轮中的 3,200 条训练初采。347 条可判分的失败轨迹涉及 175 道题。每题选一条请求教师，最终得到 **128 条严格成功的纠正轨迹**，未加入直接成功样本。

| 评测 | R00 | 纠正数据 SFT 后 | 净变化 | 原正确题保持率 |
|---|---:|---:|---:|---:|
| Validation | 173/200 · 86.5% | **180/200 · 90.0%** | +3.5 个百分点 | 166/173 · 95.95% |
| Final-200 Clean | 134/200 · 67.0% | **144/200 · 72.0%** | +5.0 个百分点 | 126/134 · 94.03% |

本次从合并后的 Qwen3.5-2B 冷启动权重开始，固定 128 条数据训练 3 个 epoch，全局批次 8，共 48 步。两套评测使用同一个最终候选。验收集中买错商品的题从 14 道降至 3 道，陷入循环的题从 12 道增至 23 道。

这是一组历史对照结果。独立实验会评测两套题，不向常规迭代写回 Best。新建 `loop shopping` 系列从自己的 R00 开始。各配比使用相同 epoch 数时，加入更多样本也会增加训练步数。

## 训练环境

仓库只存源码、配置、测试、文档和 verl。示例将环境、实验产物与归档分开管理，命令均从 `model-rsi/` 执行。

```text
├── model-rsi/        # 本仓库
│   ├── configs/      # 场景和实验参数
│   ├── docs/
│   ├── rsi/
│   ├── scripts/
│   ├── tests/
│   └── third_party/  # 完整 verl 源码
├── rsi-env/          # .venv/ 和可选的 wheelhouse/
├── rsi-workspace/    # 运行数据，模型和题单也可指定任意外部路径
│   ├── shopping/     # Shopping 项目或指向已有项目的软链接
│   ├── datasets/
│   ├── models/
│   ├── runs/
│   └── logs/
└── rsi-archive/      # 可选的历史资料，当前训练无需读取
```

正式入口 [scripts/server.sh](scripts/server.sh) 使用 Linux、Bash 和同级环境目录下的 `../rsi-env/.venv/bin/python`。验证环境为 NVIDIA L20、Python 3.12、PyTorch 2.12.1+cu130。该环境记录可用于排查兼容性，不代表最低硬件要求。

### 1. 准备 Model-RSI

先在与 GPU 驱动兼容的环境中安装支持 CUDA 的 PyTorch。[requirements-venv.txt](requirements-venv.txt) 记录的是训练镜像之上新增的依赖，不含 PyTorch。下例从预装 PyTorch 的 Python 3.12 环境继承系统包。

```bash
python3.12 -m venv --system-site-packages ../rsi-env/.venv
../rsi-env/.venv/bin/python -m pip install -r requirements-venv.txt
../rsi-env/.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
test -f third_party/verl/verl/trainer/sft_trainer.py
bash scripts/server.sh status
```

启动器优先加载 `third_party/verl` 下的源码并核对导入路径。若分发包未包含该目录，可将[实验记录对应的 verl 源码](https://github.com/verl-project/verl/tree/769b3e600203af5257caad7b7cdb4588b75e4e2e)放到这个位置。训练使用 PyTorch、FSDP 和 LoRA。当前入口关闭 W&B 上报，模型从本地读取，请在启动前下载完整权重和分词器。

### 2. 准备 Shopping

若仅运行 Countdown，可直接跳到[运行 Countdown](#运行-countdown)。

本仓库已包含 [Shopping GRPO](../shopping-grpo-longhorizon-main/) 的客户端、任务数据及其适配的 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator)。模拟器和训练进程使用各自的 Python 环境。

```bash
# 从 model-rsi/ 执行
bash ../scripts/prepare_shop.sh
bash ../shopping-grpo-longhorizon-main/scripts/start_environment.sh
```

回到 Model-RSI。按上面的结构放置外部项目时可以直接使用 [Shopping 默认配置](configs/scenes/shopping.yaml)。检查外部项目中的 `src/shopping_grpo/`、`outputs/models/sft-merged/` 和三份题单。冷启动脚本将 SFT 适配器合并到 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)，后续加载合并模型即可。

### 3. 指定模型和题单位置

直接修改 [Shopping 场景](configs/scenes/shopping.yaml) 或 [Countdown 场景](configs/scenes/countdown.yaml) 中的路径。只换 Shopping 项目位置时，改 `root` 即可。模型和题单分开放置时，可单独指定 `base` 和 `data`。以下为 Shopping 场景中的路径字段。

```yaml
root: ../shopping-grpo-longhorizon-main
source: src
base: /mnt/weights/sft-merged
data:
  train: /mnt/tasks/shopping/train.jsonl
  validation: /mnt/tasks/shopping/validation.jsonl
  test: /mnt/tasks/shopping/tasks.jsonl
```

`root` 相对仓库根目录解析。`base`、`source` 和 `data` 的相对路径从场景的 `root` 解析，绝对路径直接使用。单次实验也可以用 `--config` 指定带有 `scene: shopping` 的实验 YAML，覆盖上述字段。更换已冻结的模型或题单请使用新系列。先运行 `dry-run` 核对最终路径。

### 4. 启动购物模拟器

在单独的终端进入 Shopping GRPO 目录，启动模拟器并保持运行。

```bash
bash scripts/start_environment.sh
```

默认访问 `http://127.0.0.1:5700`。模拟器使用只读 SQLite 商品索引。Model-RSI 直接加载本地学生模型，无需另启 8000 端口的推理服务。常规训练状态保存在文件中，无需独立数据库服务。

## 运行 Shopping

以下命令均在 Model-RSI 仓库根目录执行。

### 1. 检查配置

```bash
bash scripts/server.sh loop shopping check
bash scripts/server.sh loop shopping dry-run
bash scripts/server.sh test
```

`check` 核对题单、源代码和模型文件。`dry-run` 还会显示生效参数、父模型、种子和输出路径。两者都不加载模型权重，也不验证模拟器连通性。完整测试套件需要 Shopping 源码和训练依赖。

### 2. 小规模探测

> [!IMPORTANT]
> Shopping 教师目前通过 HTTPS 调用 DeepSeek。会发送训练题需求、可见页面、工具动作、失败类别及同题参考动作。请先确认数据可以发给外部服务。API 密钥在交互终端隐藏输入，不写入 YAML 或命令行。

```bash
# 真实执行 3 道训练题，最多请求教师 3 次，不训练、不晋级
bash scripts/server.sh loop shopping probe --limit 3 --allow-calls 3
```

`probe` 输出到 `../rsi-workspace/runs/probes/shopping/<系列>/sample-*/`。若中断，请按终端打印的目录名加 `--resume-probe` 恢复。直接重新执行 `probe` 会创建新的探测目录。

### 3. 正式训练

```bash
# 开始一轮。未指定授权额度时，先完成初采，在需要付费诊断时暂停
bash scripts/server.sh loop shopping run --rounds 1

# 在交互终端输入本轮允许的调用总数，复用已保存的初采
read -r -p '本轮教师调用上限 ' MAX_CALLS
bash scripts/server.sh loop shopping run --rounds 1 --allow-calls "$MAX_CALLS"
```

当可诊断错题数超过上限时，程序会在派发前暂停，保留已提交的初采。每道入选错题最多请求一次，已登记但回执不明的请求不自动重发。上限按调用次数计算，费用取决于实际 token 用量。若首条命令已完成整轮，请先用 `status` 查看状态，再决定是否继续。

**一次迭代与一个 epoch 不同。** `--rounds 1` 包含一次采样、纠正、训练和晋级决策。Shopping 默认在当轮固定数据上训练 **3 个 epoch**。多轮可用 `--rounds N` 或 `--until-stop`，二者互斥。多轮运行时，`--allow-calls` 对**每一轮**生效，教师阶段仍需交互输入凭据。

## 参数与配比

Shopping 默认使用单卡、全局批次 8、微批次 1、LoRA rank 16、alpha 32、恒定学习率 `2e-5`，序列上限 24,576 tokens。初采温度为 0.6，学生续写和评测温度为 0。教师预设开启思考，并发 8。

配置按通用、场景、实验、命令行的顺序逐层覆盖。未指定的训练选项由 [Settings](rsi/training/iterative.py) 补齐。运行前用 `dry-run` 查看完整生效值。

| 配置文件 | 主要参数 |
|---|---|
| [通用配置](configs/iterative.yaml) | 随机种子、解码、晋级和停止条件 |
| [Shopping](configs/scenes/shopping.yaml) | 题单、底座、模拟器、上下文长度、训练轮数和数据配比 |
| [DeepSeek](configs/teachers/deepseek.yaml) | 教师模型、思考模式、并发、输出上限与超时 |
| [20% 配比实验](configs/experiments/shopping_p20.yaml) | 独立系列和差异参数 |
| [Countdown](configs/scenes/countdown.yaml) | 算术题单、模型、参考纠正和训练参数 |

### 直接成功样本怎么加入

`direct_success_ratio` 是**初采直接成功样本占最终训练文件的目标条数比例**，取值范围为 `0 ≤ p < 1`。保留全部纠正成功样本。纠正成功有 `R` 条时，计划加入的直接成功条数为 `R × p / (1 − p)`，四舍五入取整。

| 目标比例 | 纠正成功 | 加入直接成功 | 合计 |
|---:|---:|---:|---:|
| 0%（默认） | 128 | 0 | 128 |
| 20% | 128 | 32 | 160 |
| 50% | 128 | 128 | 256 |

按种子和题号确定抽取顺序，每题最多入库一次。候选不足时只取现有数据，纠正成功为零时跳过训练。直接成功轨迹监督全部助手动作。超过长度上限的样本整条隔离，编码后的实际配比记在 `decision.json` 的 `trained_mix` 中。

### 新建一个对照实验

```yaml
scene: shopping
series: teacher-p20
direct_success_ratio: 0.2
```

```bash
bash scripts/server.sh loop shopping dry-run --config configs/experiments/shopping_p20.yaml
bash scripts/server.sh loop shopping status --series teacher-p20
```

启动时将 `dry-run` 换成 `run` 并按需要提供调用上限。更改已冻结的配比、题单、底座或训练参数时请更换系列名。若只想在同一批已有轨迹上调整配比，可参考[历史错例复用实验](docs/TEACHER_SFT.md)。

<details>
<summary>已有历史实验目录时使用 repairs</summary>

`repairs` 依赖历史 Shopping 初采、实验协议和纠正成功数据。原实验配置见 [shopping_teacher.yaml](configs/shopping_teacher.yaml)。常规迭代的教师参数在 [deepseek.yaml](configs/teachers/deepseek.yaml) 中单独维护。

```bash
# 查询原实验
bash scripts/server.sh repairs status

# 只组装训练文件，不调用教师，不启动训练
bash scripts/server.sh repairs mix --experiment compare20 --direct-success-ratio 0.2
bash scripts/server.sh repairs status --experiment compare20

# 从 R00 训练该实验，并在两套题上评测最终候选
bash scripts/server.sh repairs run --experiment compare20
```

省略比例与显式传 `0` 默认都指向原纠正数据。派生实验使用独立目录，已有名称会核对冻结配比。已完成的原实验会核对数据和权重，复用结果。

</details>

## 运行 Countdown

该场景从 [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) 开始，使用[固定版本的 Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4) 生成三份题单。训练题预先生成一条可行解。学生失败后，通过共同前缀找到首次动作分歧，提供一步参考动作，由学生续写。直接成功和纠正成功样本全部入库，每轮训练 1 个 epoch。

准备好 [Model-RSI 训练环境](#训练环境) 后，在仓库根目录执行以下命令。默认将资源放在 `../rsi-workspace/`。已指定外部路径时，将下面的变量改为实际位置。已有同版本模型和三份题单时直接执行 `check`。

```bash
CORPUS="$PWD/../rsi-workspace/datasets/countdown"
BASE="$PWD/../rsi-workspace/models/Qwen2.5-1.5B"
mkdir -p "$CORPUS"
../rsi-env/.venv/bin/hf download Qwen/Qwen2.5-1.5B --local-dir "$BASE"

../rsi-env/.venv/bin/hf download Jiayi-Pan/Countdown-Tasks-3to4 \
  data/train-00000-of-00001.parquet --repo-type dataset \
  --revision 408f70d177020686d34a56bba5952feb45aaaee4 \
  --local-dir "$CORPUS"

bash scripts/server.sh module scripts.data.prepare_iterative_countdown \
  --source "$CORPUS/data/train-00000-of-00001.parquet" --output "$CORPUS/iterative"
bash scripts/server.sh loop countdown check
bash scripts/server.sh loop countdown dry-run
```

准备脚本核对原始语料摘要后导出 800/200/200 题。下列命令会实际使用 GPU，无需 Shopping 模拟器和 DeepSeek。

```bash
bash scripts/server.sh loop countdown probe --limit 3
bash scripts/server.sh loop countdown run --rounds 1
```

## 恢复与排错

### 查看进度与产物

```bash
bash scripts/server.sh status
bash scripts/server.sh loop shopping status
bash scripts/server.sh loop shopping status --series teacher-p20
```

常规迭代目录为 `../rsi-workspace/runs/iterative/<scene>/<series>/`。Shopping 默认系列为 `teacher`，Countdown 为 `main`。以下以 Shopping 第一轮为例。

| 路径 | 内容 |
|---|---|
| `protocol.json`、`state.json` | 生效配置、题单摘要、底座文件信息、当前 Best 和运行阶段 |
| `r001/train/tasks/` | 按题保存的原始学生轨迹和初采结果 |
| `r001/train/teacher/`、`r001/train/repaired/` | 教师请求记录、诊断、回放结果和纠正分支 |
| `r001/train/mix.json`、`r001/train/train.jsonl` | 样本来源、配比、当轮唯一 SFT 输入 |
| `r001/fit/masks.json`、`r001/fit/adapter/` | 掩码统计、超长记录、最终 LoRA 适配器 |
| `r001/validation/`、`r001/decision.json` | 逐题评测、晋级决定和实际训练统计 |
| `rNNN/test/` | 送验版本的独立验收结果 |
| `merge/run.log` | 最终合并及离线重载日志 |
| `rsi-final-merged/` | 已验收的完整模型、分词器或处理器、来源与文件校验清单 |

每轮从当前 Best 权重开始，重新建立优化器。使用适配器时需要配套的原始完整底座。多个系列独立保存结果，避免并发写入同一系列。

### 验收通过后导出完整模型

Shopping 和 Countdown 常规迭代在独立验收通过后自动执行一次 Merge。系统把固定底座和通过验收的 Best LoRA 合并到系列目录下的 `rsi-final-merged/`，保留原始权重。若通过的是 R00，直接复用已有完整底座。用 `status` 查看 `final_model`，部署时加载该路径即可。

```bash
bash scripts/server.sh loop shopping status --series teacher
# 导出失败后单独重试，已有成品时只校验，不重新采样、训练或验收
bash scripts/server.sh loop shopping merge --series teacher
```

若原运行使用了实验 YAML，请沿用相同的 `--config`。合并在 CPU 上执行，需要容纳完整模型的内存和磁盘空间。独立 `repairs` 实验只生成对照结果，不触发正式导出。

### 常见问题

| 现象 | 处理方式 |
|---|---|
| 模拟器连不上 | 检查 5700 端口、商品索引和 `environment.base_url` |
| 找不到 `shopping_grpo` | 检查 Shopping 场景的 `root` 和 `source: src`，确认外部项目版本包含对应模块 |
| 找不到 verl 训练入口 | 检查 `third_party/verl/verl/trainer/sft_trainer.py`，使用 `scripts/server.sh` 启动 |
| 采样或诊断中断 | 保留原目录，用相同系列、配置与授权上限重新执行。不要删除教师请求记录 |
| 训练中断 | 在最终适配器导出前中断时，从该轮父权重重新训练。已提交的采样与纠正结果会复用 |
| 连续未晋级后暂停 | 查看最近的 `decision.json`，确认后在原命令添加 `--resume-stalled` |
| 多卡批次报错 | 全局批次需能被节点数、每节点卡数和微批次的乘积整除 |

训练器提供单机多卡和多节点 `torchrun` 参数。多节点需要共享路径并设置 `NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT`。目前完整流程在单机单卡上验证，多机编排尚未端到端验证。

## 代码导航

| 模块 | 职责 |
|---|---|
| [启动脚本](scripts/server.sh) · [配置加载](rsi/loop/config.py) · [状态查询](rsi/loop/status.py) | 解析参数、预览配置、发现实验系列 |
| [迭代控制](rsi/loop/controller.py) · [采样引擎](rsi/loop/engine.py) | 选择 Best、执行任务、训练与提交决定 |
| [教师调度](rsi/loop/teacher_round.py) · [首错诊断](rsi/correction/shopping_teacher.py) · [回放](rsi/correction/replay.py) | 筛选错例、构造教师请求、注入动作和学生续写 |
| [样本配比](rsi/loop/mixture.py) · [掩码构造](rsi/training/iterative.py) · [verl 训练](rsi/training/iterative_worker.py) | 生成训练文件、监督指定动作、导出适配器 |
| [晋级判定](rsi/evaluation/promotion.py) · [场景接口](rsi/tasks/base.py) | 比较同一题单，定义新场景需要实现的能力 |

更多细节见[迭代操作指南](docs/ITERATIVE.md)、[教师纠正实验](docs/TEACHER_SFT.md)和[文档目录](docs/README.md)。

## 数据与许可

运行产物可能包含原始任务、购物页面、教师回复和模型权重。公开仓库前请逐项检查提交清单，排除凭据、私有题单、虚拟环境、运行目录、日志及本地归档。数据、模型与第三方代码的使用和分发请遵循各上游项目的许可。仓库内保留了 [verl 的许可文件](third_party/verl/LICENSE)。
