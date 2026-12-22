# Shopping 教师单步纠正实验

当前独立入口为 `bash scripts/server.sh repairs`，历史实验参数见 [shopping_teacher.yaml](../configs/shopping_teacher.yaml)。请用 [deepseek.yaml](../configs/teachers/deepseek.yaml) 调整常规 Shopping 教师参数，保留历史参数供复核。该实验使用已有训练错例，训练后无条件评测同一候选的 Validation-200 和 Final-200 Clean。它与已暂停的 `main` 系列隔离，保留原始题单、原始权重与晋级记录。

## 在同一批纠正数据上比较配比

```bash
# 未传比例或显式传 0 时核对并复用原来的 128 条数据，非零配比只组装数据
bash scripts/server.sh repairs mix
bash scripts/server.sh repairs mix --direct-success-ratio 0.2
bash scripts/server.sh repairs status --direct-success-ratio 0.2

# 以下命令会正式训练并执行两套评测
bash scripts/server.sh repairs run --direct-success-ratio 0.2
```

`mix`、`run`、`status` 统一使用相同的目录规则。省略比例和显式传 `0` 等价。原实验已完成时，`run` 校验数据和权重后直接复用报告。非零比例可以指定独立名字，例如 `repairs mix --experiment compare20 --direct-success-ratio 0.2`。后续用 `repairs status --experiment compare20` 或 `repairs run --experiment compare20` 即可复用冻结比例。若未指定名字，非零比例沿用历史目录规则。例如 20% 对应 `../rsi-workspace/runs/studies/shopping/teacher-step-sft3-direct-0p2/`。不带比例的 `run` 和 `status` 仍操作原实验，原实验只训练纠正成功样本。派生实验直接复用已生成的纠正成功行，不重发教师请求、不重新生成学生轨迹。初始模型、种子和 3 个 epoch 与原实验一致，增加样本会增加优化步数。

直接成功候选仅取 R01 至 R04 的训练初采。先排除 175 道进入教师清单的题，其余题每题保留最早一次严格成功记录。按种子和题号排序后无放回抽取。所有比例下的纠正样本及其掩码完全相同。训练条数、候选数量、入选题号、轨迹路径和摘要见 `train/mix.json`，编码隔离超长样本后的实际占比见 `report.json` 的 `trained_mix`。

| 目标直接成功占比 | 纠正成功 | 加入直接成功 | 最终条数 |
|---|---:|---:|---:|
| 0% | 128 | 0 | 128 |
| 20% | 128 | 32 | 160 |
| 50% | 128 | 128 | 256 |

新一轮全量采样请用 [Shopping 常规迭代](ITERATIVE.md)。常规迭代只取当轮轨迹。

## 原实验如何运行

在保留原始采样结果的 Linux 机器上，从 Model-RSI 仓库根目录执行。

```bash
# 从历史训练题提取错例，冻结来源。不会调用教师或模型。
bash scripts/server.sh repairs prepare

# 查看各阶段提交的进度和结果。
bash scripts/server.sh repairs status
```

教师阶段的命令为 `bash scripts/server.sh repairs diagnose --allow-calls N`。N 是该实验已批准的调用总上限，含已发送请求。已完成的采集可直接复用。新实验的付费采集需要单独授权。凭据只从交互终端隐藏读取。脚本先登记每个请求再发送，已登记、回执不明、输出无效均不会自动重发。运行期间不要删除或更改请求目录。

教师采集完成后，`bash scripts/server.sh repairs run` 启动真实回放、训练和评测。依赖 5700 端口的 Shopping 模拟器，学生由 Transformers 在本机加载。可在 tmux 内执行。重新执行该命令会复用已提交的分支、已导出的候选和已完成的评测。训练若在最终导出前中断，将从 R00 重训。调整数据来源、教师提示或训练配置时，应更改配置中的实验名，避免混用结果。

## 数据流和筛选规则

1. 只读取 `main/r001` 到 `main/r004` 下的 `train/tasks/*/sample.json` 和初采是否成功的标记。核对题号、随机种子、父模型和来源摘要。排除无法判分的初采。同题多次失败时，优先被拒动作最少的轨迹，再按轮次从早到晚选择。筛选不看历史修复是否成功。
2. 教师输入仅包含用户需求、学生每一步可见页面和工具参数、失败类别、工具签名及同题已有成功示范动作。教师需要给出首个有证据的错误动作、错误原因、可核对的原文证据和一个替换动作。首错位置是模型判断，购买成功只能验证纠正后的任务结果。
3. 重新建立环境，逐步重放原前缀，核对可见页面，执行一次替换动作。若纠正已完成购买，直接判分。否则由 R00 在新环境反馈上贪心续写一次。无法对齐、无动作、判分不通过的样本均跳过。不会回退到共同前缀定位、复用旧修复结果或再次请求教师。
4. 只对严格 `gold_purchase` 成功的分支训练。原有的 `supervise_from_step` 掩码保留，监督范围为教师纠正动作和学生余下动作。系统、需求、工具观察、正确前缀、教师理由和旧失败后缀不计算损失。
5. R00 是已合并的冷启动模型。新 LoRA 使用固定数据训练 3 个 epoch，沿用原学习率、批次和最大长度，只导出最后一个候选。在两套固定评测题上分别独立执行一次，无教师提示和纠正。晋级与验收结果分开报告，均不写回原系列。

## 文件位置

服务器实验根目录为 `../rsi-workspace/runs/studies/shopping/teacher-step-sft3/`。

| 文件 | 用途 |
|---|---|
| `protocol.json`、`selection.json` | 来源、实验设置、错例清单和摘要。原始配置中保留来源的采样方式，实际干预由实验字段 `repair=teacher_step` 指定 |
| `teacher/<task_id>/` | 请求标记、回复、有效诊断和证据 |
| `train/tasks/<task_id>/` | 纠正后的真实环境轨迹及入库判断 |
| `train/train.jsonl`、`train/summary.json` | 唯一训练输入、纠正位置和统计 |
| `fit/masks.json`、`fit/run.log`、`fit/adapter/` | 掩码审计、训练日志、最终 LoRA |
| `validation/`、`test/` | 相同候选的两次评测 |
| `report.json` | 与 R00 对比的结果、候选摘要和验收结论 |

代码入口见 [实验调度](../rsi/loop/repair_study.py)、[错例筛选](../rsi/correction/failed_sources.py)、[教师提示与解析](../rsi/correction/shopping_teacher.py)、[回放](../rsi/tasks/shopping/adapter.py)。
