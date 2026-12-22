# 项目文档

| 当前操作 | 入口 |
|---|---|
| 运行、预览、恢复和晋级 | [常规 SFT 迭代](ITERATIVE.md) |
| 复用历史错例、调整成功数据占比 | [教师单步纠正实验](TEACHER_SFT.md) |
| 指定外部模型与数据集 | [路径配置](../README.md#3-指定模型和题单位置) |
| 查询纠正实验的模型结果 | [实验结果](../README.md#实验结果) |
| 查命令与源码 | [项目首页](../README.md) |

常规训练将结果写到 `../rsi-workspace/runs/iterative/<场景>/<系列>/`，复用历史错例的独立实验写到 `../rsi-workspace/runs/studies/shopping/`。运行数据和日志保存在训练机器上。
