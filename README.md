# ACAC-Sync

ACAC-Sync 是面向三人共享厨房的多智能体强化学习方法。三名厨师并行完成主菜、配菜和送餐工序。普通订单由一名厨师卸锅。联合订单要求两名厨师在锅的左右操作位同一步交互，第三名厨师可继续备餐或送餐。三人使用相同的动作接口。

## 方法流程

1. **开局分工**。分工网络根据三名厨师的初始坐标为六种角色排列打分，确定开局时谁负责主菜、配菜和送餐。
2. **异步决策**。每名厨师在自己的决策点结合厨房观测与历史预测队友是否即将到位，再从 18 项动作中采样。宏动作执行器将工位任务转为逐步移动和交互，环境在每步统一处理三人的动作。
3. **集中训练**。集中 Critic 聚合三名厨师的有效决策历史，估计团队价值。策略以送餐、工序进展和时间成本等构成的团队回报更新，执行时各厨师独立作出决策。

## 代码与评估

| 目录 | 内容 |
| --- | --- |
| [policy](reproduction/acac_sync/policy/) | 到位预测、动作评分与开局分工网络。 |
| [macro_actions](reproduction/acac_sync/macro_actions/) | 6 个原始动作、11 个工位选项和 1 个连续切菜选项。 |
| [training](reproduction/acac_sync/training/) | 团队训练奖励与工序进展的计算。 |
| [evaluation](reproduction/acac_sync/evaluation/) | 从每局终局 `info["metrics"]` 聚合四项运行指标。 |

[HuCooked 环境子模块](https://github.com/rain-xhy/hucooked/tree/de37e0818c2e76311e105ab8689e5162bd84133f) 提供三人厨房规则、状态与渲染。课程评估使用 13,162,308 步的 ACAC-Sync 权重。两个条件使用同一布局，每局 300 步，每份送达订单计 20 分。

| 连续混合订单条件 | 局数 | 平均出餐数 | 平均团队得分 | 同步成功率 | 平均同步等待步数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 标准开局 | 96 | 21.00 | 420.00 | 30.05% | 25.51 |
| 开局站位扰动 | 96 | 20.49 | 409.79 | 28.24% | 25.16 |

同步成功率为整组成功双人卸锅次数除以合格尝试步数。等待步数按局统计联合菜已煮熟、装配主菜槽有空位且该步未成功卸锅的步数。[评估汇总 CSV](reproduction/acac_sync/results/mixed_orders_summary.csv)另含不同种子上的参考评估。

## 运行画面

下列截图取自同一局 ACAC-Sync 运行，种子为 `43605504`。第 20 步两名厨师同步卸锅，第三名厨师把配菜放上切菜台。第 300 步共交付 21 份餐，获得 420 分。

| 输入 | 中间处理 | 输出 |
| --- | --- | --- |
| [初始厨房和订单](reproduction/acac_sync/demo/input.png) | [同步卸锅和并行备料](reproduction/acac_sync/demo/processing.png) | [出餐和最终得分](reproduction/acac_sync/demo/output.png) |

[三人共享厨房回放 MP4](reproduction/acac_sync/demo/shared_kitchen_replay.mp4)由环境内置规则队伍生成，用于展示游戏工序。小组的 [Unity 3D 回放器](https://github.com/LynxPeng/Better-replay-frontend-of-overcook-ai/tree/dc3a7f41c64a22e893d18504c7064d569337bbf4)可在对应子模块查看。

## 技术来源

异步 Actor–Critic 的训练框架引用 Jung 等人（ICML 2025）的工作，策略模块依赖其公开实现。[论文](https://proceedings.mlr.press/v267/jung25a.html) · [作者代码](https://github.com/LGAI-Research/acac)
