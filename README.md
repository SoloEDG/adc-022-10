# 可审计差分隐私训练执行台 · adc-022

Python 3.9.6 + NumPy 2.0.2，CPU，多进程真实 spawn。工程把 DP-SGD 的
抽样、逐样本梯度、跨参数裁剪、噪声、优化器提交和隐私账本拆成显式阶段，
并提供可独立对照的参考实现。

```sh
make check     # 编译检查 + unittest（含真实 2 进程）
make demo      # 8 步训练、保存检查点并审计
make bench     # 同语义负载基准（JSON）
```

```sh
python3 -m dptrain train --steps 8 --batch 64 --workers 1 --chunks 0 \
    --sigma 0.1 --clip 1.0 --lr 0.5 --seed 7 --save /tmp/dp.npz
python3 -m dptrain audit --checkpoint /tmp/dp.npz --delta 1e-5
python3 -m dptrain epsilon --q 0.125 --sigma 0.1 --steps 8 --delta 1e-5
```

## 训练语义

每个逻辑步是一单位隐私消耗。步内每条记录有一个显式身份
`(step, epoch, local_step, record, slot)`；物理微批只改变执行切分，不改变
样本集合与身份。当前采样器是“打乱后切批”的固定批采样，最后一批可能偏短。

逐样本梯度是固定布局的 float64 向量（权重矩阵按行展开，再接偏置）。默认
（全局）语义下跨参数范数取整个向量的 L2 范数，裁剪系数为 `min(1, C/||g||)`，
逻辑步贡献为被裁剪样本梯度的均值。噪声按 `(seed, key)` 地址生成，同一 key 的
同一参数位置在任意分片布局下取值相同。

账户按 Poisson 采样高斯机制的整数阶 RDP 计算，`epsilon` 取各阶
`rho*steps + log(1/delta)/(alpha-1)` 的最小值；`epsilon` 是已记账步数的函数。

### 分组裁剪与加噪

业务要求权重矩阵与偏置列各自设上限（`--clip-w`、`--clip-b`），避免偏置的少量
大幅更新挤占权重矩阵的裁剪预算。只要给出任一 `--clip-*`，引擎即切换到分组
语义（见 `dptrain/groups.py`）：

* 每个参数组各自计算逐样本范数 `||g_g||`，用各自的 `clip_g` 求
  `min(1, clip_g/||g_g||)`；两组互不影响。
* 每个组在逻辑步内**恰好**生成一个 keyed 噪声向量，按组内灵敏度
  `clip_g / batch` 缩放后加到该组均值上。噪声在协调者处只加一次。
* 分片只切执行，不切隐私单元：组若跨多个分片，各分片只上报本片的部分平方
  范数，协调者先跨片求和再开方，得到每组一个裁剪系数；组贡献也先在协调者处
  重组再裁剪/加噪。一个组绝不会被拆成多份各自裁剪或各自加噪，因此该组敏感度
  不会被放大。
* 账户按组记账：每次逻辑步对每个组各记一次释放。总 `epsilon` 默认按实际发布
  口径把两组的 RDP 曲线逐阶相加后再转换（`--release-convention rdp`）；也可
  选 `epsilon_sum` 作为基本的 epsilon 相加上界。两种口径都可由
  `dptrain/reference.py::group_epsilon_decimal` 的 Decimal 高精度实现独立复核。

```sh
python3 -m dptrain train --steps 8 --batch 64 --workers 1 --chunks 0 \
    --sigma 0.1 --clip 1.0 --clip-w 1.0 --clip-b 0.1 --lr 0.5 --seed 7
python3 -m dptrain train-ipc --steps 8 --workers 3 --beta 0.9 \
    --sigma 0.1 --clip 1.0 --clip-w 1.0 --clip-b 0.1 --seed 7
```

单进程、2 分片、3 分片的单步更新差不超过 `1e-12`；每组在一次更新中的合计
贡献不超过该组上限（容差 `1e-12`）；总 `epsilon` 与按组释放的高精度参照差
不超过 `1e-6`。这些约束由 `tests/test_groups.py` 覆盖。

## 模块与所有权

| 模块 | 职责 | 状态 |
|---|---|---|
| `plan` | 逻辑步样本集合与身份 | 采样游标/epoch |
| `grads` | 线性模型前向、逐样本反向 | 参数只读 |
| `groups` | 参数分组（权重/偏置）与组级范数、裁剪、噪声 | 无 |
| `norms` | 跨参数范数与裁剪系数 | 无 |
| `clip` | 裁剪、物理微批累积 | 逻辑步暂存 |
| `noise` | 按地址生成噪声 | 无（由 key 决定） |
| `merge` | 跨进程贡献汇合 | 步骤版本 |
| `commit` | 动量与参数更新 | 模型版本 |
| `account` | RDP 入账与报告 | 账本 |
| `state` | 检查点持久化 | 快照版本 |

各模块只通过公开函数/不可变消息交接，CLI 与测试是调用方。真实 2 进程路径
由 `--workers 2`（数据并行）或 `--mode shard --workers 2`（参数分片）触发。

## 数据与数值

合成数据由固定教师模型生成，不含现实个人数据。所有数值为 float64；参考实现
用中心差分和 Decimal 高精度 RDP 独立复算。多进程汇合的浮点求和允许末位差异，
测试以显式误差上界对照。

源码原创，MIT 许可。

## 真实多进程引擎（v2 重建中）

`dptrain/process_engine.py` 提供第二套执行路径：每个 worker 是独立进程，
通过管道持有自己的参数分片与优化器状态；一个逻辑步分两阶段（局部平方范数
收集、prepare/publish 两阶段提交），消息带步骤版本，协调者可淘汰陈旧回复、
在 worker 被杀后从最后已提交状态重启整组。检查点 v2 保存完整参数/动量/分片
与采样状态。

```sh
python3 -m dptrain train-ipc --steps 8 --batch 64 --workers 3 --beta 0.9 \
    --sigma 0.1 --clip 1.0 --seed 7
python3 -m dptrain train-ipc --steps 4 --workers 2 --kill-at 2 0   # 注入 worker 崩溃
```

该路径正处于重建期：它是后续 12 题的冻结基线候选，尚未冻结；旧的单进程
`train` 路径保留用于对照与回归。
