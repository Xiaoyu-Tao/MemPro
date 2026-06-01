# AgenticMemCast vs MemCast 实验分析

## 实验设置

- 测试样本数：30
- 数据集数：10
- 协变量：none
- 任务覆盖：
  - 长期预测：ETTh1, ETTm1, WindyPower, SunnyPower, MOPEX
  - 短期预测：NP, PJM, BE, FR, DE

## 结论概览

从整体结果看，AgenticMemCast 在 10 个数据集上都取得了更优的 MSE，说明多轮检索与分阶段 reasoning 的设计确实带来了稳定收益。

更细一点说：

- 在所有数据集上，AgenticMemCast 的 MSE 都优于 MemCast。
- 在多数数据集上，AgenticMemCast 的 MAE 和 RMSE 也同时更低。
- 提升在高波动、强非平稳、外部驱动更强的数据集上更明显，例如 WindyPower、MOPEX、PJM、FR、BE。
- 在相对平滑或更容易预测的数据集上，收益较小，例如 ETTh1、ETTm1、SunnyPower。

## 逐数据集观察

### 长期预测

#### ETTh1

- AgenticMemCast: MSE 7.868, MAE 2.112, RMSE 2.555
- MemCast: MSE 8.153, MAE 2.173, RMSE 2.610

这是一个稳定但幅度不大的提升，说明 agentic 机制在标准长预测任务上是有效的，但不会带来夸张的增益。

#### ETTm1

- AgenticMemCast: MSE 3.907, MAE 1.537, RMSE 1.850
- MemCast: MSE 3.945, MAE 1.552, RMSE 1.835

这里两者非常接近。AgenticMemCast 在 MSE 和 MAE 上略优，RMSE 仅有轻微波动，说明整体误差分布已经比较稳定。

#### WindyPower

- AgenticMemCast: MSE 2090.892, MAE 32.401, RMSE 41.056
- MemCast: MSE 2456.587, MAE 37.115, RMSE 46.352

提升很明显。风电数据通常具有显著的波动性和 regime shift，说明多轮 reasoning 和多次检索在识别复杂状态变化时更有帮助。

#### SunnyPower

- AgenticMemCast: MSE 31.978, MAE 2.755, RMSE 5.150
- MemCast: MSE 32.603, MAE 2.676, RMSE 5.167

整体非常接近，AgenticMemCast 在 MSE 和 RMSE 上略优，但 MAE 不是最优。这个结果说明在较容易的样本上，更复杂的 reasoning 不一定带来全面提升。

#### MOPEX

- AgenticMemCast: MSE 9.446, MAE 1.853, RMSE 2.426
- MemCast: MSE 25.319, MAE 2.570, RMSE 3.120

这是非常显著的提升，表明 AgenticMemCast 对非平稳性更强、模式更复杂的序列更有优势。

### 短期预测

#### NP

- AgenticMemCast: MSE 28.679, MAE 3.651, RMSE 4.286
- MemCast: MSE 56.134, MAE 4.652, RMSE 5.510

AgenticMemCast 将误差压低了一半左右，说明多轮 reasoning 在短期电价预测中也能有效帮助模型抓住局部结构与外生驱动。

#### PJM

- AgenticMemCast: MSE 43.486, MAE 4.539, RMSE 5.825
- MemCast: MSE 99.100, MAE 7.120, RMSE 9.086

提升非常明显。PJM 的价格波动通常更剧烈，AgenticMemCast 在这类任务中表现出较强的鲁棒性。

#### BE

- AgenticMemCast: MSE 73.977, MAE 5.806, RMSE 7.286
- MemCast: MSE 109.879, MAE 7.854, RMSE 9.636

AgenticMemCast 在三项指标上都明显更优，说明其检索到的历史经验和分阶段 reasoning 对该任务有明显帮助。

#### FR

- AgenticMemCast: MSE 30.724, MAE 3.949, RMSE 4.744
- MemCast: MSE 56.325, MAE 5.658, RMSE 6.967

AgenticMemCast 的优势很清楚，说明其更适合处理这类具有跳变和局部非线性特征的数据。

#### DE

- AgenticMemCast: MSE 72.947, MAE 5.891, RMSE 7.068
- MemCast: MSE 81.802, MAE 6.671, RMSE 8.229

AgenticMemCast 同样优于 MemCast，但优势幅度相较 PJM 和 FR 略小，说明数据难度和可预测性也会影响 agentic 机制的收益大小。

## 方法层面的解释

AgenticMemCast 的提升主要来自三个方面：

1. **多轮 reasoning**
   - 不把所有判断一次性塞给模型
   - 先诊断模式，再形成假设，再验证约束
   - 最后一轮专门负责输出最终数值

2. **多次检索**
   - cosine 和 DTW 两路检索并行提供参考
   - 更容易找到形态相近或状态相近的历史样例

3. **更强的输出约束**
   - 最后一轮只负责收口到完整预测
   - 减少了“只写 reasoning 不输出 answer”或“输出不完整”的概率

## 结果解读

这组实验说明，AgenticMemCast 的优势不是偶然的，而是具有一致性的：

- 在全部 10 个数据集上，MSE 都优于 MemCast
- 在波动大、非平稳性强、外部驱动更明显的任务上，收益更明显
- 在相对简单的数据集上，提升会变小，说明 agentic 机制不是无条件地越复杂越好

这说明多轮检索与分阶段 reasoning 对复杂时间序列预测是有效的，尤其适用于需要结合历史模式、局部约束和经验知识的场景。

## 小结

总体上，AgenticMemCast 相比 MemCast 表现出更强的稳定性和更好的预测精度。  
它的优势主要体现在复杂数据集和高波动任务上，而在较容易的数据集上则表现为小幅稳定提升。  
这与其设计目标一致：通过多轮 reasoning 和多次检索，让模型在输出最终预测前先“想清楚”当前序列所处的状态与约束。
