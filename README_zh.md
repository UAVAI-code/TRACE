# TRACE 高光谱可信评估 demo

本 demo 将已经提取并完成参考标准化的光谱、材料、空间证据输入冻结模型，计算整图 Trust、估计误差风险、空间材料信息损失风险，以及区域联合风险。
它包含一个 DC1 场景的五种空间安排、整体和区域模型各三组冻结参数，以及概率校准参数。

## 运行

需要 Python 3.10–3.13。进入本目录后执行：

```bash
python -m pip install -r requirements.txt
python demo.py
python verify_demo.py
```

结果保存到当前工作目录下的 `outputs/results.json`、`outputs/results.csv`。
JSON 提供 0.01、0.02、0.05 三个整图误差限值下的概率；终端和 CSV 默认展示 0.02。

也可以安装为 Python 包，从任意工作目录调用：

```bash
python -m pip install .
trace-hsi-demo --output results
trace-hsi-verify
```

`python -m trace_hsi` 与 `trace-hsi-demo` 等价。
模型和示例数据随软件包安装，无须下载原始数据、安装 PyTorch 或使用 GPU。

## 输出含义

- `trust`：整图总丰度误差不超过指定限值的概率。
- `estimation_risk`：估计误差超过对应限值的概率。
- `spatial_loss_risk`：空间混合或模糊造成的材料比例变化超过对应限值的概率。
- `expected_joint_failure_area`：两类区域误差均超过限值的预期面积比例。
- `expected_joint_qualified_area`：两类区域误差均未超过限值的预期面积比例。
- `pooled_product_joint_failure_area`：分别汇总两类区域分布后相乘得到的对照；先在每个模型内计算，再平均各模型的结果。

三项整图概率对应不同事件，不要求相加等于一。
区域联合风险表示预期面积比例，不是“图中至少有一个区域失效”的概率。
整图证据来自完整观测，区域证据分别来自各区域，两者不可用简单平均互相替代。

区域的两个误差限值可分别选择 0.01、0.02 或 0.05，例如：

```bash
python demo.py --estimation-tolerance 0.01 --spatial-tolerance 0.05 --output results
```

## 数据、源码和自检

主要源码在 `trace_hsi/`；唯一示例数据在 `trace_hsi/assets/data/example_evidence.npz`；权重和校准参数在 `trace_hsi/assets/weights/`。
数据字段、维度和五种安排见 [数据说明](trace_hsi/assets/data/README.md)。

```bash
python verify_demo.py
python -m unittest discover -s tests -v
```

自检核对文件散列、原冻结实现的数值参照、概率范围与单调性、区域联合表及有限网格上的概率一致性。
回归测试另验证区域配对、模型集成顺序、不等面积区域和无效输入。

当前版本仅提供预提取证据到概率输出的推理流程。
五种安排来自同一个场景，用于演示区域信息的作用；不代表五个独立测试场景，也不能用于估计方法的整体准确率。
原始高光谱立方体、丰度真值、训练数据、其他字典折和完整实验不随本包提供。
自定义输入需要遵循相同的证据构造和参考标准化；本包不直接接受原始高光谱图像。

代码、冻结参数和派生示例数据采用 MIT 许可证。第三方来源及其原有版权声明见 `THIRD_PARTY_NOTICES.md`。
