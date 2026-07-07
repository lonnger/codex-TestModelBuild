# 高级纯 Python GBDT 时间序列预测项目

这是一个工程型数学建模项目：用纯 Python 标准库实现时间序列预测流程，并从零实现 CART 回归树与 GBDT 回归模型。项目不依赖 `numpy`、`pandas`、`sklearn` 或 `matplotlib`。

## 项目结构

```text
model.py                 命令行入口
configs/default.json     训练参数与输出目录配置
src/                     模块化源码
outputs/latest/          新版模型输出结果
```

## 运行

```powershell
python model.py
python model.py train
python model.py predict
python model.py explain
```

默认会执行训练流程，并输出：

- `outputs/latest/dataset.csv`：模拟业务数据和外部变量
- `outputs/latest/predictions.csv`：测试集真实值和各模型预测值
- `outputs/latest/metrics.csv`：LastValue、Ridge、GBDT 指标对比
- `outputs/latest/report.md`：中文建模报告
- `outputs/latest/forecast.svg`：预测曲线图
- `outputs/latest/feature_importance.svg`：特征重要性图
- `outputs/latest/model.json`：保存的 GBDT 树结构和岭回归参数

## 模型原理

GBDT 的核心思想是“逐步修正错误”：

```text
初始预测 = 训练集目标均值
残差 = 真实值 - 当前预测
训练一棵 CART 回归树拟合残差
当前预测 = 当前预测 + learning_rate * 树预测
重复多轮
```

CART 回归树在每个节点遍历特征和候选切分点，选择能让左右子节点平方误差和下降最多的切分。GBDT 把多棵弱树叠加起来，因此可以学习岭回归难以表达的非线性、阈值效应、结构突变和特征交互。

## 建模流程

1. 生成带趋势、双周期、促销、节假日、价格、竞争压力、库存风险和结构突变的业务序列。
2. 构造时间趋势、傅里叶周期、外部变量、滞后项、滚动均值、滚动波动率和交互项。
3. 按时间顺序划分训练集和测试集，避免未来信息泄露。
4. 用滚动验证选择 GBDT 参数。
5. 同时训练上一期基准、岭回归基准和 GBDT 主模型。
6. 输出指标、预测表、报告和 SVG 可视化。

## 适合学习的点

- 为什么时间序列不能随机打乱验证。
- 岭回归和 GBDT 对非线性关系的表达差异。
- CART 如何通过平方误差下降选择切分点。
- GBDT 如何用残差迭代构建强模型。
- 特征重要性如何从树分裂增益中得到。
