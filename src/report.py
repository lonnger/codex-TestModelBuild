def metrics_table(metrics_by_model):
    lines = ["| 模型 | MAE | RMSE | MAPE | R2 |", "|---|---:|---:|---:|---:|"]
    for name, metrics in metrics_by_model.items():
        lines.append(
            f"| {name} | {metrics['MAE']:.3f} | {metrics['RMSE']:.3f} | "
            f"{metrics['MAPE']:.2f}% | {metrics['R2']:.3f} |"
        )
    return "\n".join(lines)


def build_report(metrics_by_model, ridge_alpha, gbdt_params, validation_history, importances, training_rmse):
    best_importances = "\n".join(f"- `{name}`: {value:.3f}" for name, value in importances[:12])
    validation_lines = "\n".join(
        "- "
        + ", ".join(f"{key}={value}" if key != "validation_rmse" else f"{key}={value:.3f}" for key, value in row.items())
        for row in validation_history
    )
    trend = "下降" if training_rmse and training_rmse[-1] <= training_rmse[0] else "未明显下降"

    return f"""# 高级 GBDT 时间序列预测项目报告

## 结果概览

{metrics_table(metrics_by_model)}

本项目同时训练了三个模型：上一期数值基准、岭回归基准、从零实现的 GBDT 回归模型。GBDT 通过多棵回归树逐步拟合残差，能够学习非线性、突变和复杂特征交互。

## GBDT 原理

GBDT 的初始预测是训练集目标均值。第 `m` 轮先计算残差：

```text
r_i = y_i - prediction_i
```

然后训练一棵 CART 回归树拟合这些残差，再按学习率更新：

```text
prediction_i = prediction_i + learning_rate * tree_m(x_i)
```

CART 节点切分时遍历特征和候选阈值，选择让左右子节点平方误差和下降最多的切分。叶子节点输出该区域内残差的均值。

## 参数选择

- 岭回归 alpha: `{ridge_alpha}`
- GBDT 参数: `{gbdt_params}`
- 训练集 RMSE 从 `{training_rmse[0]:.3f}` 到 `{training_rmse[-1]:.3f}`，整体趋势：{trend}

滚动验证记录：

{validation_lines}

## 特征重要性

特征重要性来自树分裂带来的平方误差下降总量：

{best_importances}

## 搭建流程

1. 生成含趋势、双周期、促销、节假日、竞争压力、价格指数、结构突变和噪声的业务序列。
2. 构造时间趋势、傅里叶周期、外部变量、滞后项、滚动统计和交互项。
3. 按时间顺序划分训练集和测试集，避免未来信息泄露。
4. 用滚动验证选择 GBDT 参数。
5. 训练上一期基准、岭回归和 GBDT，并在同一测试集上比较。
6. 输出预测表、指标表、中文报告、预测曲线和特征重要性图。
"""
