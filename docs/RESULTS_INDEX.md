# 实验结果索引

## 推荐首先查看

| 内容 | 文件 |
|---|---|
| 阶段技术报告 | `docs/robustness_summary/F1TENTH轨迹跟踪控制与鲁棒性分析_阶段技术报告.docx` |
| Markdown 报告 | `docs/robustness_summary/F1TENTH轨迹跟踪与鲁棒性分析_阶段报告.md` |
| 综合 Excel | `docs/robustness_summary/F1TENTH鲁棒性实验综合汇总.xlsx` |
| 综合结论图 | `docs/robustness_summary/robustness_overview.png` |
| 项目过程日志 | `docs/project_log.md` |

## 模型与误差计算

| 实验 | 图像 |
|---|---|
| 自行车模型三工况验证 | `experiments/results/bicycle_model/bicycle_model_three_cases.png` |
| 路径误差计算验证 | `experiments/results/path_errors/path_error_f1tenth_example.png` |
| 误差状态模型验证 | `experiments/results/error_state_model/error_state_model_validation.png` |
| LQR 收敛验证 | `experiments/results/lqr/lqr_convergence.png` |

## 控制器基线

| 实验 | 图像 |
|---|---|
| Pure Pursuit 与 LQR 综合对比 | `experiments/results/controller_comparison/controller_comparison.png` |
| 轨迹对比 | `experiments/results/plots/trajectory_comparison.png` |
| 横向误差对比 | `experiments/results/plots/lateral_error_comparison.png` |
| 转向对比 | `experiments/results/plots/steering_comparison.png` |
| 指标对比 | `experiments/results/plots/metrics_comparison.png` |
| LQR 调参前后 | `experiments/results/lqr_comparison/lqr_before_after_comparison.png` |

## 鲁棒性实验

| 实验 | 汇总 CSV | 汇总图 |
|---|---|---|
| 多随机种子定位噪声 | `experiments/results/noise_robustness_multiseed/noise_multiseed_aggregate.csv` | `experiments/results/noise_robustness_multiseed/noise_multiseed_aggregate.png` |
| 转向执行延迟 | `experiments/results/delay_robustness/delay_robustness_summary.csv` | `experiments/results/delay_robustness/delay_robustness_summary.png` |
| 车辆轴距误差 | `experiments/results/wheelbase_robustness/wheelbase_robustness_summary.csv` | `experiments/results/wheelbase_robustness/wheelbase_robustness_summary.png` |

## 结果使用原则

1. 公平比较时使用相同地图、初始位姿、速度和圈数。
2. 主要精度结论使用稳态横向 RMSE，最大误差用于观察最坏情况。
3. 碰撞工况的 RMSE 只描述失效过程，不能与正常完成工况直接排序。
4. 同时报告完成率、碰撞、航向误差、转向平滑度和计算时间。
5. 所有百分比结论应能从 CSV 或综合 Excel 中复算。
