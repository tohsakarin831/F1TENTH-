# F1TENTH Trajectory Tracking Control and Robustness Analysis

基于 F1TENTH Gym 的车辆轨迹跟踪控制项目，对 Pure Pursuit 与 LQR 进行统一仿真、参数分析和鲁棒性比较。

> 本仓库是在开源 [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym) 平台上的二次开发。个人工作主要位于 `controllers/`、`models/`、`experiments/` 和项目报告中；上游仿真器版权及许可证归原作者所有。

## 项目概览

项目完成了如下闭环流程：

```text
车辆建模 → 误差定义 → 控制器设计 → 参数调试
        → 统一基线对比 → 鲁棒性实验 → 自动汇总与报告
```

核心内容：

- 运动学自行车模型及直行、左右转弯数值验证；
- 路径横向误差、航向误差和参考曲率计算；
- Pure Pursuit 轨迹跟踪与前视距离扫描；
- 离散误差状态模型、能控性检查与 LQR 控制；
- Pure Pursuit/LQR 在 4.0 m/s 下的公平对比；
- 定位噪声、转向执行延迟和轴距失配鲁棒性实验；
- CSV 自动记录、结果绘图、Excel 汇总和阶段技术报告。

## 关键结果

统一设置：example_map、固定速度 4.0 m/s、完成两圈；Pure Pursuit 使用 `lookahead=0.8 m`，LQR 使用 `Q=diag(10,3)`、`R=3`。

| 项目 | Pure Pursuit | LQR | 主要结论 |
|---|---:|---:|---|
| 无扰动稳态横向 RMSE | 0.014029 m | 0.013023 m | LQR 低约 7.2% |
| 航向 RMSE | 0.029056 rad | 0.027852 rad | LQR 略优 |
| 转向平滑度 | 0.001196 rad/step | 0.011291 rad/step | Pure Pursuit 更平滑 |
| 高噪声完成率 | 100% | 40% | Pure Pursuit 容错性更好 |
| 严重噪声完成率 | 100% | 0% | 当前 LQR 对高噪声敏感 |
| 50 ms 转向延迟 | 完成 | 碰撞 | Pure Pursuit 延迟裕度更大 |
| ±20% 轴距误差 | 全部完成 | 全部完成 | LQR 的横向 RMSE 变化更小 |

结论不是“某个控制器全面更好”：LQR 在状态准确、模型匹配时跟踪精度较高；Pure Pursuit 结构简单、转向平滑，并在高噪声与执行延迟下具有更强任务完成能力。

## 目录结构

```text
controllers/
  lqr_controller.py                 # 离散 LQR、前馈与反馈转向
models/
  bicycle_model.py                  # 运动学自行车模型
  path_errors.py                    # 路径误差与曲率
  error_state_model.py              # 离散误差状态模型
experiments/
  bicycle_model_test.py             # 模型验证
  path_error_test.py                # 路径误差验证
  pure_pursuit_track_experiment.py  # Pure Pursuit 全赛道实验
  lqr_track_experiment.py           # LQR 全赛道实验
  compare_controllers.py            # 公平对比
  noise_robustness_multiseed.py     # 多随机种子噪声实验
  delay_robustness_experiment.py    # 转向延迟实验
  wheelbase_robustness_experiment.py# 轴距失配实验
  results/                          # CSV 和 PNG 结果
docs/
  robustness_summary/               # 综合工作簿和阶段报告
  project_log.md                    # 项目过程日志
scripts/
  run_baseline.sh                   # 运行两种基线控制器
  run_validation.sh                 # 快速验证核心模块
```

## 环境

已验证环境：

- Windows 11 + WSL2；
- Ubuntu 22.04；
- Python 3.10.12；
- F1TENTH Gym 0.2.1；
- NumPy 1.22.0、SciPy 1.11.4、Numba 0.66.0；
- Gym 0.19.0、Pyglet 1.4.11、Matplotlib 3.7.5。

建议在 WSL2/Ubuntu 中运行。图形界面依赖 WSLg；批量实验默认不启用 `--render`。

## 安装

```bash
sudo apt update
sudo apt install -y git build-essential python3-venv

git clone <你的个人仓库地址>
cd <仓库目录>

python3 -m venv f1tenth_env
source f1tenth_env/bin/activate

python -m pip install --upgrade "pip==23.3.2" "setuptools==65.5.0" "wheel==0.38.4"
python -m pip install -r requirements-project.txt
python -m pip install -e . --no-deps
```

## 快速验证

```bash
source f1tenth_env/bin/activate
bash scripts/run_validation.sh
```

该脚本检查核心 Python 文件语法，并运行自行车模型、路径误差、误差状态模型和 LQR 收敛验证。

## 运行基线实验

```bash
source f1tenth_env/bin/activate
bash scripts/run_baseline.sh
```

也可以单独运行：

```bash
# Pure Pursuit，固定 4.0 m/s，前视距离 0.8 m
python experiments/pure_pursuit_track_experiment.py \
  --speed-mode fixed --speed 4.0 --lookahead 0.8

# LQR，固定 4.0 m/s，Q=diag(10,3)，R=3
python experiments/lqr_track_experiment.py \
  --speed-mode fixed --speed 4.0 \
  --q-lateral 10 --q-heading 3 --r-steering 3
```

需要观察仿真窗口时，在命令后增加 `--render`。

## 鲁棒性实验

```bash
# 五档噪声 × 两控制器 × 五随机种子
python experiments/noise_robustness_multiseed.py

# 0、10、30、50、100 ms 转向执行延迟
python experiments/delay_robustness_experiment.py

# -20%、-10%、0、+10%、+20% 真实轴距误差
python experiments/wheelbase_robustness_experiment.py
```

实验会把逐步数据保存为 CSV，并在 `experiments/results/` 下生成汇总 CSV 和 PNG。

## 评价指标

- 稳态横向误差 RMSE；
- 最大横向误差；
- 航向误差 RMSE；
- 转向平滑度；
- 完成圈数和碰撞情况；
- 转角饱和样本数；
- 平均与最大控制器计算时间。

只使用 RMSE 无法反映碰撞、最坏误差和控制振荡，因此项目同时报告完成率与控制平滑性。

## 项目报告

- `docs/robustness_summary/F1TENTH轨迹跟踪控制与鲁棒性分析_阶段技术报告.docx`
- `docs/robustness_summary/F1TENTH轨迹跟踪与鲁棒性分析_阶段报告.md`
- `docs/robustness_summary/F1TENTH鲁棒性实验综合汇总.xlsx`

## 当前局限与后续工作

- 当前结论主要来自一条赛道；
- 运动学模型未覆盖高速轮胎侧滑；
- LQR 尚未加入状态估计和转向变化率约束；
- 尚未测试随机时延和执行器一阶动态；
- 后续可加入卡尔曼滤波、第二条赛道和多目标 `Q/R` 扫描。

## 许可证与致谢

本项目基于 F1TENTH Gym 二次开发。使用或分发上游代码时应继续遵守仓库中的 `LICENSE`，并在报告和仓库中注明上游项目。若使用该仿真平台开展研究，请按上游 README 的要求引用 F1TENTH 相关论文。
