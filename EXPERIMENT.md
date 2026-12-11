# 多城市短期风速预测实验

实验使用 KNMI 七个站点的小时观测。每个窗口包含最近六小时的风速、风向、气温、露点、气压和降水量。各模型分别预测未来 1、2、3、4 小时七站的风速。训练期为 2011–2017 年，验证期为 2018 年，测试期为 2019 年 1 月至 2020 年 3 月 29 日。

## 结果文件

| 文件 | 内容 |
|---|---|
| `data/processed/station_archives.csv` | 观测档案的站号、时间覆盖、记录数和 SHA-256 |
| `data/processed/data_quality_report.csv` | 每站每变量的缺失率、最大连续缺口和取值范围 |
| `data/processed/split_counts.csv` | 每个预测时长的训练、验证和测试窗口数量 |
| `results/tables/metrics_summary.csv` | 各方法在每个时长的七站宏平均指标、随机种子样本标准差和已完成运行数 |
| `results/tables/city_metrics_by_horizon.csv` | 每站、每模型、每时长的误差 |
| `results/tables/improvement_over_persistence.csv` | 相对持久性基线的 MAE 与 RMSE 降幅 |
| `results/metrics/run_summary.csv` | 每个正式运行的指标、耗时、样本数和检查点信息 |
| `results/predictions/` | 可逐条检查的测试集真实值、预测值和残差 |
| `results/figures/` | EDA、模型对比、预测、残差及学习曲线 |
| `checkpoints/` 和 `logs/epoch_logs/` | 每次模型拟合的检查点及每轮训练日志 |

正式实验有 120 次训练或拟合，再加 4 次持久性评估。汇总表中的 `runs` 是实际完成的运行数。每个训练模型和预测时长达到 5 次时，均值与标准差才覆盖手册指定的全部种子。持久性基线每个时长仅评价一次。

## 复现和核验

从本目录运行。环境需要 NumPy、Pandas、SciPy、scikit-learn、Matplotlib、Joblib、Einops、XGBoost 和 PyTorch。PyTorch 可使用 CPU 或与显卡驱动兼容的 CUDA 版本。模型和数据配置记录在 `experiment_config.json`。

```powershell
python scripts/prepare_knmi.py
python -m unittest discover -s tests -v
python scripts/run_eda.py
python scripts/plot_experiment_design.py
python run_project.py --sanity
python -u run_project.py --models all
python plot_results.py
python verify_results.py
```

数据目录中保留了原始 KNMI ZIP。需要重新获取时运行 `python scripts/download_station_archives.py`。在支持 CUDA 的环境下，可给 `run_project.py` 指定 `--device cuda` 或 `--xgb-device cuda`。如需补跑，可同时指定 `--models`、`--horizons` 和 `--seeds`。程序按每个任务的运行记录跳过已保存的结果，并从最近保存的 epoch 恢复中断的神经网络训练。用 `python verify_results.py --allow-partial` 核对已有运行的预测和指标。

`--sanity` 仅使用训练期和验证期的小样本，输出到 `.sanity/`。两种 CNN 的实现来自 Trebing 与 Mehrkanoon 的论文配套仓库。数据处理及时间分割依据本实验手册重新执行。

## 本机正式运行

正式训练使用 Python 3.10。Random Forest 使用 scikit-learn 1.7.2，XGBoost 使用 3.1.3 的 CUDA 直方图算法，神经网络使用 PyTorch 2.5.1 和 CUDA 12.1。GPU 批次可用 CUDA 图执行。同一批次的对照试跑核验了四个网络的权重与预测一致。

当持久性与 XGBoost 的运行已齐全时，Windows 下的 `scripts/run_remaining.py` 可并行续跑余下的 CPU 随机森林和 GPU 神经网络任务。它在 `logs/full_run_status.json` 写入状态，在所有任务结束后严格核验运行记录，再生成最终图表。
