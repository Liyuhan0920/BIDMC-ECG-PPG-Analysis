# ECG/PPG 生理信号处理与医学统计分析

**求职作品集｜Python 数据分析 · 生理信号处理 · 医学统计 · 产品性能评价**

An exploratory analysis of ECG/PPG heart-rate estimation on the PhysioNet BIDMC dataset, connecting signal processing and medical agreement statistics with coverage-aware product decisions.

## 1. 项目背景与研究目标

面向连续生理监测，探索 PPG 脉率与监护仪心率的一致性，评估信号处理、峰值检测和质量拒绝对误差与可用性的影响。监护仪 HR 是比较基准，不是专家标注真值；本项目不是医疗器械验证。

## 2. 核心实验成果

53 段记录分为 424 个 60 秒窗口；原测试集为 13 段记录、104 个窗口。E3/E4 是查看原测试集后的探索性实验，不能作为独立确认性验证。

| 方法 | 测试集窗口级 MAE (BPM) | 输出覆盖率 | 说明 |
|---|---:|---:|---|
| E0 | 4.2678 | 100% | 原始 PPG 峰值 |
| E1 | 3.0909 | 100% | 滤波后峰值 |
| E2 | 3.0909 | 100% | E1 + SQI 筛选 |
| E3 | 2.9030 | 100% | NeuroKit Elgendi 峰值；探索性 |
| E4 | 1.4600 | 82.69% | E3 + 原始信号平直段拒绝；探索性 |

E0→E3 的窗口 MAE 下降 **31.98%**，覆盖率保持 100%。E4 保留 86 窗、拒绝 18 窗；保留窗口中 91.86% 的误差 ≤5 BPM，而以全部 104 窗为分母的综合成功率为 **75.96%**。被拒绝窗口的 E3 MAE 为 9.7974 BPM。E3 与 E4 在共同有效窗口数值完全一致，E4 的较低 MAE 是**条件性筛选结果**，不是检测算法自身变得更精确。

![E0–E4 MAE and RMSE](results/figures/Figure_03_mae_rmse.png)

## 3. 公开数据集介绍

[PhysioNet BIDMC PPG and Respiration Dataset 1.0.0](https://physionet.org/content/bidmc/1.0.0/) 含 53 段各 8 分钟的 ICU 记录：ECG、PPG 等波形 125 Hz，监护参数 1 Hz。原始数据未上传；下载及使用须遵循数据集 [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) 和引用要求。项目代码权属尚待确认，暂未声明开源代码许可证。

## 4. 完整技术流程与统计分析方法

数据审计 → 按记录划分开发/测试集 → 60 秒窗口与短缺失插值 → 在严格条件下依据采样序号修复 CSV 四舍五入时间轴 → 零相位 Butterworth 滤波 → R 峰/脉搏峰检测与心率计算 → 信号质量分析 → 窗口级误差、记录级一致性、配对检验与回归 → 覆盖率和综合成功率评价。滤波是离线实现。回归使用按记录聚类的稳健标准误，并以按记录分组交叉验证检查泛化。

![raw and filtered](results/figures/Figure_01_waveforms.png)
![peaks](results/figures/Figure_02_peak_detection.png)

## 5. E0–E4 实验设计

E0 为原始 PPG 同一峰检测器；E1 先进行 0.5–8 Hz 滤波；E2 对 E1 使用固定 SQI≥0.70 的门控；E3 改用 NeuroKit Elgendi PPG 峰检测；E4 在 E3 基础上拒绝原始 PPG 连续平直超过 0.2 秒的窗口。E2/E4 是选择性输出，不应仅比较有输出样本的误差。

## 6. 测量误差与医学一致性分析

MAE、RMSE 为窗口级指标。为避免将同一记录的窗口视为独立样本，Bland–Altman 和 ICC(A,1) 对每条记录的配对均值计算，置信区间对记录进行 bootstrap。E4 在 13 条测试记录上的 ICC 为 **0.9762**，95% CI **[0.9090, 0.9958]**；Bland–Altman 一致性界限为 **[-5.9305, 3.0735] BPM**。ICC 高不代表不存在临床意义上的个体误差，界限也不是独立临床验证。

![Bland Altman](results/figures/Figure_04_bland_altman.png)
![ICC](results/figures/Figure_05_icc_ci.png)

## 7. 异常波形分析与误差归因

40 号记录显示出异常 PPG 波形；查看原始及滤波波形和检测峰有助于识别平直、截幅及误检等可能机制，但不能仅凭本图确定临床原因。E4 针对原始波形平直段进行拒绝，避免只展示滤波后波形掩盖质量问题。

![record 40](results/figures/Figure_07_record_40.png)

## 8. 产品准确性、覆盖率与综合成功率的权衡

以 |误差|≤5 BPM 为探索性工程阈值，并非法规或临床达标标准。产品应同时展示已输出窗口的准确性、覆盖率和全体窗口成功率，并设计拒绝后的提示及重测策略。开发集 SQI 阈值曲线与 E4 的平直段规则不是同一个筛选器；阈值曲线仅用于开发集探索。

![SQI threshold](results/figures/Figure_06_sqi_threshold.png)
![product outcomes](results/figures/Figure_08_product_outcomes.png)

## 9. 项目目录及复现步骤

```text
scripts/     流水线、诊断及绘图代码
notebooks/   信号处理、统计、产品评价笔记
results/     结果表、配置与八张图
reports/     完整分析与产品评价报告
```

从 PhysioNet 下载完整 v1.0.0 数据集，将其解压到 `data/`；需要 CSV 和同级 WFDB 头文件。Python 环境安装 `pip install -r requirements.txt`，然后在项目根目录执行：

```bash
python scripts/bidmc_pipeline.py all --root .
python scripts/diagnose_ppg_errors.py
python scripts/compare_peak_detectors.py
python scripts/compare_signal_quality.py
python scripts/portfolio_figures.py data
```

运行会覆盖或新增 `results/` 文件，请先备份。Notebook 可在安装 Jupyter 后从项目根目录或 `notebooks/` 打开。数据不在仓库中时，信号处理部分会提示下载；表格分析可直接运行。详见[完整报告](reports/medical_product_report.md)。

## 10. 研究局限性与参考文献

测试集仅 13 条记录；记录划分不等于已核实的患者独立划分。监护仪 HR 非金标准；窗口存在记录内相关性。E3/E4 已看过测试集，不能视为全新独立验证；阈值、平直规则和 5 BPM 仅为探索性工程选择。ICU 数据不等同于日常可穿戴场景，离线滤波也不代表实时性能。尚需独立人群、场景和预注册评估。

- Pimentel et al. *Towards a Robust Estimation of Respiratory Rate from Pulse Oximeters*, IEEE TBME. [DOI: 10.1109/TBME.2016.2613124](https://doi.org/10.1109/TBME.2016.2613124).
- Pimentel et al. [BIDMC PPG and Respiration Dataset v1.0.0](https://doi.org/10.13026/C2208R), PhysioNet.
- Pollard et al. [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z), Nature Health, 2026. 请遵循数据集页面当前引用要求。
