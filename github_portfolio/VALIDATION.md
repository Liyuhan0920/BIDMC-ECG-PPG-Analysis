# 验证记录

- 本机未发现 `bidmc_analysis` Conda 环境。使用现有 `vocalfold_vis` 环境的 Python、NumPy、Pandas、SciPy 和 Matplotlib 执行三个 Notebook 中的单元，并保存实际文本输出；该环境使用 NumPy 2.2.6，不符合 `requirements.txt` 的 `<2` 限制。Notebook 使用顺序执行的 Python 环境生成输出，尚未使用 Jupyter 内核重新执行或进行 Notebook 阅读器渲染检查。
- 使用 NeuroKit2 0.2.10 和现有科学计算依赖从本地数据及结果表重绘八张图；没有重新执行 53 条记录的完整流水线。不同环境下尚未验证全部依赖组合，完整复现未通过验证。
- 表格核对：104 个测试窗口，E4 保留 86、拒绝 18；保留窗口 E3/E4 一致，被拒窗口 E3 MAE 9.7974 BPM。README 和报告本地图片及文档链接存在。
- 发布副本未包含原始数据；进行了针对常见凭据关键字和本机绝对路径的文本检查，但扫描不构成绝对安全保证。原始项目未修改。
