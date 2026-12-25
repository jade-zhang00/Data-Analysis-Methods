# 实验四：油温预测历史迭代代码
本压缩包保留原始历史脚本和实际运行日志，并附 V14 独立提交脚本。未重新训练。
- 01_V7_V8：V7（oil_predict.py）、V8（oil_dynamics.py）及三折对照、消融和日志。
- 02_V11_V12_V13_V14_CV：V8 基准、V11/V12 单项试验、V13 树残差修正、V14 组合精修、两轮十折日志和参数；oil_v14.py 为独立提交脚本。
参见各子目录原 README.md。将课程提供的 train_x.npy、train_y.npy、test_x.npy、sample_submission.csv 复制到运行脚本所在子目录。数据文件不随包附送。
运行 V7 需 Python、NumPy 和 g++；V8/V14 需 NumPy、SciPy；V13 另外需要 scikit-learn；早期网络残差实验需 PyTorch。原运行环境及命令见子目录说明。
V7/V8三折：进入01目录，运行 python oil_folds.py，再运行 python oil_summary.py。
V13/V14十折：进入02目录，依次对种子2026和42运行 python base.py SEED、python trials.py SEED、python tree.py SEED、python combo.py SEED；然后 python summary.py 和 python more.py。
最终候选源代码：进入02目录执行 python candidate.py（使用拟合门控系数进行创新项精修）；独立脚本 python oil_v14.py --data-dir . --out submission_v14.csv 使用固定近似门控，二者略有实现差异。不要把十折结果写成官方分数。

为保护本机路径，个别日志中的绝对路径已去除；指标未改动。
