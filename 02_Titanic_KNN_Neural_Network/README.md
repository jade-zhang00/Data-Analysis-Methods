# 实验二：Titanic KNN 与手写神经网络
V1 总体填补基线；V2 分组填补、Unknown 与缺失标记改进。保留历史指标表（metrics.csv）。
V1 脚本仅将个人电脑的默认数据路径改为通用路径，模型实现未改动。
## 复现
在本目录新建 `data` 文件夹，放入老师提供的训练/测试数据。teacher test ground truth 文件仅由有权限的使用者在本地提供，代码在预测结束后加载它评分，不参与模型训练；该仓库不附该文件。
```bash
python -m pip install -r requirements.txt
python "V1_总体填补基线/experiment.py" --data-dir data --out rerun/V1
python "V2_分组填补与缺失标记/experiment.py" --data-dir data --out rerun/V2
```
V2：KNN k=11 准确率83.41%，手写ANN学习率0.01准确率82.06%。test已用于比较参数，不是完全独立的最终测试。
