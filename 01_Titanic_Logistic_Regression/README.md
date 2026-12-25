# 实验一：Titanic 数据处理与逻辑回归
V1 为基础模型，V2 加入五折交叉验证，V3 采用分组年龄填补，V4 加入分箱及交叉特征。
原始的四份 Notebook 和对应 Python 脚本均保留，未重新训练。
## 复现
在本目录新建 `数据` 文件夹，放入教师提供的 titanic_student_train_polluted.csv、titanic_student_test_polluted.csv、submit_sample.txt。
安装依赖后，在本目录运行：
```bash
python "代码/V1_基线.py"
python "代码/V4_增强特征.py"
```
其他版本同理；也可在 Notebook 中按顺序执行单元格。新结果写入“新运行结果”。
评价口径：随机种子42，89条本地留出验证，V4 留出准确率87.64%；不是教师隐藏测试成绩。
