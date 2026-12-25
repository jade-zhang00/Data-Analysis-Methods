# 实验三：长尾图像分类

实验三历史迭代代码（原始文件，未修改）
1. run_experiment3_mac(1).py：V1–V3 初版
2. run_experiment3_optimized.py：ResNet18 消融优化
3. run_experiment3_v5_clip(1).py：CLIP 最终版
将脚本与原课程 train.csv、classes.csv、sample_submission.csv 及 train/test 文件夹（或 ZIP）放到同一目录。
使用 Apple Silicon Mac 的 VS Code Python 环境，安装 torch、torchvision、open_clip_torch、numpy、pandas、scikit-learn、scipy、matplotlib、pillow、tqdm 等所需依赖。首次加载预训练权重需联网。
终端依次运行（需要时选择相应版本）：
python "run_experiment3_mac(1).py"
python run_experiment3_optimized.py
python "run_experiment3_v5_clip(1).py" --batch-size 8 --folds 5 --seed 42
脚本保持历史原样，优化版结果目录为 experiment4_results（历史命名）；未重跑、未修改代码。


本仓库不含课程图像数据或模型权重。平台第2次有效提交 Macro-F1=0.6452；本地五折均值0.6534，二者口径不同。
