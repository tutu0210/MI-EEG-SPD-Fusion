# Tensor-CSPNet 五折交叉验证

完整解压本文件夹到服务器项目的 jiaocha 目录，保留 tensor_spd 子目录。
在 PyCharm 直接运行 run_tensor_cspnet_5fold_resume.py，默认自动 CUDA，
两个数据集依次运行，seed666，被试内分层五折，80%训练、20%测试。
外层训练集内部另留20%验证，按验证交叉熵选择轮数，然后重新初始化，
用全部外层训练集重训选定轮数，最后测试一次。默认最多300轮，耐心50。

结果位于脚本同级 result_tensor_cspnet_5fold/数据集名/时间戳/。
包括 summary.csv、subject_metrics.csv、fold_results.csv、oof_predictions.csv、
epochs.csv、划分索引、模型权重和配置。每位被试合并五折测试预测计算宏指标，
汇总报告被试均值与样本标准差。AlexMI 数据目录仍使用 AlexMI2。

网络中断且进程退出后，保留整个结果目录，以同样参数重新运行本脚本。
看到 SKIP completed 表示跳过已完成折。未完成折从头训练。
新时间戳目录汇集导入的结果与新训练结果。数据、环境和关键参数不匹配时
日志会提示跳过旧目录。支持 --resume off，以及单数据集下 --resume_dir。

## 方法适配与来源

官方源码 https://github.com/GeometricBCI/Tensor-CSPNet-and-Graph-CSPNet
版本 8140a0ab9c9f5773949864cad9604f9933c5f2b6。
保留作者 BiMap、ReEig、AIRM BatchNormSPD、LogEig 和捆绑 geoopt 实现，
以及官方授权文件。遵守 LICENSE 的非商业使用条件。

输入为已有8–30Hz信号。使用8–12、12–16、16–20、20–24、24–28、
28–30Hz六个频带，四阶Butterworth SOS逐试次双向滤波。
三个窗各覆盖试次60%，起点分别为0、20%、40%附近，保留末尾样本。
逐窗去均值计算协方差，施加0.01迹比例单位阵收缩。
不使用跨试次协方差中心化或额外通道标准化。

空间网络为C→30→C，18组BiMap，SPD批归一化，矩阵对数，
覆盖全部时间窗和频带的48通道卷积，线性二/三分类。
使用float64和RiemannianAdam，学习率0.001。
显式将BiMap权重声明为Stiefel流形参数。
官方谱函数的eig分支改为对称eigh，避免复数截断和特征值索引问题。
捆绑geoopt的导入路径改为本包路径以支持独立上传。

这是面向现有数据和统一五折协议的Tensor-CSPNet适配版。
频带、窗长、通道数、分类数和评估协议需在论文实现细节中说明。
依赖 numpy、scipy、scikit-learn、torch，几何层及geoopt已随包提供。
