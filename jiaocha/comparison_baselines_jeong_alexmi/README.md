# Jeong2020 / AlexMI 对比实验代码

将整个 comparison_baselines 文件夹上传到服务器项目的 jiaocha 目录。
保持 baseline_models.py、deep_cv.py、classical_cv.py 与各运行脚本同级。
PyCharm 直接运行所需方法的 run_*.py 即可，无须填写参数。
每个脚本默认依次运行 Jeong2020（三分类、25被试）与 AlexMI（二分类、8被试）。
实际人数从 subjects.npy 读取。AlexMI 的数据文件夹仍叫 AlexMI2。

## 方法与运行文件

|方法|运行脚本|实现定义|
|---|---|---|
|2DCNN|run_cnn2d_5fold.py|通用通道×时间二维卷积基线，16/32/64通道，ELU、池化、Dropout|
|3DCNN|run_cnn3d_5fold.py|通用通道×STFT频率×STFT时间三维卷积基线，8/16特征图|
|LSTM|run_lstm_5fold.py|原始751时间步，64隐藏单元，两层单向LSTM，时间均值池化|
|Transformer|run_transformer_5fold.py|25点无重叠多通道patch，64维，4头，两层编码器，正弦位置编码|
|ShallowConvNet|run_shallowconvnet_5fold.py|40个时间卷积和空间卷积，平方→平均池化→对数，Dropout、线性分类|
|EEG-ARNN|run_eeg_arnn_5fold.py|作者三层图聚合结构，学习邻接矩阵与逐时间点权重，时域/深度/空间卷积|
|CSP+LDA|run_csp_lda_5fold.py|四滤波器CSP、对数归一化方差、收缩LDA，三分类采用一对其余|
|FBCSP+SVM|run_fbcsp_svm_5fold.py|六频带CSP、训练内互信息选8特征、标准化、RBF-SVM，内三折选择C|

CNN-GR 的缩写尚未确定论文出处，未用猜测的结构代替。
需要该方法对应参考文献、论文标题或模型结构图后再实现。

2DCNN、3DCNN、LSTM、Transformer仅是架构类别名称。
这里明确提供上述通用基线，不代表截图原论文中同名模型的精确复现。
若要复现截图表格中的原方法，需要进一步按对应文献核对结构和输入表征。
3DCNN使用STFT体数据，不使用缺少电极位置资料的头皮二维布局。
STFT为128点Hann窗，步长32，不补边，保留250Hz下FFT第5至15号频点。
因此论文可标注为“3D CNN（通道–时频输入）”。

EEG-ARNN参考 https://github.com/tju-sun-lab/EEG-ARNN
对应 Sun 等 Graph Convolution Neural Network based End-to-end Channel Selection
and Classification for Motor Imagery Brain-computer Interfaces。
本实现按作者网络将固定时间长度、通道数、类别数改成输入数据维度，
并用归一化全连接图初始化可学习邻接矩阵。未提供两个数据集的电极图，
因此没有使用作者为其他数据集准备的邻接矩阵。
这版实现的是全通道分类适配，未另行执行通道剪枝和减少通道的重训实验。

ShallowConvNet参考 Schirrmeister 等 Deep learning with convolutional neural networks
for EEG decoding and visualization，及
https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py
使用25点时域卷积、75点平均池化、步长15，卷积权重最大范数2、
分类权重最大范数0.5。BatchNorm使用PyTorch默认方差更新语义。

CSP通过每个训练试次去均值、迹归一化协方差和0.01单位阵收缩计算。
二分类使用一组广义特征分解的两端各2个滤波器。
三分类每个类别对其余类别计算四个滤波器，合并12个特征。
FBCSP在8–12、12–16、16–20、20–24、24–28、28–30Hz上分别计算。
四阶Butterworth SOS零相位滤波仅作用于各试次内部。
互信息选择是在CSP特征列级别进行的通用SelectKBest适配，
没有实现原始FBCSP某些版本的成对滤波器保留策略。
SVM的C在0.1、1、10之间，以外层训练集内部三折准确率选择。
每个内部折都会重新拟合CSP、特征选择和标准化，避免验证标签泄漏。

## 数据与实验协议

数据包含 X.npy（N,C,T）、labels.npy、subjects.npy。
自动检查脚本附近、项目附近、服务器标准路径以及本机E盘路径。
默认服务器数据位置

    /root/autodl-tmp/Code_MIRepNet/MIRepNet-main/data/3ClassMI
    /root/autodl-tmp/Code_MIRepNet/MIRepNet-main/data/AlexMI2

输入按目前已经预处理好的250Hz、8–30Hz信号使用。
所有方法采用被试内StratifiedKFold(5, shuffle=True, random_state=666)，
保持原始行顺序。每折80%训练、20%测试。seeds可设置多个种子。

深度方法使用训练集逐通道均值与标准差，Adam学习率0.001，
betas=(0.9,0.999)，weight_decay=0，batch16，不做数据增强。
外层训练集内部再分20%验证，以验证交叉熵选轮，最多300轮、耐心50。
选轮后重新初始化，在全部外层训练样本上重训相同轮数，再测试一次。
这些是统一适配训练设置，不表示每个方法原论文的完整训练方案。
多个方法应采用一致的预先确定训练预算，不按外层测试结果改参数。

深度脚本默认自动使用CUDA，经典CSP方法在CPU计算。
torch、numpy、scipy、scikit-learn、joblib需安装在同一环境。
无需 TensorFlow、MNE 或额外图学习库。

## 结果及续跑

每个方法分别存入脚本同级 result_方法名_5fold/数据集名/时间戳/。

- summary.csv 给出被试间均值和样本标准差（ddof=1）。
- subject_metrics.csv 合并每位被试五折测试预测计算准确率、宏精确率、宏召回率、宏F1。
- oof_predictions.csv 保存每个外层测试试次的真实标签和预测标签。
- fold_results.csv 保存每一折指标。
- checkpoints/、splits/、completed_folds/ 保存模型、划分及已完成折标记。
- 深度方法还保留epochs.csv、preprocessing/。

全部四项指标均以百分数保存。
保留完整结果目录，数据和参数相同，再运行相同脚本即可续跑。
SKIP completed 表示读取已完成折。中断的当前折会从头训练。
续跑产生新时间戳目录，将历史有效结果与新完成结果汇集到一起。
同一方法的运行进程退出后再启动续跑。

## 可选参数

默认直接运行。仅预实验可使用

    --dataset AlexMI --max_subjects 1 --max_epochs 2

经典方法没有max_epochs参数，仅使用

    --dataset AlexMI --max_subjects 1

--data_root 指定包含3ClassMI与AlexMI2两个子目录的父目录。
--output_root 修改结果父目录。--resume off 开始独立新实验。
降低max_epochs或patience会改变实验训练预算，必须记录。
