# MMGT · RML2016.10a 调制识别评估

MMGT 从同一段 I/Q 信号中提取两类特征。空间分支利用自然可见性图描述采样点之间的拓扑关系，时间分支从 I/Q 序列中提取时序与周期特征。模型通过双向交叉注意力融合两个分支的表示，识别 11 种调制类型。

仓库提供数据预处理和模型评估，已包含 [`best_model.pth`](best_model.pth)。预处理脚本把原始 I/Q 时序转换为可供 MMGT 直接读取的训练集、验证集和测试集。评估脚本使用随附权重和测试集。

## 快速开始（Linux）

### 1. 创建环境并安装依赖

在 Linux 终端中进入项目根目录，使用 Conda 创建 Python 3.10 环境，并通过 [`requirement.txt`](requirement.txt) 一次性安装全部依赖。

```bash
conda create -n mmgt python=3.10 pip -y
conda activate mmgt
python -m pip install -r requirement.txt
```

### 2. 下载数据集

运行以下命令从 [Zenodo 下载 RML2016.10a](https://zenodo.org/records/18397070/files/RML2016.10a.tar.bz2?download=1)。命令会自动创建 `data/` 目录并保存压缩包，无需解压。

```bash
curl -fL --create-dirs -o "data/RML2016.10a.tar.bz2" "https://zenodo.org/records/18397070/files/RML2016.10a.tar.bz2?download=1"
```

如果已有 `RML2016.10a_dict.pkl`，直接放到 `data/` 即可跳过下载。两种文件同时存在时，脚本优先读取 `.pkl`。

### 3. 数据预处理

下载完成后，在项目根目录运行 [`preprocess_data.py`](preprocess_data.py)。

```bash
python preprocess_data.py
```

脚本按调制类型和信噪比（SNR）分组，使用随机种子 `2021` 在每组内打乱样本索引，再按 6∶2∶2 划分训练集、验证集和测试集。对每条形状为 `[2, 128]` 的 I/Q 时序，脚本将 128 个采样点作为节点。每张图、原始 I/Q 序列、类别标签和 SNR 按样本对齐。

预处理文件默认保存在 `data_process/` 目录中。

| 文件 | 用途 |
| --- | --- |
| `data_process/train_data.pt` | 供外部训练代码直接加载 |
| `data_process/val_data.pt` | 供外部代码验证模型 |
| `data_process/test_data.pt` | 使用随附权重进行独立评估 |
| `data_process/preprocess_meta.json` | 记录随机种子、划分比例、类别顺序和节点特征 |

仅评估随附权重时，可在预处理命令后加上 `--splits test`，只生成测试集和元数据。

预处理只需执行一次。再次运行会替换指定子集的文件。

### 4. 使用随附权重评估

```bash
python eval_test.py
```

[`eval_test.py`](eval_test.py) 默认读取 `data_process/test_data.pt` 和根目录下的 `best_model.pth`。已有预处理文件时，不需要重新读取原始数据或构图。

终端会显示交叉熵损失（`Test Loss`）、总体准确率（`Test Accuracy`）和各 SNR 下的准确率。完整测试集的 SNR 范围为 −20 至 18 dB，间隔为 2 dB。评估结果仅在终端显示。

## 命令行参数

| 参数 | 预处理 |
| --- | --- |
| `--data` | 原始 `.pkl` ，默认在 `data/` 下查找 |
| `--output_dir` | 输出目录，默认 `data_process` |
| `--splits` | 默认 `train,val,test`，可选择其中一个或多个，用英文逗号分隔 |
| `--seed` | 默认 `2021`，控制样本划分 |
| `--batch_size` | 构图批大小，默认 `128` |
| `--weight_path` | — |
| `--device` | — |
| `--num_workers` | — |
