# RIFT · EditFact 第三版

参考图像引导的生成式编辑新闻事实篡改检测（Reference-guided Inspection of Fact Tampering）。给定同源原图、传播图像和陈述，先判断图像是否经过编辑，再判断陈述的真值是否变化。标签为 0 未编辑、1 良性编辑、2 事实篡改。同一编辑图像配不同陈述时，标签可能不同。

本仓库保存第三版主方法、相关消融和 EditFact 标注。图像与掩膜在[私有 Release](https://github.com/RRTiamo/RIFT/releases/tag/editfact-v3) 中单独保存。原图来自微博和 VisualNews；这份个人研究备份不包含重新分发许可。公开仓库或邀请其他人访问之前，请先核对图像、衍生图和标注的使用条件。

## 读取数据

从仓库根目录执行。只核对标注和导出逐条样本时，仅需 Python 3.11 和 NumPy。

```bash
python -m rift.dataset --csv samples.csv
```

- `data/groups.jsonl`：387 组，按事件分为 384 个事件。每组包含图像 ID、事件 ID、语言、来源、固定划分、编辑操作、4 条基本陈述及其真值。
- `data/completions.jsonl`：930 条通过筛选的补充陈述，通过 `id` 关联。属性 `both` 和 `neither` 分别表示编辑前后均为真和均为假。
- `samples.csv`：每条陈述与 3 幅传播图像配对，合计 7,434 条样本。三类分别为 2,478、3,408、1,548 条。前 4 个陈述槽号是 0、1、2、4，补充陈述从 100 开始。保留原有槽号、行序和事件划分，便于和已保存的预测对应。

下载图像需要有权限的 GitHub 账号和已登录的 gh 客户端。解压后，`data/images` 含 1,161 幅 JPG（每组 orig、benign、fake），`data/masks` 含 774 幅 PNG。图像文件名中的 benign 和 fake 分别对应改动对象 B 和 A，不能直接作为分类标签。掩膜仅供分析，不输入模型。

```bash
gh release download editfact-v3 --repo RRTiamo/RIFT --pattern EditFact-v3-images.zip
unzip -q EditFact-v3-images.zip -d data
python -m pip install Pillow
python -m rift.dataset --images
```

## 运行五折主实验

使用 Linux、与显卡匹配的 PyTorch 和支持 BF16 的 CUDA 环境。将 Qwen/Qwen3-VL-2B-Instruct 的完整本地模型目录放在 `models/qwen2b/`。模型文件、检查点和原始实验日志不在仓库中。图像预处理和编辑分类器可在 CPU 上运行。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m rift.edit prepare --workers 4
python -m rift.edit fit
for fold in 0 1 2 3 4; do python -m rift.train rift "$fold"; done
python -m rift.score
python -m rift.score --test-only
```

预处理在 `runs/posts` 写入模拟转发、配准后的图像。每组 5 份训练输入（c0–c4）。编辑分类器使用 12 维差异特征，按折拟合，取 3 个初始化种子的平均概率。双图核验器以种子 0 微调 1,200 步，训练时每条样本配两份传播图像。默认加载已完成的同名适配器；要重新训练请将对应的 `runs/adp` 子目录另存。用 `--smoke` 可先做 6 步训练检查，结果与正式文件隔离。

`rift.score` 逐折检查每条预测是否匹配该折的样本编号，计算宏平均 F1、整图全对率、真值改变与不变的准确率和误报率，按事件重抽样 10,000 次计算 F1 区间。第三版合并五折结果的宏平均 F1 为 96.06%；`--test-only` 只筛出其中固定测试部分的 1,458 条预测（96.59%），并非重新在 280 组训练图像上拟合的模型。

## 变体

- 10 种额外转发条件：在上面 prepare、fit、train 和 score 命令中均加 `--reposts`。输出逐条件结果及其算术平均。
- 固定划分：fit 与 score 使用 `--split fix`，训练使用 `python -m rift.train rift fix`。训练、验证、测试分别为 280、29、78 组。跨语言使用 `zh2en` 或 `en2zh` 替换 `fix`。
- 将训练命令中的 `rift` 换成 `nocomp`（不使用补充陈述训练）、`perimg`（逐图核验）、`perimg_nocomp`、`untuned` 或 `noref`。评分时指定 `--name` 加对应名称。直接采用三分类输出可指定 `--edit direct`。
- 去配准：prepare 和 fit 使用 `--variant wo_align`，训练完成后用 `rift_na` 读取原有 RIFT 适配器进行推理，评分使用 `--name rift_na`。去色彩校正：在已配准的特征上用 `fit --variant wo_tone`，评分用 `--edit wo_tone`。
- 如需重新生成补充陈述，先完成图像预处理，再将 Qwen/Qwen3-VL-8B-Instruct 和 OpenGVLab/InternVL3_5-8B-HF 分别放在 `models/qwen3vl8b` 和 `models/internvl35_8b`，依次运行 `python -m rift.complete first`、`python -m rift.complete second`。输出写入 `runs/completions.jsonl`，不覆盖定稿标注。

本仓库聚焦 EditFact 主实验。外部基准、第三方对比系统及历史云端调度脚本未打包。
