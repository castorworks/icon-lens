# 用自己的截图做后训练

后训练是用校对过的业务截图微调 Studio 的当前模型。比如，工具栏的小图标漏检时可以只训练定位模型；框选正确但名称经常混淆时，可以只训练名称模型。

## 从正式版开始微调

请使用 GitHub 的 **main 分支**，训练工具不随 SDK wheel 安装。以下命令适用于 Windows PowerShell、Python 3.11 和支持 CUDA 的 NVIDIA 显卡。无需登录。若本机已有 Studio 模型或数据，请新建工作目录，安装程序不会覆盖旧文件。

```powershell
git clone --branch main https://github.com/castorworks/icon-lens.git icon-lens-training
cd icon-lens-training
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements/studio.txt
& $py scripts/run.py setup_training
```

安装程序下载[后训练包](https://huggingface.co/riclava/icon-lens/tree/main/post-training/v1.0.0)，校验 SHA-256 后解压。已手动下载 ZIP 时，用以下命令替代最后一步。

```powershell
& $py scripts/run.py setup_training --archive "$HOME/Downloads/iconlens-post-training-v1.0.0.zip"
```

安装后直接进入「校对截图」，无需生成素材或下载 ONNX。后训练包包括 14 库的 PyTorch 权重、名称目录、特征和形状索引、排序配置、YOLO 预训练文件、10,000 张合成训练图与 300 张验证图及其标注。截图校对页的图标预览由形状索引生成。

| 要解决的问题 | Studio 训练模式 | 后训练包使用的资源 |
| --- | --- | --- |
| 漏检、误检、位置偏差 | 仅 YOLO 定位 | 混合截图图块和合成训练图，使用第 0 张 CUDA 显卡 |
| 框正确但名称易混淆 | 仅名称识别 | 固定主干网络，用已命名裁片和相近异名特征微调输出投影，同步更新参考向量。支持 CPU 或 CUDA |
| 两类问题都有 | 定位与名称识别 | 先更新名称识别，再微调定位模型 |

这是面向现有类别的微调包，不含原始字体、图标源文件、私人截图或审核记录。语义审核和从头重建图库需要单独准备原始数据。请勿在后训练目录运行 `build_icons`、`generate_ui` 或 `feature_data` 覆盖配套资源。自行维护单库训练环境的用户仍可按[开发指南](structure.md#重建-studio-初始资源)准备资源，原有微调流程保持不变。

名称微调只学习当前图库中的名称。图库中没有的图标可标为 `unknown` 参与定位训练。若要增加类别，先扩充图库并重建索引，参见[多库训练与评测](structure.md#多库训练与评测)。

## 校对截图

在 Windows 双击 [Open-IconLens.cmd](../Open-IconLens.cmd)，或从仓库根目录运行以下命令，打开 [本地 Studio](http://127.0.0.1:8765/)。关闭服务窗口或按 Ctrl+C 停止。

```powershell
.\.venv\Scripts\python.exe scripts/run.py studio_server
```

1. 拖放或粘贴 PNG、JPEG、WebP 图片，也可点击「截屏 · 3 秒」截取 Windows 主屏。先隐藏敏感内容。请求上限 32 MiB，图片上限 2400 万像素。
2. 选中图标框，点候选名称或输入别名后回车。拖动框或角点修正位置和大小。「补框」添加漏检，Delete 删除误报，Ctrl+Z 撤销。
3. 核对整张图后点击「确认入库」。原图和标注保存在 `datasets/reviewed/`。重新打开同一截图时，再次确认会更新原记录。「导出 JSON」只导出文件。
4. 在「标注库」重开记录。切换模型后点击「重新识别」查看新预测，原标注在再次确认前保留。

## 训练、验证与回滚

1. **检查分组。** 第一张确认图进入训练集，第二张不同图进入测试集，之后逐步接近 8∶2。同一张图重复确认只更新标注。建议用不同页面、主题和缩放比例，避免相邻截图分到两组。只有确认整张图确实没有图标时，才保留空标注作为负样本。
2. **启动训练。** 打开「训练与对比」，确认基准版本，按上表选择模式，点击「一键再训练」。至少需要一张训练图。「仅名称识别」要求训练集中有已命名图标。联合训练缺少名称时只更新定位模型。
3. **查看结果。** 默认每个选中的模型微调 2 轮。训练开始时会固定数据快照，随后新增的标注下次生效。保持服务运行，可在「训练记录」中查看进度和日志。没有独立测试图时只生成候选模型，无法据此判断提升。
4. **决定是否启用。** 在相同测试截图上查看新旧模型。优化漏检时同时检查误报数，优化名称时同时查看「定位且命名正确」，避免只看已匹配图标的命名准确率。跨次训练用「统一评测排行榜 → 一键评测全部版本」比较，系统会排除已登记训练清单中的同图截图。
5. **切换或回滚。** 训练不会自动切换模型。点击「启用新模型」后，对已打开的截图点「重新识别」。效果不理想时点「回滚上一版」。后续微调从 Studio 当前默认权重继续，不会修改 SDK 下载的正式版。

每次训练的 `models/experiments/<任务编号>/` 下包含 `train.log`、`weights/` 和 `snapshot/`，有测试集时另有 `report.json`。快照含原始截图，请妥善保存。版本选择记录在 `models/experiments/default.json`，回滚依赖对应的权重目录。

## 命令行微调与 SDK 部署

完成标注入库后，可用命令行代替网页训练。下面以仅修正漏检为例。将 `detector` 换成 `features` 可只训练名称，换成 `both` 可联合训练。若已在网页完成训练，请跳过这段命令，直接使用该任务的 `weights/` 目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/run.py retrain_reviews --only detector --out models/candidate
if ($LASTEXITCODE -ne 0) { throw "查看训练目录下的 train.log" }
```

使用后训练包时，命令行会把两个权重、`index.npz` 和 `ranking.json` 导出到 `models/candidate/`。网页训练则把这四个文件放在 `models/experiments/<任务编号>/weights/`，请相应替换示例中的路径。未训练的权重沿用基准版本。自行构建的单库模型只导出两份权重，还需从对应的初始目录复制 `index.npz`。

在训练环境中运行 `& $py -m pip install -e .` 安装 SDK，再显式传入候选目录。若要恢复 SDK 的正式版模型，重新创建 `IconLens()` 实例即可。将示例路径换成自己的截图。

```python
from iconlens import IconLens

model = IconLens("models/candidate")
result = model.predict("screen.png")
print([(icon["name"], icon["bbox"]) for icon in result["icons"]])
```

如果部署环境只运行 ONNX，在训练机上导出到尚不存在的目录，再通过 `IconLens("models/candidate-onnx")` 加载。导出会复制排序配置，不会自动发布或替换正式版。Studio 的 PyTorch 评测和 ONNX 的候选筛选逻辑有差异，部署前请再用最终格式检查业务截图。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements/onnx.txt
& $py scripts/run.py export_onnx --source models/candidate --out models/candidate-onnx
```
