# Iconify 图标数据集

在仓库根目录使用 Python 3.11 以上版本运行。所有产物位于 Git 忽略的 `datasets/iconify/`，独立于现有模型、索引和截图数据。源码构建命令不会安装进 SDK。

## 构建和检索

```powershell
python -m pip install -r requirements/base.txt
python scripts/run.py build_iconify --workers 8
python scripts/run.py recognize --iconify lookup search --size 32
python scripts/run.py recognize --iconify match datasets/iconify/icons/lucide/32/search.png
python scripts/run.py generate_ui --iconify
```

重复构建会复用校验通过的缓存并重新渲染图标。使用 `--offline` 时只读取本地缓存。以下命令会逐字节核对现有文件，通过后更新目录、索引和汇总。

```powershell
python scripts/run.py build_iconify --offline --verify
```

## 构建产物

按[当前配置](../configs/iconify.json)构建后，共有 71,058 个变体，每个变体渲染 14 种尺寸，共 994,812 张 PNG。要合并原库，运行 `python scripts/run.py semantics`，详见[跨库语义字典](semantics.md)。

- `raw/` 保存构建缓存。
- `svg/<库>/<原名>.svg` 保留原始坐标系。`icons/<库>/<尺寸>/<原名>.png` 由 resvg 从矢量独立渲染，使用与现有库一致的 14 种尺寸。隐藏项不进入目录，纯名称别名不另渲染。
- `summary.json` 记录版本、数量和数据划分。`catalog.json` 的 `icons` 数组按 `id` 唯一标识变体，路径相对仓库根目录。`name` 去除已知样式和原生尺寸后映射部分常用同义词，例如 search 对应 magnifying-glass。保留原名、别名和分类。名称尚未逐个进行语义审核。
- `index.npz` 使用 32 像素透明度图构建形状索引，收录全部变体。默认 SDK 和 Studio 仍使用原模型。库内查询不能衡量跨库泛化。
- `split` 按全部尺寸的 Alpha 像素是否完全一致去重。验证池只用前缀为 `lucide` 的图标，重复项通过 `duplicate_of` 指向保留项。各池计数见 `summary.json`。近似形状和同义图标仍可能跨集合出现。

## 检测训练

`generate_ui --iconify` 沿用项目的合成界面生成器，需要 Arial 和 Arial Bold 字体。按上述两个池随机采样，产生 10,000 张训练图和 300 张验证图，单类 YOLO 标签为 icon。采样不保证每个变体都出现。数据配置为 `datasets/iconify/ui/data.yaml`。移动仓库后重新生成以更新绝对路径。

如需训练，准备项目的 YOLO 环境与预训练权重，指定独立输出位置。

```powershell
python scripts/run.py train_detector --data datasets/iconify/ui/data.yaml --output models/experiments/iconify-detector.pt
```
