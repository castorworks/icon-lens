# 开发与测试

[SDK 快速上手](../README.md) · [Studio 使用指南](studio.md) · [正式版校验](../model-releases/README.md)

## 环境与目录

以下 PowerShell 命令在仓库根目录执行。只开发 SDK 时安装当前包即可。使用 Studio 时还需安装训练依赖，仓库提供的训练配置面向 Windows、Python 3.11 和 CUDA。

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e .
& $py scripts/run.py --help
& $py -m pip install -r requirements/studio.txt
```

| 路径 | 用途 |
| --- | --- |
| `src/iconlens/runtime.py`、`model_cache.py` | SDK 入口和模型下载校验 |
| `src/iconlens/detection/`、`recognition/` | 定位、检索、设备选择与排序 |
| `src/iconlens/data/`、`training/`、`evaluation/` | 数据构建、微调和评测 |
| `src/iconlens/api/`、`versions/`、`studio/` | Studio 后端、版本管理和前端 |
| `models/stock/`、`models/pretrained/` | Studio 初始资源和预训练权重 |
| `datasets/`、`models/experiments/`、`outputs/` | 本地数据、实验和推理结果 |

如果已有 `models/catalog.json`，初始资源整套从 `models/` 读取。初始目录应含 `catalog.json`、`index.npz`、`icon-detector.pt` 和 `icon-features.pt`。这些文件由 Git 忽略。SDK 的 ONNX 包不能直接用作 Studio 训练权重。

## 本地检索与整屏检测

```powershell
& $py scripts/run.py recognize lookup home --size 24
& $py scripts/run.py recognize match datasets/icons/regular/16/magnifying-glass.png --top 3
& $py scripts/run.py detect_screen datasets/screens/desktop.png --out outputs/screens
```

单图标裁片应保留几像素干净边距。整屏命令使用 Studio 默认模型，输出 JSON 和标注图。可用 `--weights` 和 `--features` 指定一对本地权重。

## 重建 Studio 初始资源

已有完整资源可跳过。重建会覆盖对应产物，请先备份。本地素材默认放在 `vendor/icons/`，目录下应有 `svgs/`、`metadata/` 和 `webfonts/`。要改用其他目录，在 Git 忽略的 `configs/local.toml` 中设置以下内容，重启 Studio 生效。

```toml
[paths]
icon_assets = 'D:/Assets/Icons'
```

准备好 Chrome、Arial 字体及 `models/pretrained/yolo11n.pt` 后，按顺序构建单库索引、检测器和特征模型。正式版的多库索引请从[发布包](../model-releases/README.md)获取。

```powershell
& $py scripts/run.py build_icons
& $py scripts/run.py recognize build
& $py scripts/run.py generate_ui
& $py scripts/run.py train_detector --device 0 --batch 16 --epochs 3
& $py scripts/run.py feature_data
& $py scripts/run.py train_features --epochs 10 --output models/base-features.pt
$stock = if (Test-Path models/catalog.json) { 'models' } else { 'models/stock' }
& $py scripts/run.py expand_features --source models/base-features.pt --output "$stock/icon-features.pt"
```

## 多库训练与评测

准备[统一目录](semantics.md)、全部尺寸的 PNG、CUDA 环境和 Studio 初始权重。安装 ONNX 导出依赖后，为每次训练指定一个新目录。

```powershell
& $py -m pip install -r requirements/onnx.txt
$run = "models/experiments/unified"
& $py scripts/run.py unified_views "$run/data"
& $py scripts/run.py unified_ui "$run/data"
& $py scripts/run.py train_pipeline $run
```

`train_pipeline` 依次训练定位和名称识别模型，再导出到 `$run/onnx`。可用 `--base` 指定含 `icon-detector.pt` 和 `icon-features.pt` 的目录。中断后只需重跑最后一条命令，保留同一批数据和初始权重。只做留出验证时可单独运行 `train_unified "$run/data" --pilot --epochs 1`。

如需增加浏览器字体参考向量，使用独立输出目录。下面的命令启用排序配置，并对两套模型运行相同的 CPU 截图评测。需先准备 `datasets/screens/` 下的截图和同名标注。

```powershell
$enhanced = "$run-enhanced"
& $py scripts/run.py enhance_unified $run $enhanced
Copy-Item configs/ranking.json "$enhanced/onnx/ranking.json"
& $py scripts/run.py compare_onnx "$run/comparison.json" "$run/onnx" "$enhanced/onnx"
& $py scripts/run.py library_screens "$run/data/catalog.json" "$run/libraries.json" "$enhanced/onnx"
```

## 验证

```powershell
& $py -m unittest tests.unit.test_devices tests.unit.test_model_cache tests.unit.test_ranking tests.integration.test_onnx
& $py -m pip wheel . --no-deps -w dist
```

在完整训练环境中可用 `screen_fixtures` 生成浏览器截图，再用 `evaluate_screens` 评测整屏结果、`benchmark_features --fresh` 评测单图标。均通过 `scripts/run.py` 调用。

ONNX 回归测试从 `models/releases/` 或 `dist/` 读取当前版本的模型 ZIP，使用本地截图核对[发布基线](../model-releases/v1.0.0/baseline.json)。缺少模型包或截图时跳过该项。

[完整回归脚本](../scripts/check.ps1) 还会运行 Studio 浏览器测试和短程 GPU 训练。需要 Chrome、训练数据、统一图标目录和一份示例训练记录。没有示例记录时可运行 `python scripts/run.py demo_training` 生成。日志保存在 `logs/regression-*/`。
