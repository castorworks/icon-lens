# IconLens

IconLens 在本机识别桌面和手机截图中的图标，返回名称、候选列表和原图坐标。Python SDK 与模型的当前版本均为 **1.0.0**。

[下载正式版](https://github.com/castorworks/icon-lens/releases/tag/v1.0.0) · [离线安装与校验](model-releases/README.md) · [用自己的截图做后训练](docs/studio.md) · [开发与测试](docs/structure.md)

数据开发 · [Iconify 数据集](docs/iconify.md) · [跨库语义审核](docs/semantics.md) · [全量训练与评测](docs/structure.md#多库训练与评测)

## 安装与识别

推荐在 Python 3.11–3.13 的新虚拟环境中安装。通过 Git 安装，无需登录。

```shell
python -m pip install "git+https://github.com/castorworks/icon-lens.git@sdk-v1.0.0"
```

```python
from iconlens import IconLens

model = IconLens()  # 同一进程复用一个实例
result = model.predict("screen.png")
print(model.device)
for icon in result["icons"]:
    print(icon["name"], icon["center"], icon["bbox"])
```

模型按以下顺序加载，截图始终在本机处理。

1. **本地缓存**。先校验 `~/.cache/iconlens/v1.0.0/` 中的文件。缓存完整时直接使用，无需联网或登录。
2. **[Hugging Face](https://huggingface.co/riclava/icon-lens)**。匿名下载固定版本的 5 个文件，共约 687 MB。
3. **[GitHub Release](https://github.com/castorworks/icon-lens/releases/tag/v1.0.0)**。首选源不可用或 SHA-256 不匹配时，自动改用约 450 MB 的 ZIP。两种来源使用同一套文件校验值。

`predict` 接受图片路径或 PIL 图像，返回 `width`、`height` 和 `icons`。坐标以校正 EXIF 方向后的左上角为原点，`bbox` 顺序为左、上、右、下。`confidence` 表示检测置信度。传入 `keep_unknown=True` 可保留未命名框。

## 用自己的截图做后训练

如果图标漏检、误检或名称不准，可以在 Studio 校对截图，再微调定位模型、名称模型或两者。**SDK 下载的 ONNX 包只用于推理。** 在全新 `main` 工作区安装 Studio 依赖后，运行 `python scripts/run.py setup_training` 即可从 [Hugging Face](https://huggingface.co/riclava/icon-lens/tree/main/post-training/v1.0.0) 安装配套的 PyTorch 权重、索引和合成训练数据。参见[后训练与部署指南](docs/studio.md)。

## 选择设备

| 构造参数 | 行为 |
| --- | --- |
| `device="auto"`（默认） | 优先 NVIDIA CUDA。不可用时切到 CPU，推理遇到设备错误时用 CPU 重试一次 |
| `device="cpu"` | 跳过 GPU 探测 |
| `device="cuda"` 或 `device="cuda:1"` | 使用第一张或指定编号的 GPU，不可用时报错 |

用 `model.device` 查看当前设备，用 `model.fallback_reason` 排查回退原因。Windows 和 Linux x86-64 上的 Python 3.11–3.13 默认安装支持 CUDA 的运行库。GPU 还需要兼容的 NVIDIA 驱动、CUDA 12 和 cuDNN 9。其他平台或更高 Python 版本默认使用 CPU 运行库。

已安装早期 SDK 1.0.0 的项目请按[升级说明](model-releases/README.md)安装构建 4。详见[版本说明](model-releases/v1.0.0/README.md)。

## 许可

项目代码及适用权重按 [AGPL-3.0](LICENSE) 发布。第三方资源遵循各自条款，详见[第三方声明](THIRD_PARTY_NOTICES.md)。
