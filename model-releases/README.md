# 模型安装与校验

[在线快速上手](../README.md) · [v1.0.0 发布文件](https://github.com/castorworks/icon-lens/releases/tag/v1.0.0) · [版本与评测](v1.0.0/README.md)

## 自动下载

`IconLens()` 会校验本地缓存，缺失或损坏的文件从 [Hugging Face 固定快照](https://huggingface.co/riclava/icon-lens/tree/1687f0e462516a6673a6f2a5bd94a43b3fc92d9c) 匿名下载。下载或校验失败时回退到 GitHub Release 获取完整 ZIP。设置 `HF_HUB_OFFLINE=1` 可跳过 Hugging Face。要完全禁用下载，显式传入本地模型目录。

## 升级已有环境

SDK 1.0.0 构建 4 支持公开下载，兼容已有的模型缓存。旧版本请强制重装。推荐新建虚拟环境，避免 `onnxruntime` 与 `onnxruntime-gpu` 共用同一导入路径。

```shell
python -m pip install --force-reinstall --no-cache-dir "git+https://github.com/castorworks/icon-lens.git@sdk-v1.0.0"
```

支持 CUDA 的平台如果缺少 CUDA 12 和 cuDNN 9 运行库，可在新环境中使用以下安装命令。NVIDIA 驱动由系统提供。

```shell
python -m pip install "castorworks-iconlens[cuda] @ git+https://github.com/castorworks/icon-lens.git@sdk-v1.0.0"
```

## 离线部署

从上方发布页取得 wheel、模型 ZIP 和 `SHA256SUMS-build4.txt`，核对 SHA-256。目标机断网时，先在平台和 Python 版本相同的联网环境中下载依赖。

```shell
python -m pip download -d vendor ./castorworks_iconlens-1.0.0-4-py3-none-any.whl
```

将 `vendor/` 和模型 ZIP 复制到目标机，在新的虚拟环境中执行以下命令。

```shell
python -m pip install --no-index --find-links vendor ./vendor/castorworks_iconlens-1.0.0-4-py3-none-any.whl
python -m zipfile -e iconlens-onnx-v1.0.0.zip models/iconlens
```

```python
from iconlens import IconLens

model = IconLens("models/iconlens")
```

显式指定目录会跳过自动下载。目录中应同时保留 `detector.onnx`、`encoder.onnx`、`features.npz`、`index.npz` 和 `ranking.json`。缺少最后一个文件时，候选筛选与重排不会启用。

## 从仓库校验并解压

在仓库根目录运行以下命令，可替代上面的普通解压步骤。[校验工具](verify.py) 先检查 ZIP 摘要，再按[清单](v1.0.0/manifest.json)检查解压后的每个文件。`--restore` 必须指向尚不存在的目录。

```shell
python model-releases/verify.py v1.0.0 --archive iconlens-onnx-v1.0.0.zip --restore models/iconlens
```

自动下载的缓存根目录可通过 `ICONLENS_CACHE_DIR` 修改。校验失败时 SDK 会重新下载，请先检查网络连接。加载旧版 PyTorch 模型时，安装 SDK 的 `[torch]` 可选依赖，并将含 `icon-detector.pt`、`icon-features.pt`、`index.npz` 的目录传给 `IconLens`。两种模型请分目录保存，同目录下优先加载 ONNX。
