# 跨库统一语义字典

## 在 Studio 审核

双击 `Open-IconLens.cmd`，点击顶部的 **语义审核**。新标签页会读取两个源目录，首次加载需要几秒。也可在 Studio 运行时直接访问 [本机审核页](http://127.0.0.1:8765/semantics)。

1. 左侧可按主名、别名、中文名或完整 ID 搜索，筛选待确认、已确认、有歧义、跨库语义和来源库。点击名称查看 14 库对照，窄窗口可在对照区横向滚动。悬停或聚焦图标查看原名和样式。
2. **合并**时勾选左侧至少两个语义，选择保留的主名。切换搜索词和翻页会保留勾选。合并后原主名仍可搜索。
3. 点击对照区内的变体或列标题，选中部分图标后，**拆分**到新主名或**迁移**至已有英文主名。原语义至少保留一个变体。两组均回到待确认，保留源 ID、图片和原名。
4. **改名**可只改中文名，也可修改英文主名。合并、拆分和改名后，受影响的语义需要重新确认。
5. 检查完当前语义后点击 **确认语义**，或在左侧勾选多项后点击 **批量确认**。本页全选只勾选当前页。**撤销**会撤销最后一笔操作，批量操作也会整体撤销。

保存的决定写入 `datasets/semantic-review/decisions.json`，刷新或重启后仍有效。该文件不由 Git 跟踪，迁移时需要随数据备份。若其他页面先保存了修改，刷新后再操作。不要在审核期间替换来源数据。

点击 **更新统一索引** 或运行 `python scripts/run.py semantics` 后，审核结果才会写入统一目录、字典、对照表和索引。未确认的语义也会保留。若更新后撤销，需要再次更新。此操作不会修改源库或训练模型。

## DeepSeek 图文审核

在审核页点击 **AI 审核**，或勾选左侧语义后点击 **AI 批量审核**。若没有勾选，左侧 **AI 审核筛选结果** 覆盖当前筛选的全部页。启动前检查语义数量、请求上限和计费设置。只有点击 **启动后台审核** 或继续、重试现有任务才会请求外部服务。

- 选择 2–4 个语义时会互作对照。更多语义时，每项只从本批共享歧义词的语义中选择最多三个对照组。每个请求包含主组全部变体，最多 144 个图标。超出时跳过放不下的对照组。主组自身超限时需要人工处理。
- 服务端将已选择的库内图标渲染为带编号的黑白拼图，连同来源 ID、语义名称和分类发给 `https://aiapi.un-net.com/v1/chat/completions`，模型为 `deepseek-flash`。不会发送桌面截图、标注库、模型权重或本机文件路径。请只选择允许提交给外部服务的图标，请求可能计费。
- 点击结果可查看对应图标、模型自评、中文理由和建议。**采纳建议** 会预填现有审核对话框，核对后再保存。拆分编号只能引用主组，合并目标只能是实际参与对照的语义。无法判断的结果交给人工处理。
- **独立复审** 默认开启。第二次请求使用同一模型，组内图标倒序排列且不传初审答案。两轮按源 ID 对齐。动作、目标或变体集合有分歧时转人工。展开审核依据可查看两轮原始理由，复审编号在每组内反向计算。模型自评分数未经校准。
- **自动纠错** 默认关闭。例：同时选中 `trash` 与 `delete-left`，勾选自动纠错。只有两轮都建议迁移同一组具体变体到同一实际对照组、两轮自评均不低于 95%、两组都未确认且原组仍有变体时才会执行。单项无对照时不能迁移。合并、改名和拆到新主名仍需人工采纳。
- **自动确认** 默认关闭。勾选后自动确认无歧义、尚未确认、建议通过且自评至少 95% 的项。启用复审时两轮都必须满足条件。自动操作逐项保存，可按相反顺序撤销。保存后更新统一索引才会影响检索。
- 最近一次建议保存在 `datasets/semantic-review/vision/`。已有建议可点击 **独立复审**，保留原对照组。初审可复用有效缓存，复审单独请求。要完全重跑请勾选重新初审。

### 后台任务与费用

顶部 **后台任务** 显示任务历史、当前语义、初复审进度、分歧、自动处理和失败数。点击明细中的名称可回到语义页。一次只运行一个批次。关闭页面不停止服务端任务，Studio 服务需要保持运行。暂停或取消不会中断在途 HTTP 请求，也不会撤销已应用的操作。取消后不可继续。

任务和每轮检查点保存在 `datasets/semantic-review/jobs.sqlite3`。服务异常退出后重新打开 Studio，点击 **继续审核** 从未保存的步骤恢复。在途请求若已计费但响应未保存，续审可能再次计费。输入变化后失效的项需重新创建任务。临时网络错误、限流、模型输出截断或编号错误等会等待 2 秒、4 秒后各重试一次，最后一次关闭深度思考。鉴权失败会暂停。任务结束后可以只重试失败项。

任务详情显示后台批次的输入、缓存命中和输出 Token、调用与自动重试次数。网关明确提供金额和支持的币种时显示实报。新建时可填写每百万 Token 的单价，也可在任务暂停或结束后点击 **补录单价** 重算，不会调用模型。估算按未命中输入、缓存命中输入和输出三项相加，缓存单价留空时按普通输入计。未返金额又无单价时显示待核价，缺失用量不会作为免费请求。统计仅覆盖后台任务，包括失败重试时网关返回的用量，未包括早期前台试审和其他 API 客户端的开销。

密钥由 Studio 服务端读取。优先使用进程环境变量 `ICONLENS_LLM_KEY`，Windows 下也可使用当前用户 DPAPI 保护的 `%LOCALAPPDATA%\IconLens\un-net.dpapi`。更换密钥时在 PowerShell 7 中运行以下代码，按提示输入新密钥。环境变量优先于文件。

```powershell
$dir = Join-Path $env:LOCALAPPDATA 'IconLens'
New-Item -ItemType Directory -Force $dir | Out-Null
$key = Read-Host 'API Key' -MaskInput
$bytes = [Text.Encoding]::UTF8.GetBytes($key.Trim())
$protected = [Security.Cryptography.ProtectedData]::Protect($bytes, $null, [Security.Cryptography.DataProtectionScope]::CurrentUser)
[IO.File]::WriteAllBytes((Join-Path $dir 'un-net.dpapi'), $protected)
Remove-Variable key, bytes, protected
```

## 命令行查询

准备好原库的 catalog.json 和 PNG，以及[Iconify 数据集](iconify.md)后，在仓库根目录运行以下命令。构建只读取本地数据，统一产物写入 `datasets/unified/`。原版保留原始标签。`--iconify` 和 `--unified` 共用归一化规则，分别覆盖 13 和 14 个库。

```powershell
python scripts/run.py semantics
python scripts/run.py semantics 搜索
python scripts/run.py semantics apple
python scripts/run.py semantics lucide:delete
python scripts/run.py recognize --unified lookup canonical:trash --size 32
python scripts/run.py recognize --unified match datasets/iconify/icons/ep/32/setting.png
```

## 如何选标签

统一训练标签取自 `catalog.json` 的 `name`。用 `id` 追溯具体变体，用 `library`、`original_name` 和 `base_name` 追溯来源和去样式后的原名。PNG 路径相对仓库根目录。原库的 SVG 路径沿用其素材目录约定。原库标识为 `fa`，完整 ID 例如 `fa:solid:house`。新库 ID 例如 `fluent:home-24-regular`。

查询支持大小写、空格、下划线和短横线归一化。裸词返回全部相关概念，`canonical:主名` 精确定位一个概念，`库名:原名` 优先使用原始名称。限定来源只用于辨义，lookup 会返回该概念在所有库里的图片。遇到歧义先用 semantics 查看各候选，避免把查询结果直接当成同一类。

| 输入 | 统一主名 | 含义 |
|---|---|---|
| search、搜索、放大镜 | magnifying-glass | 跨库搜索 |
| setting、settings、cog | gear | 设置 |
| fa:apple、ant-design:apple-filled | apple | 公司标志 |
| lucide:apple、ep:apple | apple-whole | 水果 |
| lucide:delete | delete-left | 退格 |
| fluent:delete、ep:delete | trash | 垃圾桶 |
| fa:x、lucide:x、ant-design:x | x、xmark、x-twitter | 字母、关闭、平台标志 |

## 输出与维护

- `glossary.tsv` 按来源数降序排列，适合用表格软件查看跨库对照。名称列建议按文本导入，保留数字和日期形式的名称。
- `dictionary.json` 包含概念表 concepts、检索词表 terms 和原名映射 by_source。每个概念保留别名及分库基础名。中文名和类别只在已配置时提供。
- `ambiguities.json` 列出对应多个概念的检索词，包含带来源的历史别名冲突。`summary.json` 的 ambiguous_terms 仅统计不带来源的歧义词。
- `index.npz` 是按统一名称分组的 32 像素形状索引，包含所有样式及重复参考图。原数据中的 split 只对Iconify 检测集有效，不能直接作为跨库训练划分。SDK、Studio 和已发布的模型不受影响。

编辑 [configs/semantics.txt](../configs/semantics.txt) 后重新构建。每个分组下按 `主名|中文|来源词|额外检索词` 填写，后两列可省略，多词以空格分隔。规则优先级依次为带来源的完整原名、带来源的基础名、Iconify 通用基础名。原库只有显式指定 `fa:` 才会重命名。对 Phosphor、Tabler、Carbon 和 Ionicons 的品牌前后缀按 [品牌名清单](../configs/brand-names.txt) 归一化。缺少规则时保留基础名，同名默认同类。别名和额外检索词不会自动触发合并。遇到同名异义时添加来源限定规则，并在 [单元测试](../tests/unit/test_semantics.py) 中记录案例。

长尾名称和别名仍可能有歧义。库内图片回查用于验证索引与标签一致性，实际截图识别能力需要独立评测。

## 数据集打包

先更新统一索引，再执行 `python scripts/run.py package_dataset`。默认输出到 `outputs/dataset-releases/`，包含 ZIP、校验摘要和独立验证脚本。审核版本在打包期间发生变化时，需要重新生成。请勿将图标、审核记录和密钥提交到 Git。训练步骤见[全量训练与评测](structure.md#多库训练与评测)。
