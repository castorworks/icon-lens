"""Package the unified dataset for internal handover. The archive stays out of Git."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from iconlens.core.paths import ROOT
from iconlens.data import dataset_verify
from iconlens.data.semantic_review import read_log

OUT = ROOT / "outputs/dataset-releases"
FILES = (
    "datasets/unified/catalog.json",
    "datasets/unified/dictionary.json",
    "datasets/unified/glossary.tsv",
    "datasets/unified/ambiguities.json",
    "datasets/unified/index.npz",
    "datasets/unified/summary.json",
    "datasets/semantic-review/decisions.json",
    "datasets/iconify/catalog.json",
    "datasets/iconify/summary.json",
    "datasets/iconify/ATTRIBUTION.md",
)
TREES = (
    "datasets/icons",
    "datasets/iconify/icons",
    "datasets/iconify/svg",
    "datasets/iconify/licenses",
)
EXCLUDED = (
    "datasets/iconify/raw: 本地构建缓存",
    "datasets/semantic-review/jobs.sqlite3 与 vision/: AI 批次日志和缓存，非交付内容",
    "datasets/ui、datasets/screens、datasets/reviewed、datasets/features: 本项目自用的训练、测试与标注数据",
    "原库 SVG 源文件: 位于本地 icon_assets 目录，未打包；catalog 里的 svg 字段对 fa 行没有对应文件",
)
README = """# IconLens 统一语义数据集（内部交接）

生成时间：@@created@@　审核版本：`review_revision = @@revision@@`

本包由 `castorworks/icon-lens` 生成，路径与仓库同构，`catalog.json` 中的 `png` 模板（把
`{size}` 换成 12 到 128 的边长）直接指向包内的 `datasets/...` 文件。

## 内容

| 路径 | 说明 |
|---|---|
| `datasets/unified/catalog.json` | 变体记录：id、库、样式、原始名、主名、别名、PNG 模板、摘要、划分 |
| `datasets/unified/dictionary.json` | 概念表、检索词表、原名映射，含人工确认标记 `confirmed` |
| `datasets/unified/glossary.tsv` | 14 库对照表，建议按文本导入表格软件 |
| `datasets/unified/ambiguities.json` | 一对多的检索词 |
| `datasets/unified/index.npz` | 32 像素形状索引：`vectors`（576 维 float32 单位向量）、`names`、`styles` |
| `datasets/unified/summary.json` | 本次构建的统计数据 |
| `datasets/semantic-review/decisions.json` | 语义审核日志，revision 与 `summary.json` 一致 |
| `datasets/icons/` | 原库 9 种样式、14 种尺寸的 PNG |
| `datasets/iconify/{icons,svg}/` | 图标变体的 PNG 与 SVG |
| `manifest.json` | 逐文件 SHA-256 与每个目录树的摘要 |
| `verify.py` | 校验与解包脚本，仅依赖标准库 |

## 校验

```powershell
python verify.py --archive icon-lens-dataset-r@@revision@@.zip
python verify.py --archive icon-lens-dataset-r@@revision@@.zip --extract D:\\icon-lens-dataset
python verify.py D:\\icon-lens-dataset
```

压缩包的 SHA-256 应与发送方给的 `icon-lens-dataset-r@@revision@@.zip.sha256` 一致：

```powershell
Get-FileHash icon-lens-dataset-r@@revision@@.zip -Algorithm SHA256
```

## 未包含

@@excluded@@
"""


def check_published():
    summary = json.loads((ROOT / "datasets/unified/summary.json").read_bytes())
    published = summary.get("review_revision")
    journal = read_log()["revision"]
    if published != journal:
        raise ValueError(
            f"统一索引未同步：索引 review_revision={published}，审核日志 revision={journal}。"
            "请先运行 python scripts/run.py semantics 再打包。"
        )
    return journal


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def entry(name, compress, stamp):
    info = ZipInfo(name, date_time=stamp)
    info.compress_type = compress
    info.external_attr = 0o644 << 16
    return info


def write_small(archive, name, data, compress, stamp):
    archive.writestr(entry(name, compress, stamp), data)
    return hashlib.sha256(data).hexdigest()


def write_stream(archive, path, name, compress, stamp):
    value = hashlib.sha256()
    with (
        path.open("rb") as source,
        archive.open(entry(name, compress, stamp), "w") as target,
    ):
        for chunk in iter(lambda: source.read(1 << 20), b""):
            value.update(chunk)
            target.write(chunk)
    return value.hexdigest()


def build(out=None, log=print):
    out = OUT if out is None else out
    revision = check_published()
    out.mkdir(parents=True, exist_ok=True)
    # A failed rebuild must not truncate an existing handover of the same revision.
    with TemporaryDirectory(dir=out) as temp:
        archive = _stage(Path(temp), revision, log)
        if check_published() != revision:
            raise ValueError("打包期间审核版本发生变化，请重新构建数据包")
        for path in (
            archive,
            archive.with_suffix(".zip.sha256"),
            archive.with_name("verify.py"),
        ):
            path.replace(out / path.name)
    result = out / archive.name
    log(f"已生成 {result}")
    return result


def _stage(out, revision, log):
    moment = datetime.now(UTC)
    created = moment.isoformat()
    stamp = (moment.year, moment.month, moment.day, moment.hour, moment.minute, 0)
    archive_name = f"icon-lens-dataset-r{revision}.zip"
    target = out / archive_name
    files, trees, total, size = {}, {}, 0, 0
    with ZipFile(target, "w", allowZip64=True) as archive:
        for rel in FILES:
            path = ROOT / rel
            if not path.is_file():
                raise ValueError(f"缺少 {rel}")
            compress = ZIP_DEFLATED if path.suffix in (".json", ".tsv") else ZIP_STORED
            files[rel] = write_stream(archive, path, rel, compress, stamp)
            total += 1
            size += path.stat().st_size
        for root in TREES:
            folder = ROOT / root
            if not folder.is_dir():
                raise ValueError(f"缺少目录 {root}")
            lines, count, volume = [], 0, 0
            for path in sorted(folder.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(ROOT).as_posix()
                data = path.read_bytes()
                compress = ZIP_STORED if path.suffix == ".png" else ZIP_DEFLATED
                lines.append((rel, write_small(archive, rel, data, compress, stamp)))
                count += 1
                volume += len(data)
            if not count:
                raise ValueError(f"目录为空 {root}")
            trees[root] = {
                "files": count,
                "bytes": volume,
                "sha256": dataset_verify.tree_digest(lines),
            }
            total += count
            size += volume
            log(f"{root}: {count} 个文件，{volume / 2**20:.1f} MiB")
        readme = (
            README.replace("@@revision@@", str(revision))
            .replace("@@created@@", created)
            .replace("@@excluded@@", "\n".join(f"- {item}" for item in EXCLUDED))
        )
        generated = {
            "README.md": readme,
            "verify.py": Path(dataset_verify.__file__).read_text(encoding="utf8"),
        }
        for name, text in generated.items():
            data = text.encode("utf8")
            files[name] = write_small(archive, name, data, ZIP_DEFLATED, stamp)
            total += 1
            size += len(data)
        summary = json.loads((ROOT / "datasets/unified/summary.json").read_bytes())
        manifest = {
            "name": "icon-lens-dataset",
            "format": 1,
            "created": created,
            "internal_only": True,
            "review_revision": revision,
            "source": {
                "repo": "castorworks/icon-lens",
                "variants": summary.get("variants"),
                "concepts": summary.get("concepts"),
                "confirmed": summary.get("confirmed"),
                "libraries": summary.get("libraries"),
            },
            "archive": {"name": archive_name, "files": total, "bytes": size},
            "files": files,
            "trees": trees,
            "excluded": list(EXCLUDED),
        }
        archive.writestr(
            entry("manifest.json", ZIP_DEFLATED, stamp),
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf8"),
        )
    checksum = digest(target)
    target.with_name(archive_name + ".sha256").write_text(
        f"{checksum}  {archive_name}\n", encoding="utf8"
    )
    # The verifier is also archived; a copy beside the archive avoids extracting first.
    target.with_name("verify.py").write_text(
        Path(dataset_verify.__file__).read_text(encoding="utf8"), encoding="utf8"
    )
    log(f"{archive_name} · {total} 个文件 · {size / 2**20:.1f} MiB · sha256 {checksum}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
