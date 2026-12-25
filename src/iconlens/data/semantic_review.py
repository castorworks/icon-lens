"""Replay local Studio decisions over the unmodified source catalogs."""

import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime

from iconlens.core.paths import ROOT
from iconlens.data.semantics import rules

JOURNAL = ROOT / "datasets/semantic-review/decisions.json"


def read_log(path=JOURNAL):
    return (
        json.loads(path.read_bytes())
        if path.exists()
        else {"revision": 0, "events": []}
    )


class Review:
    def __init__(self, rows, events=()):
        groups = defaultdict(list)
        for row in rows:
            groups[row["name"]].append(row)
        self.groups = dict(groups)
        self.labels = dict(rules()[0])
        self.confirmed = set()
        for event in events:
            self.apply(event)

    def prepare(self, payload):
        action = payload.get("action")
        names = payload.get("names")
        if action not in ("rename", "split", "move", "merge", "confirm"):
            raise ValueError("不支持的审核操作")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(n, str) and n in self.groups for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("请选择有效且不重复的语义")
        event = {
            "action": action,
            "names": names,
            "at": datetime.now(UTC).isoformat(),
        }
        if action == "move":
            if len(names) != 2 or payload.get("target") != names[1]:
                raise ValueError("请选择不同的来源和目标语义")
            event["target"] = names[1]
        if action in ("rename", "split"):
            target = payload.get("target")
            if (
                len(names) != 1
                or not isinstance(target, str)
                or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", target)
                or len(target) > 96
            ):
                raise ValueError("主名请使用小写字母、数字和连字符，最长 96 个字符")
            if target in self.groups and (action == "split" or target != names[0]):
                raise ValueError("主名已存在，请换一个名称或使用合并")
            zh = payload.get("zh", "")
            if (
                not isinstance(zh, str)
                or len(zh) > 64
                or any(ord(c) < 32 for c in zh)
                or zh.strip().startswith(("=", "+", "-", "@"))
            ):
                raise ValueError("请检查中文名，最多 64 个字符")
            event.update(target=target, zh=zh.strip())
        if action in ("split", "move"):
            ids = payload.get("ids")
            available = {r["id"] for r in self.groups[names[0]]}
            if (
                not isinstance(ids, list)
                or not all(isinstance(i, str) for i in ids)
                or not ids
                or not set(ids) < available
            ):
                raise ValueError("请选择部分变体，原语义至少保留一个变体")
            event["ids"] = sorted(set(ids))
        if action == "merge":
            if len(names) < 2 or payload.get("target") not in names:
                raise ValueError("至少选择两个语义，并指定要保留的主名")
            event["target"] = payload["target"]
        event["signature"] = self.signature(names)
        return event

    def signature(self, names):
        digest = hashlib.sha256()
        for n in names:
            digest.update(
                json.dumps(
                    [n, sorted(r["id"] for r in self.groups.get(n, ()))]
                ).encode()
            )
        return digest.hexdigest()

    def apply(self, event):
        names = event["names"]
        if self.signature(names) != event["signature"]:
            raise ValueError(
                "图标来源已变化，审核记录与当前目录不匹配，请核对 " + names[0]
            )
        action = event["action"]
        if action == "confirm":
            self.confirmed.update(names)
            return
        target = event["target"]
        if target not in names and target in self.groups:
            raise ValueError("目标名称与新目录冲突 " + target)
        self.confirmed.difference_update(names)
        label = dict(self.labels.get(target if action == "merge" else names[0], {}))
        keywords = set(label.get("keywords", []))
        if action in ("split", "move"):
            ids = set(event["ids"])
            old = self.groups[names[0]]
            moved = [r for r in old if r["id"] in ids]
            self.groups[names[0]] = [r for r in old if r["id"] not in ids]
            if action == "move":
                # Do not make the mistaken source class an alias of the destination.
                self.groups[target] = self.groups[target] + [
                    {
                        **r,
                        "name": target,
                        "aliases": sorted(
                            {r["original_name"], r["base_name"], *r["aliases"]}
                            - {target}
                        ),
                    }
                    for r in moved
                ]
                return
            keywords.clear()
        else:
            moved = []
            for name in names:
                moved.extend(self.groups.pop(name))
                previous = self.labels.pop(name, {})
                keywords.update(previous.get("keywords", []))
                if previous.get("zh") and previous.get("zh") != event.get(
                    "zh", label.get("zh")
                ):
                    keywords.add(previous["zh"])
        if action != "merge":
            label.pop("zh", None)
            if event["zh"]:
                label["zh"] = event["zh"]
        label["keywords"] = sorted(keywords)
        self.labels[target] = label
        self.groups[target] = [
            {
                **r,
                "name": target,
                "aliases": sorted({r["name"], *r["aliases"]} - {target}),
            }
            for r in moved
        ]

    def rows(self):
        return [r for group in self.groups.values() for r in group]
