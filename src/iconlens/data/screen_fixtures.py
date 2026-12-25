"""Independent browser UI fixtures. Render local HTML with and without icon fonts."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageChops

from iconlens.core.paths import CATALOG, ICON_ASSETS, ROOT

SCREENS = ROOT / "datasets/screens"


def page(w, h, dark, mobile, variant):
    codes = {
        r["name"]: r["unicode"]
        for r in json.loads(CATALOG.read_text(encoding="utf8"))["icons"]
        if r["style"] == "solid"
    }
    bg, card, ink, soft, accent = (
        ("#101825", "#1b2738", "#e7eef8", "#9eb1c9", "#82b7ff")
        if dark
        else ("#f2f5fa", "#ffffff", "#152944", "#62728b", "#2366cc")
    )
    fonts = "".join(
        f"@font-face{{font-family:{style};src:url('{(ICON_ASSETS / f'webfonts/fa-{style}-{weight}.woff2').as_uri()}')}}"
        for style, weight in [("regular", 400), ("solid", 900)]
    )
    parts = [
        f"""<!doctype html><meta charset="utf-8"><style>{fonts}
    body{{margin:0;background:{bg};color:{ink};font:16px Arial}}
    div{{position:absolute;box-sizing:border-box;white-space:nowrap}}
    .card{{border-radius:16px;background:{card}}}
    </style>"""
    ]
    cells = []

    def block(x, y, width, height, color=card):
        parts.append(
            f'<div class="card" style="left:{x}px;top:{y}px;width:{width}px;height:{height}px;background:{color}"></div>'
        )

    def label(x, y, text, size=16, color=ink, bold=400):
        parts.append(
            f'<div style="left:{x}px;top:{y}px;font-size:{size}px;color:{color};font-weight:{bold}">{text}</div>'
        )

    def icon(x, y, name, size=20, color=ink):
        style = "solid" if (len(cells) + variant) % 3 == 0 else "regular"
        cells.append((x, y, name, size))
        parts.append(
            f'<div class="glyph" style="left:{x - 32}px;top:{y - 32}px;width:64px;line-height:64px;text-align:center;color:{color};font-family:{style};font-size:{size}px">&#x{codes[name]};</div>'
        )

    if variant in (5, 6):
        # Reserved after calibrating thresholds on the workspace screens.
        block(0, 0, w, 80)
        icon(34, 40, "sliders", 22, accent)
        label(67, 26, "偏好设置", 20, ink, 700)
        icon(w - 36, 40, "xmark", 20, soft)
        groups = [
            (
                "账户管理",
                [
                    "address-card",
                    "key",
                    "shield",
                    "fingerprint",
                    "credit-card",
                    "receipt",
                ],
                [
                    "个人资料",
                    "密码与登录",
                    "安全选项",
                    "生物识别",
                    "支付方式",
                    "交易记录",
                ],
            ),
            (
                "设备连接",
                ["wifi", "bluetooth", "laptop", "headphones", "plug", "battery-half"],
                ["无线网络", "蓝牙", "我的设备", "音频输出", "电源管理", "电池状态"],
            ),
            (
                "系统设置",
                [
                    "display",
                    "globe",
                    "keyboard",
                    "moon",
                    "universal-access",
                    "circle-info",
                ],
                [
                    "显示设置",
                    "语言与地区",
                    "输入方式",
                    "深色模式",
                    "辅助功能",
                    "关于系统",
                ],
            ),
        ]
        for j, (title, items, titles) in enumerate(groups):
            x = 20 if mobile else 30 + j * 420
            y = 106 + j * 363 if mobile else 124
            step = 49 if mobile else 82
            width = w - 40 if mobile else 398
            label(x + 6, y, title, 17, soft, 600)
            block(x, y + 39, width, 6 * step)
            for k, name in enumerate(items):
                cy = y + 39 + step * k + step // 2
                icon(
                    x + 33,
                    cy,
                    name,
                    [18, 20, 24, 22, 19, 21][k] if mobile else 26,
                    accent,
                )
                label(x + 68, cy - 11, titles[k], 16, ink)
                icon(x + width - 32, cy, "chevron-right", 14 if mobile else 16, soft)
        return "".join(parts), cells

    if variant == 4:
        block(0, 0, w, 196)
        icon(84, 104, "arrow-left", 48)
        label(160, 67, "常用工具", 50, ink, 700)
        icon(w - 96, 104, "magnifying-glass", 52, accent)
        groups = [
            (
                "文件与收藏",
                [
                    "folder",
                    "cloud",
                    "star",
                    "clock",
                    "bookmark",
                    "download",
                    "trash",
                    "lock",
                ],
                [
                    "本地文件",
                    "云端同步",
                    "我的收藏",
                    "浏览历史",
                    "书签管理",
                    "下载管理",
                    "回收站",
                    "私密空间",
                ],
            ),
            (
                "创作工具",
                [
                    "camera",
                    "image",
                    "scissors",
                    "palette",
                    "microphone",
                    "video",
                    "pen",
                    "music",
                ],
                [
                    "拍摄照片",
                    "图片管理",
                    "剪辑工具",
                    "调色板",
                    "录制音频",
                    "视频会议",
                    "写笔记",
                    "音乐库",
                ],
            ),
            (
                "工作与协作",
                [
                    "calendar",
                    "comments",
                    "users",
                    "envelope",
                    "chart-pie",
                    "calculator",
                    "print",
                    "gear",
                ],
                [
                    "日程安排",
                    "消息中心",
                    "我的团队",
                    "电子邮箱",
                    "数据统计",
                    "计算器",
                    "打印文件",
                    "系统设置",
                ],
            ),
        ]
        for j, (title, items, titles) in enumerate(groups):
            y = 242 + j * 548
            label(64, y, title, 39, ink, 600)
            block(40, y + 80, w - 80, 420)
            for k, name in enumerate(items):
                cx = 165 + 250 * (k % 4)
                cy = y + 155 + 196 * (k // 4)
                icon(cx, cy, name, 56, [accent, "#078572", "#a05d20", ink][k % 4])
                label(cx - 17 * len(titles[k]), cy + 54, titles[k], 34, soft)
        return "".join(parts), cells

    block(0, 0, w, 76)
    icon(37, 38, "bars", 21)
    label(69, 25, "Workspace", 22, ink, 700)
    for i, n in enumerate(["circle-user", "bell", "magnifying-glass"]):
        icon(w - 37 - i * 54, 38, n, 24 if i == 0 else 19, accent if i == 0 else ink)
    if not mobile:
        block(20, 98, 212, h - 120)
        for i, n in enumerate(
            ["house", "inbox", "calendar", "folder", "star", "clock", "trash", "gear"]
        ):
            y = 139 + i * 57
            icon(52, y, n, [18, 16, 22][i % 3], accent if i == 0 else soft)
            label(
                80,
                y - 9,
                [
                    "Home",
                    "Inbox",
                    "Calendar",
                    "Projects",
                    "Favorites",
                    "Recent",
                    "Trash",
                    "Settings",
                ][i],
                16,
            )
    x = 18 if mobile else 260
    label(x, 105, "My projects", 24, ink, 700)
    icon(w - 98, 120, "filter", 17, soft)
    icon(w - 46, 120, "plus", 22, accent)
    if not mobile:
        for j, (name, txt) in enumerate(
            [
                ("folder-open", "Active"),
                ("circle-check", "Complete"),
                ("users", "Shared"),
            ]
        ):
            width = (w - x - 24) // 3
            xx = x + j * width
            block(xx, 158, width - 14, 108)
            icon(xx + 44, 211, name, 34, accent)
            label(xx + 86, 178, txt, 15, soft)
            label(xx + 86, 203, ["128", "64", "32"][j], 30, ink, 700)
    y = 160 if mobile else 292
    step = 74 if mobile else 62
    rows = min(10, (h - y - (100 if mobile else 28)) // step)
    block(x, y, w - x - 20, rows * step)
    items = [
        "file-lines",
        "image",
        "chart-line",
        "video",
        "file-pdf",
        "music",
        "code",
        "book",
        "camera",
        "palette",
    ]
    titles = [
        "Design notes",
        "Product photos",
        "Weekly report",
        "Demo recording",
        "Research brief",
        "Studio mix",
        "API examples",
        "Field guide",
        "Travel album",
        "Brand colors",
    ]
    for j in range(rows):
        cy = y + step * j + step // 2
        k = (j + variant * 3) % len(items)
        icon(x + 32, cy, items[k], 24 if mobile else 21, accent)
        label(x + 64, cy - 21, titles[k], 16, ink, 600)
        label(x + 64, cy + 4, f"Dec {22 - j}   /   {3 + j} MB", 13, soft)
        if not mobile:
            label(
                w - 400, cy - 9, ["Alex Chen", "Kris Yan", "Olivia Ma"][j % 3], 15, soft
            )
            icon(w - 174, cy, "share-nodes", 16, soft)
            icon(w - 118, cy, "download", 18, soft)
        icon(w - 57, cy, "ellipsis", 20, soft)
    if mobile:
        block(0, h - 82, w, 82)
        for i, name in enumerate(["house", "folder", "heart", "user"]):
            cx = int(w * (i + 0.5) / 4)
            icon(cx, h - 53, name, 23, accent if i == 0 else soft)
            label(cx - 16, h - 32, ["Home", "Files", "Likes", "Profile"][i], 12, soft)
    return "".join(parts), cells


def capture(browser, profile, key, w, h, dark, mobile, variant):
    html, cells = page(w, h, dark, mobile, variant)
    path = profile / "page.html"
    images = []
    for hidden in (False, True):
        path.write_text(
            html + ("<style>.glyph{visibility:hidden}</style>" if hidden else ""),
            encoding="utf8",
        )
        target = profile / "screen.png"
        target.unlink(missing_ok=True)
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-first-run",
                "--disable-background-networking",
                f"--user-data-dir={profile / 'user'}",
                "--force-device-scale-factor=1",
                f"--window-size={w},{h}",
                "--virtual-time-budget=1000",
                f"--screenshot={target}",
                path.as_uri(),
            ],
            check=True,
            timeout=90,
            stderr=subprocess.PIPE,
        )
        images.append(Image.open(target).convert("RGB"))
    diff = np.asarray(ImageChops.difference(*images)).max(axis=2)
    truth = []
    for x, y, name, size in cells:
        r = int(size * 0.8) + 2
        patch = diff[y - r : y + r, x - r : x + r]
        yy, xx = np.nonzero(patch > patch.max() * 0.09)
        if not xx.size:
            raise ValueError(name)
        box = [
            int(v)
            for v in (
                x - r + xx.min(),
                y - r + yy.min(),
                x - r + xx.max() + 1,
                y - r + yy.max() + 1,
            )
        ]
        truth.append({"name": name, "bbox": box})
    destination = SCREENS / "heldout" if variant in (5, 6) else SCREENS
    destination.mkdir(exist_ok=True, parents=True)
    images[0].save(destination / f"{key}.png")
    (destination / f"{key}.json").write_text(
        json.dumps(truth, indent=2), encoding="utf8"
    )
    print(key, len(truth), flush=True)


if __name__ == "__main__":
    browser = os.getenv(
        "CHROME", "C:/Program Files/Google/Chrome/Application/chrome.exe"
    )
    SCREENS.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(ignore_cleanup_errors=True) as td:
        for i, (key, w, h) in enumerate(
            [
                ("desktop", 1440, 900),
                ("phone", 414, 896),
                ("desktop-dark", 1920, 1080),
                ("phone-dark", 390, 844),
                ("mobile-hidpi-zh", 1080, 1920),
                ("settings-phone", 430, 1220),
                ("settings-pc", 1300, 720),
            ]
        ):
            capture(browser, Path(td), key, w, h, i in (2, 3, 5), i % 2, i)
