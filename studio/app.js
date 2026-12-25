"use strict";
const $ = (id) => document.getElementById(id);
const cv = $("canvas"),
  vp = $("viewport"),
  ctx = cv.getContext("2d"),
  image = $("image");
let file,
  doc,
  selected = -1,
  scale = 1,
  mode = "select",
  drag,
  dirty = false,
  historyStack = [],
  busy = false;
let catalog;
const mid = ([x, y, r, b]) => [(x + r) / 2, (y + b) / 2];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const current = () => doc?.icons[selected];
const setStatus = (text) => ($("status").textContent = text);
function button(text, fn, cls = "entry") {
  const b = document.createElement("button");
  b.className = cls;
  b.onclick = fn;
  const s = document.createElement("span");
  s.className = "clip";
  s.textContent = text;
  b.append(s);
  return b;
}
function thumb(b, name) {
  if (name === "unknown") return;
  const img = new Image();
  img.src = "/icon/" + encodeURIComponent(name);
  img.loading = "lazy";
  b.prepend(img);
}
async function request(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let error = await res.json().catch(() => ({}));
    throw Error(error.error || "请求失败，请检查本机服务");
  }
  return res;
}
async function post(url, upload, data, rerun = false) {
  const form = new FormData();
  form.append("image", upload);
  if (data) form.append("data", JSON.stringify(data));
  if (rerun) form.append("rerun", "1");
  return (
    await request(url, {
      method: "POST",
      body: form,
      headers: { "X-IconLens": "1" },
    })
  ).json();
}
async function task(text, fn) {
  if (busy) return;
  busy = true;
  $("busy").hidden = false;
  $("progress").textContent = text;
  try {
    await fn();
  } catch (e) {
    setStatus(e.message);
    alert(e.message);
  } finally {
    busy = false;
    $("busy").hidden = true;
  }
}
function load(f) {
  if (!f || busy || (dirty && !confirm("切换图片会放弃未入库的修改。继续吗？")))
    return;
  if (f.size > 32 * 1024 * 1024) {
    alert("图片不能超过 32 MB");
    return;
  }
  task("正在识别图标，首次加载模型需要几秒…", async () => {
    const result = await post("/api/detect", f);
    const url = URL.createObjectURL(f);
    const check = new Image();
    check.src = url;
    try {
      await check.decode();
    } catch {
      URL.revokeObjectURL(url);
      throw Error("无法预览图片");
    }
    if (image.src) URL.revokeObjectURL(image.src);
    image.src = url;
    await image.decode();
    file = f;
    doc = result;
    selected = doc.icons.length ? 0 : -1;
    dirty = false;
    historyStack = [];
    drag = null;
    cv.width = doc.width;
    cv.height = doc.height;
    $("empty").hidden = true;
    $("board").hidden = false;
    $("file").textContent = file.name;
    $("size").textContent = doc.width + " × " + doc.height;
    for (const id of [
      "save",
      "export",
      "rerun",
      "add",
      "selectTool",
      "minus",
      "fit",
      "plus",
    ])
      $(id).disabled = false;
    tool("select");
    fit();
    render();
    setStatus(
      result.confirmed
        ? "已载入本机保存的标注"
        : "请检查误检和漏检，再确认整张截图。",
    );
  });
}
async function remote(url, name) {
  try {
    const blob = await (await request(url)).blob();
    load(new File([blob], name, { type: blob.type }));
  } catch (e) {
    alert(e.message);
  }
}
$("sample").onclick = () => remote("/api/example", "phone.png");
$("rerun").onclick = () =>
  task("正在重新识别…", async () => {
    const result = await post("/api/detect", file, null, true);
    if (result.revision !== doc.revision)
      throw Error("此截图在其他窗口有更新，请先重开。");
    change();
    doc = result;
    select(doc.icons.length ? 0 : -1);
    setStatus("已重新识别，可撤销。确认入库后更新标注。");
  });
$("choose").onclick = $("open").onclick = () => $("input").click();
$("input").onchange = (e) => {
  load(e.target.files[0]);
  e.target.value = "";
};
window.ondragover = (e) => {
  e.preventDefault();
  vp.classList.add("drop");
};
window.ondragleave = () => vp.classList.remove("drop");
window.ondrop = (e) => {
  e.preventDefault();
  vp.classList.remove("drop");
  if (!document.querySelector("dialog[open]")) load(e.dataTransfer.files[0]);
};
window.onpaste = (e) => {
  if (!document.querySelector("dialog[open]") && e.clipboardData.files.length)
    load(e.clipboardData.files[0]);
};
window.onbeforeunload = (e) => {
  if (dirty) {
    e.preventDefault();
    e.returnValue = "";
  }
};
function tool(next) {
  mode = next;
  $("add").classList.toggle("chosen", mode === "draw");
  $("selectTool").classList.toggle("chosen", mode === "select");
  if (mode === "draw") setStatus("从图标左上角拖至右下角，再选择正确名称。");
}
$("add").onclick = () => tool("draw");
$("selectTool").onclick = () => tool("select");
function zoom(z, clientX, clientY) {
  if (!doc) return;
  const before = cv.getBoundingClientRect();
  const area = vp.getBoundingClientRect();
  const mx = clientX ?? area.x + area.width / 2,
    my = clientY ?? area.y + area.height / 2;
  const px = (mx - before.left) / scale,
    py = (my - before.top) / scale;
  scale = clamp(z, 0.015, 10);
  $("board").style.width = doc.width * scale + "px";
  $("board").style.height = doc.height * scale + "px";
  $("fit").textContent = Math.round(scale * 100) + "%";
  const after = cv.getBoundingClientRect();
  vp.scrollBy(after.left + scale * px - mx, after.top + scale * py - my);
  paint();
}
function fit() {
  zoom(
    Math.min(
      1,
      (vp.clientWidth - 46) / doc.width,
      (vp.clientHeight - 46) / doc.height,
    ),
  );
  vp.scrollTo(0, 0);
}
$("fit").onclick = fit;
$("minus").onclick = () => zoom(scale / 1.3);
$("plus").onclick = () => zoom(scale * 1.3);
cv.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    zoom(scale * (e.deltaY < 0 ? 1.18 : 1 / 1.18), e.clientX, e.clientY);
  },
  { passive: false },
);
function paint() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  function draw(item, active) {
    const [x, y, r, b] = item.bbox;
    ctx.strokeStyle = active
      ? "#fe682d"
      : item.name === "unknown"
        ? "#eb9424"
        : "#00a77b";
    ctx.lineWidth = (active ? 2.5 : 1.5) / scale;
    ctx.strokeRect(x, y, r - x, b - y);
    if (!active) return;
    ctx.fillStyle = "#ff6528";
    const s = 7 / scale;
    for (const a of [x, r])
      for (const t of [y, b]) ctx.fillRect(a - s / 2, t - s / 2, s, s);
    ctx.beginPath();
    ctx.arc((x + r) / 2, (y + b) / 2, 2.2 / scale, 0, Math.PI * 2);
    ctx.fill();
  }
  doc.icons.forEach((o, i) => {
    if (i !== selected) draw(o, false);
  });
  if (current()) draw(current(), true);
  if (drag?.type === "draw") draw({ bbox: drag.box }, true);
}
function change() {
  historyStack.push({ icons: structuredClone(doc.icons), selected });
  if (historyStack.length > 60) historyStack.shift();
  dirty = true;
  $("undo").disabled = false;
  setStatus("有未入库的修改");
}
$("undo").onclick = () => {
  const prev = historyStack.pop();
  if (!prev) return;
  doc.icons = prev.icons;
  selected = prev.selected;
  dirty = true;
  render();
  setStatus("已撤销，确认入库后保存。");
};
function rename(name) {
  if (!current()) return;
  change();
  current().name = name;
  render();
}
function select(i, focus = false) {
  selected = i;
  tool("select");
  render();
  if (focus) {
    const [x, y] = mid(current().bbox);
    vp.scrollTo(
      Math.max(0, x * scale - vp.clientWidth / 2),
      Math.max(0, y * scale - vp.clientHeight / 2),
    );
  }
}
function controls() {
  const a = current();
  $("fields").hidden = !a;
  $("placeholder").hidden = !!a;
  $("remove").disabled = !a;
  if (!a) return;
  const [x, y, r, b] = a.bbox;
  $("label").textContent = a.name;
  $("center").textContent = "中心 (" + mid(a.bbox).join(", ") + ")";
  $("confidence").textContent = a.confidence
    ? "检测 " +
      Math.round(a.confidence * 100) +
      "% · 形状相似度 " +
      a.similarity.toFixed(3)
    : "人工标注";
  const p = $("preview").getContext("2d");
  p.clearRect(0, 0, 132, 132);
  p.imageSmoothingEnabled = false;
  const len = Math.max(r - x, b - y) + 6;
  p.drawImage(
    image,
    (x + r - len) / 2,
    (y + b - len) / 2,
    len,
    len,
    0,
    0,
    132,
    132,
  );
  $("coords").replaceChildren();
  ["左 X", "上 Y", "右 X", "下 Y"].forEach((s, i) => {
    const l = document.createElement("label");
    l.textContent = s;
    const f = document.createElement("input");
    f.type = "number";
    f.value = a.bbox[i];
    f.step = 1;
    f.onchange = () => {
      const n = Number(f.value),
        box = [...a.bbox];
      box[i] = n;
      if (
        !Number.isInteger(n) ||
        !f.value ||
        box[0] < 0 ||
        box[1] < 0 ||
        box[2] > doc.width ||
        box[3] > doc.height ||
        box[0] >= box[2] ||
        box[1] >= box[3]
      ) {
        f.value = a.bbox[i];
        setStatus("坐标无效，请检查边界。");
        return;
      }
      change();
      a.bbox = box;
      render();
    };
    l.append(f);
    $("coords").append(l);
  });
  $("matches").hidden = true;
  $("name").value = "";
  $("suggestions").replaceChildren();
  for (const n of new Set([...(a.top5 || []), "unknown"])) {
    const btn = button(n, () => rename(n), a.name === n ? "chosen" : "");
    thumb(btn, n);
    $("suggestions").append(btn);
  }
}
function render() {
  paint();
  controls();
  $("list").replaceChildren();
  $("count").textContent = doc.icons.length;
  $("undo").disabled = !historyStack.length;
  doc.icons.forEach((a, i) => {
    const b = button(
      a.name,
      () => select(i, true),
      "entry" + (i === selected ? " chosen" : ""),
    );
    thumb(b, a.name);
    const c = document.createElement("code");
    c.textContent = mid(a.bbox).join(", ");
    b.append(c);
    $("list").append(b);
  });
  $("list").children[selected]?.scrollIntoView({ block: "nearest" });
}
$("remove").onclick = () => {
  if (!current()) return;
  change();
  doc.icons.splice(selected, 1);
  selected = Math.min(selected, doc.icons.length - 1);
  render();
};
$("name").oninput = (e) => {
  const q = e.target.value.trim().toLowerCase();
  const list = $("matches");
  list.replaceChildren();
  list.hidden = !q;
  if (!q || !catalog) return;
  const choices = [
    catalog.aliases[q],
    ...catalog.names.filter((n) => n === q),
    ...catalog.names.filter((n) => n.startsWith(q)),
    ...catalog.names.filter((n) => n.includes(q)),
  ];
  for (const n of [
    ...new Set(choices.filter((n) => typeof n === "string")),
  ].slice(0, 40)) {
    const b = button(n, () => rename(n));
    thumb(b, n);
    list.append(b);
  }
  if (!list.children.length) list.textContent = "未找到，可标为 unknown";
};
$("name").onkeydown = (e) => {
  if (e.key === "Enter" && !e.isComposing && !$("matches").hidden)
    $("matches").querySelector("button")?.click();
};
function point(e) {
  const r = cv.getBoundingClientRect();
  return [
    clamp(Math.round((e.clientX - r.left) / scale), 0, doc.width),
    clamp(Math.round((e.clientY - r.top) / scale), 0, doc.height),
  ];
}
cv.onpointerdown = (e) => {
  if (e.button !== 0 || drag) return;
  const [x, y] = point(e);
  cv.setPointerCapture(e.pointerId);
  if (mode === "draw") {
    drag = { type: "draw", x, y, box: [x, y, x, y] };
    return;
  }
  if (current()) {
    const box = current().bbox;
    for (const i of [0, 2])
      for (const j of [1, 3])
        if (Math.hypot(x - box[i], y - box[j]) * scale < 5) {
          drag = { type: "resize", i, j, box: [...box], x, y };
          return;
        }
  }
  const hit = doc.icons.findIndex(
    ({ bbox: [a, b, c, d] }) =>
      x >= a - 1 && x <= c + 1 && y >= b - 1 && y <= d + 1,
  );
  select(hit);
  if (hit >= 0) drag = { type: "move", x, y, box: [...current().bbox] };
};
cv.onpointermove = (e) => {
  const [x, y] = point(e);
  $("mouse").textContent = "X " + x + "   Y " + y;
  if (!drag) return;
  const g = drag;
  if (g.type === "draw") {
    g.box = [
      Math.min(x, g.x),
      Math.min(y, g.y),
      Math.max(x, g.x),
      Math.max(y, g.y),
    ];
  } else {
    if (!g.changed && x === g.x && y === g.y) return;
    if (!g.changed) {
      change();
      g.changed = true;
    }
    const [a, b, c, d] = g.box;
    if (g.type === "move") {
      const dx = clamp(x - g.x, -a, doc.width - c),
        dy = clamp(y - g.y, -b, doc.height - d);
      current().bbox = [a + dx, b + dy, c + dx, d + dy];
    } else {
      current().bbox[g.i] = g.i === 0 ? Math.min(x, c - 1) : Math.max(x, a + 1);
      current().bbox[g.j] = g.j === 1 ? Math.min(y, d - 1) : Math.max(y, b + 1);
    }
  }
  paint();
};
cv.onpointerup = cv.onpointercancel = () => {
  if (!drag) return;
  const g = drag;
  drag = null;
  if (
    g.type === "draw" &&
    g.box[2] - g.box[0] >= 2 &&
    g.box[3] - g.box[1] >= 2
  ) {
    change();
    doc.icons.push({ name: "unknown", bbox: g.box });
    select(doc.icons.length - 1);
    $("name").focus();
    return;
  }
  render();
};
window.onkeydown = (e) => {
  if (
    busy ||
    drag ||
    !doc ||
    document.querySelector("dialog[open]") ||
    e.target.tagName === "INPUT"
  )
    return;
  if (e.key === "Delete") $("remove").click();
  if (e.ctrlKey && e.key.toLowerCase() === "z") {
    e.preventDefault();
    $("undo").click();
  }
  if (e.key === "Escape") tool("select");
};
function payload() {
  return {
    id: doc.id,
    revision: doc.revision,
    width: doc.width,
    height: doc.height,
    icons: doc.icons.map(({ name, bbox }) => ({
      name,
      bbox,
      center: mid(bbox),
    })),
  };
}
$("save").onclick = () => {
  if ($("name").value) {
    $("name").focus();
    setStatus("请先选择搜索结果，或清空输入。");
    return;
  }
  const items = doc.icons.length;
  if (
    !confirm(
      "已检查整张截图？将保存原图和 " +
        items +
        " 个框到本机。" +
        (items ? "unknown 只用于定位训练。" : "空标注将作为负样本。"),
    )
  )
    return;
  task("正在保存…", async () => {
    const saved = await post("/api/save", file, {
      ...payload(),
      confirmed: true,
    });
    doc.revision = saved.revision;
    dirty = false;
    setStatus(
      "已入库 · " +
        (saved.split === "test" ? "测试集" : "训练集") +
        " · " +
        items +
        " 个标注 · 第 " +
        saved.revision +
        " 版",
    );
  });
};
$("export").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(payload(), null, 2)], {
      type: "application/json",
    }),
  );
  link.download = file.name + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
};
$("history").onclick = async () => {
  const records = $("records");
  records.replaceChildren();
  $("library").showModal();
  try {
    const rows = await (await request("/api/history")).json();
    if (!rows.length) records.textContent = "确认入库后的截图会出现在这里。";
    for (const row of rows) {
      const url = "/api/image/" + row.id;
      const b = button(
        (row.split === "test" ? "测试集" : "训练集") +
          " · " +
          row.filename +
          " · " +
          row.count +
          " 个框",
        () => {
          $("library").close();
          remote(url, row.filename);
        },
      );
      const t = new Image();
      t.src = url;
      t.loading = "lazy";
      b.prepend(t);
      records.append(b);
    }
  } catch (e) {
    records.textContent = e.message;
  }
};
$("close").onclick = () => $("library").close();
request("/api/catalog")
  .then((r) => r.json())
  .then((c) => {
    catalog = c;
  })
  .catch((e) => setStatus(e.message));
