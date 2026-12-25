"use strict";
const $ = (id) => document.getElementById(id);
const labels = {
  fa: "原库 (FA)",
  fluent: "Fluent UI",
  "material-symbols": "Material Symbols",
  lucide: "Lucide",
  "ant-design": "Ant Design",
  ep: "Element Plus",
  ph: "Phosphor",
  tabler: "Tabler",
  mdi: "MDI",
  bi: "Bootstrap",
  heroicons: "Heroicons",
  carbon: "Carbon",
  ion: "Ionicons",
  codicon: "Codicons",
};
const short = {
  fa: "FA",
  fluent: "Fluent",
  "material-symbols": "Material",
  "ant-design": "Ant",
  ep: "Element",
  ph: "Phosphor",
  bi: "Bootstrap",
  heroicons: "Hero",
  ion: "Ionicons",
  codicon: "Codicons",
};
const verbs = {
  merge: "合并",
  rename: "改名",
  split: "拆分",
  move: "迁移",
  confirm: "确认",
};
const chosen = new Set(),
  picked = new Set();
let page,
  active,
  offset = 0,
  sequence = 0,
  detailSeq = 0,
  timer,
  searchTimer,
  working = false,
  publishing = false;
const fmt = (n) => n.toLocaleString("zh-CN");
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function toast(text) {
  clearTimeout(timer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  timer = setTimeout(() => ($("toast").hidden = true), 4000);
}
async function api(path = "", payload) {
  const res = await fetch(
    "/api/semantics" + path,
    payload
      ? {
          method: "POST",
          headers: { "X-IconLens": "1", "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      : {},
  );
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "请求失败，请刷新重试");
  return data;
}
function batchState() {
  const count = chosen.size;
  $("selectedCount").textContent = "已选 " + count + " 项";
  $("confirmBatch").disabled = !count || publishing;
  $("visionBatch").disabled = !(count || page.total) || publishing;
  $("visionBatch").textContent = count
    ? "AI 批量审核 · " + count + " 项"
    : "AI 审核筛选结果 · " + fmt(page.total) + " 项";
  $("merge").disabled = count < 2 || publishing;
  $("clear").disabled = !count;
  const checked = page.items.filter((i) => chosen.has(i.name)).length;
  $("pageCheck").checked = !!checked && checked === page.items.length;
  $("pageCheck").indeterminate = checked > 0 && checked < page.items.length;
  $("pageCheck").disabled = !page.items.length;
}
function drawQueue() {
  $("progress").textContent =
    fmt(page.confirmed) + " / " + fmt(page.all) + " 已确认";
  $("queue").replaceChildren();
  if (!page.items.length) $("queue").textContent = "没有匹配的语义";
  for (const item of page.items) {
    const line = el("div", undefined, "row entry");
    line.dataset.name = item.name;
    line.classList.toggle("current", active?.name === item.name);
    const box = el("input");
    box.type = "checkbox";
    box.checked = chosen.has(item.name);
    box.setAttribute("aria-label", "选择 " + item.name);
    box.onchange = () => {
      if (box.checked) chosen.add(item.name);
      else chosen.delete(item.name);
      batchState();
    };
    const btn = el("button");
    btn.title = item.name;
    btn.append(
      el("b", item.name),
      el(
        "small",
        (item.zh ? item.zh + " · " : "") +
          item.coverage +
          " 库 · " +
          item.count +
          " 变体",
      ),
    );
    btn.onclick = () => openDetail(item.name);
    line.append(box, btn);
    if (item.ambiguous) line.append(el("span", "歧义", "dot"));
    if (item.confirmed) line.append(el("span", "✓", "ok"));
    $("queue").append(line);
  }
  $("range").textContent =
    (page.total ? offset + 1 : 0) +
    "–" +
    (offset + page.items.length) +
    " / " +
    fmt(page.total);
  $("prev").disabled = offset === 0;
  $("next").disabled = offset + page.items.length >= page.total;
  batchState();
}
function syncState(status) {
  publishing = status.state === "running";
  const dirty = page.revision !== status.published;
  $("sync").textContent = publishing
    ? "正在更新统一索引…"
    : status.state === "failed"
      ? "更新失败，请检查服务日志"
      : dirty
        ? "审核已保存 · 索引待更新"
        : "已与统一索引同步";
  $("publish").disabled = publishing || !dirty;
  $("undo").disabled = publishing || !page.last;
  $("undo").title = page.last
    ? "撤销上一次" + verbs[page.last.action] + " · " + page.last.names[0]
    : "暂无操作";
  for (const id of ["confirm", "rename"])
    $(id).disabled =
      publishing || !active || (id === "confirm" && active.confirmed);
  batchState();
  tileState();
}
let pollTimer;
function watch(status) {
  clearTimeout(pollTimer);
  syncState(status);
  if (publishing)
    pollTimer = setTimeout(async () => {
      try {
        watch(await api("/status"));
      } catch (e) {
        toast(e.message);
      }
    }, 2500);
}
async function load(focus) {
  const seq = ++sequence;
  ++detailSeq;
  const params = new URLSearchParams({
    q: $("query").value.trim(),
    status: $("status").value,
    library: $("library").value,
    offset,
  });
  try {
    const result = await api("?" + params);
    if (seq !== sequence) return;
    if (page && page.revision !== result.revision) chosen.clear();
    page = result;
    if (!page.items.length && offset > 0) {
      offset = Math.max(0, offset - 40);
      return load(focus);
    }
    if ($("library").options.length === 1)
      for (const lib of page.libraries)
        $("library").add(new Option(labels[lib] || lib, lib));
    active = null;
    picked.clear();
    drawQueue();
    watch(page);
    $("queue").scrollTop = 0;
    const name = focus || page.items[0]?.name;
    if (name) await openDetail(name);
    else {
      $("work").hidden = true;
      $("empty").hidden = false;
      $("empty").textContent = "没有匹配的语义，请调整搜索词或筛选条件。";
    }
  } catch (e) {
    $("empty").textContent = e.message;
    $("queue").textContent = "无法读取审核数据";
    $("sync").textContent = "读取失败";
    toast(e.message);
  }
}
function iconURL(id) {
  return "/api/semantics/icon?id=" + encodeURIComponent(id);
}
function inspect(v) {
  $("preview").src = iconURL(v.id);
  $("original").textContent = v.original_name;
  $("origin").textContent = labels[v.library] || v.library;
  $("style").textContent = v.style + " · " + v.base_name;
}
function tileState() {
  $("reset").disabled = !picked.size;
  $("split").disabled =
    publishing || !picked.size || picked.size === active?.count;
  $("move").disabled = $("split").disabled;
  $("split").textContent = picked.size ? "拆分 " + picked.size + " 项" : "拆分";
  $("split").title = "先在对照区选择部分图标，至少保留一个";
  for (const col of $("matrix").children) {
    let all = true;
    for (const tile of col.querySelectorAll(".tile")) {
      const checked = picked.has(tile.dataset.id);
      tile.classList.toggle("selected", checked);
      tile.setAttribute("aria-pressed", String(checked));
      if (!checked) all = false;
    }
    col.firstChild.classList.toggle(
      "selected",
      all && !col.firstChild.disabled,
    );
  }
}
function drawDetail() {
  renderVision(active);
  $("empty").hidden = true;
  $("work").hidden = false;
  $("name").textContent = active.name;
  $("badge").textContent = active.confirmed ? "已确认" : "待确认";
  $("badge").className = active.confirmed ? "ok" : "";
  $("meta").textContent = [
    active.zh || "未填写中文名",
    active.category,
    active.count + " 个变体",
  ]
    .filter(Boolean)
    .join("  ·  ");
  $("coverage").textContent =
    active.coverage + " / " + page.libraries.length + " 库";
  $("confirm").disabled = publishing || active.confirmed;
  $("rename").disabled = publishing;
  $("aliases").textContent = active.aliases.join("  ·  ") || "暂无别名";
  $("related").replaceChildren();
  if (active.conflicts.length) {
    $("related").append(el("span", "歧义词"));
    for (const term of active.conflicts) {
      const b = el("button", term);
      b.title = "查看包含此词的相关语义";
      b.onclick = () => {
        $("query").value = term;
        $("library").value = "";
        $("status").value = "all";
        search();
      };
      $("related").append(b);
    }
  }
  $("matrix").replaceChildren();
  for (const lib of page.libraries) {
    const variants = active.variants.filter((v) => v.library === lib);
    const col = el("div", undefined, "column");
    const head = el("button", short[lib] || labels[lib] || lib, "head");
    const bases = [...new Set(variants.map((v) => v.base_name))];
    head.title = [labels[lib] || lib, ...bases, "选择整列"].join(" · ");
    head.disabled = !variants.length;
    head.append(
      el("small", variants.length ? variants.length + " 项" : "缺失"),
    );
    if (bases.length) head.append(el("span", bases.join(" / "), "base"));
    head.onclick = () => {
      const all = variants.every((v) => picked.has(v.id));
      for (const v of variants) all ? picked.delete(v.id) : picked.add(v.id);
      tileState();
    };
    col.append(head);
    if (!variants.length) col.append(el("div", "—", "absent"));
    for (const v of variants) {
      const tile = el("button", undefined, "tile");
      tile.dataset.id = v.id;
      tile.title = v.id + " · " + v.style;
      tile.dataset.number = active.variants.indexOf(v) + 1;
      tile.setAttribute("aria-label", tile.title);
      const img = el("img");
      img.src = iconURL(v.id);
      img.alt = "";
      let label = v.style.slice(lib.length + 1);
      if (lib === "fluent")
        label = v.original_name.split("-").slice(-2).join(" ");
      if (lib === "heroicons")
        label =
          (v.original_name.match(/-(16|20)-solid$/)?.[1] || 24) + " " + label;
      tile.append(img, el("span", label));
      if (bases.length > 1) tile.append(el("span", v.base_name));
      tile.onmouseenter = tile.onfocus = () => inspect(v);
      tile.onclick = () => {
        if (picked.has(v.id)) picked.delete(v.id);
        else picked.add(v.id);
        inspect(v);
        tileState();
      };
      col.append(tile);
    }
    $("matrix").append(col);
  }
  $("matrix").scrollTo(0, 0);
  inspect(active.variants[0]);
  tileState();
  for (const row of $("queue").children)
    row.classList.toggle("current", row.dataset.name === active.name);
}
async function openDetail(name) {
  const seq = ++detailSeq;
  try {
    const data = await api("/detail?name=" + encodeURIComponent(name));
    if (seq !== detailSeq) return;
    if (data.revision !== page.revision) {
      toast("审核结果已变化，已刷新队列");
      return load();
    }
    active = data;
    picked.clear();
    drawDetail();
  } catch (e) {
    toast(e.message);
  }
}
function search() {
  clearTimeout(searchTimer);
  offset = 0;
  load();
}
$("query").oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(search, 200);
};
$("status").onchange = $("library").onchange = search;
$("prev").onclick = () => {
  offset -= 40;
  load();
};
$("next").onclick = () => {
  offset += 40;
  load();
};
$("reset").onclick = () => {
  picked.clear();
  tileState();
};
$("size").onchange = () =>
  document.documentElement.style.setProperty("--size", $("size").value + "px");
$("clear").onclick = () => {
  chosen.clear();
  drawQueue();
};
$("pageCheck").onchange = () => {
  for (const item of page.items)
    $("pageCheck").checked ? chosen.add(item.name) : chosen.delete(item.name);
  drawQueue();
};
function ask(action, names = []) {
  if (working || publishing) return;
  const payload = { action, names, revision: page.revision };
  const list = names.join("、");
  const title = {
    rename: "修改语义名称",
    split: "拆分为新语义",
    move: "迁移至已有语义",
    merge: "合并 " + names.length + " 个语义",
    confirm: "确认 " + names.length + " 个语义",
    undo: "撤销最近一次操作",
    publish: "更新统一索引",
  };
  $("modalTitle").textContent = title[action];
  $("submit").textContent =
    {
      undo: "撤销",
      publish: "开始更新",
      confirm: "确认",
      merge: "合并",
      split: "拆分",
      move: "迁移",
    }[action] || "保存";
  $("fields").replaceChildren();
  $("formError").textContent = "";
  let description = "";
  function field(label, node, key) {
    node.name = key;
    const wrapper = el("label", label);
    wrapper.append(node);
    $("fields").append(wrapper);
  }
  if (action === "rename" || action === "split") {
    const name = el("input"),
      zh = el("input");
    name.required = true;
    name.maxLength = 96;
    name.pattern = "[a-z0-9]+(-[a-z0-9]+)*";
    name.placeholder = "例如 search-document";
    zh.maxLength = 64;
    zh.placeholder = "可选";
    if (action === "rename") {
      name.value = active.name;
      zh.value = active.zh;
      description = "旧主名将保留为别名，修改后需要重新确认。";
    } else {
      payload.ids = [...picked];
      description =
        "从 " +
        active.name +
        " 拆出 " +
        picked.size +
        " 个变体，原语义保留 " +
        (active.count - picked.size) +
        " 个。\n" +
        payload.ids.join("、");
    }
    field("主名 · 小写英文、数字和连字符", name, "target");
    field("中文名", zh, "zh");
  }
  if (action === "merge") {
    description =
      "所有变体将归入所选主名。其他主名保留为别名，合并后需要重新确认。\n" +
      list;
    const select = el("select");
    for (const name of names) select.add(new Option(name, name));
    if (names.includes(active?.name)) select.value = active.name;
    field("保留的主名", select, "target");
  }
  if (action === "move") {
    payload.ids = [...picked];
    description =
      "从 " +
      names[0] +
      " 移出 " +
      picked.size +
      " 个变体，保留目标原有名称。两组都将回到待确认状态。\n" +
      payload.ids.join("、");
    const target = el("input");
    target.required = true;
    target.placeholder = "填写已有英文主名，如 delete-left";
    target.value = names[1] || "";
    field("目标主名", target, "target");
  }
  if (action === "confirm") description = "以下语义将标为已确认。\n" + list;
  if (action === "undo")
    description =
      "将撤销最近一次" +
      verbs[page.last.action] +
      "，涉及 " +
      page.last.names.join("、") +
      "。";
  if (action === "publish")
    description =
      "用已保存的审核结果重建统一字典、对照表和检索索引。更新期间可继续浏览，暂时不能编辑。原库和模型保持不变。";
  $("description").textContent = description;
  $("form").onsubmit = async (e) => {
    e.preventDefault();
    if (working) return;
    working = true;
    $("submit").disabled = true;
    $("cancel").disabled = true;
    try {
      if (action === "move")
        payload.names = [
          names[0],
          $("form").elements.namedItem("target").value,
        ];
      const result = await api("", {
        ...payload,
        ...Object.fromEntries(new FormData($("form"))),
      });
      $("modal").close();
      if (action === "publish") {
        watch({ ...result, published: -1 });
        return;
      }
      toast(action === "undo" ? "已撤销" : "已保存审核结果");
      chosen.clear();
      if (["merge", "rename", "split", "move", "undo"].includes(action)) {
        $("query").value = result.focus;
        $("status").value = "all";
        $("library").value = "";
        offset = 0;
        await load(result.focus);
      } else await load($("status").value === "pending" ? null : active?.name);
    } catch (e) {
      $("formError").textContent = e.message;
    } finally {
      working = false;
      $("submit").disabled = false;
      $("cancel").disabled = false;
    }
  };
  $("modal").showModal();
}
$("cancel").onclick = () => $("modal").close();
$("modal").oncancel = (e) => {
  if (working) e.preventDefault();
};
for (const key of ["split", "move", "rename", "confirm"])
  $(key).onclick = () => ask(key, [active.name]);
$("merge").onclick = () => ask("merge", [...chosen]);
$("confirmBatch").onclick = () => ask("confirm", [...chosen]);
$("undo").onclick = () => ask("undo");
$("publish").onclick = () => ask("publish");
document.addEventListener("DOMContentLoaded", load.bind(null, null));
