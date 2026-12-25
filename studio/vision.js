"use strict";
const visionActions = {
  confirm: "建议通过",
  split: "建议拆分",
  move: "建议迁移",
  merge: "建议合并",
  rename: "建议改名",
  manual: "需人工判断",
};
function visionTitle(r) {
  const p = r.proposal;
  return (
    visionActions[r.action] +
    (p?.target ? " → " + p.target : "") +
    (p?.ids ? " · " + p.ids.length + " 个变体" : "") +
    " · 模型自评 " +
    Math.round(r.confidence * 100) +
    "%"
  );
}
function renderVision(item) {
  const note = $("visionNote"),
    r = item.vision;
  note.hidden = !r;
  note.replaceChildren();
  $("matrix").classList.toggle("numbered", !!r);
  if (!r) return;
  const body = el("div");
  body.append(el("b", "DeepSeek · " + visionTitle(r)), el("div", r.reason));
  if (r.second) body.append(roundDetails(r));
  if (r.compare.length)
    body.append(el("small", "对照组 · " + r.compare.join("、")));
  note.append(body);
  const recheck = el("button", "独立复审");
  recheck.onclick = () => visionDialog([item.name], r.compare);
  note.append(recheck);
  const p = r.proposal;
  if (!p || (item.confirmed && p.action === "confirm")) return;
  const apply = el("button", "采纳建议");
  apply.onclick = () => {
    if (active !== item || publishing || working) return;
    if (p.ids) {
      picked.clear();
      p.ids.forEach((id) => picked.add(id));
      tileState();
    }
    ask(p.action, p.names);
    if (p.target) $("form").elements.namedItem("target").value = p.target;
    if (p.zh !== undefined) $("form").elements.namedItem("zh").value = p.zh;
  };
  note.append(apply);
}

function roundDetails(r) {
  const box = el("details");
  box.append(
    el("summary", r.agreement ? "两轮一致 · 查看依据" : "两轮分歧 · 查看依据"),
  );
  for (const [label, item] of [
    ["初审", r.first],
    ["复审（组内编号倒序）", r.second],
  ]) {
    box.append(
      el("div", label + " · " + visionTitle(item) + " · " + item.reason),
    );
    if (item.proposal?.ids)
      box.append(el("small", item.proposal.ids.join("、")));
  }
  return box;
}

const phases = {
  running: "审核中",
  pausing: "暂停中",
  paused: "已暂停",
  done: "已结束",
  cancelled: "已取消",
};
let jobID = "",
  jobOffset = 0,
  jobTimer,
  jobSeq = 0,
  lastApplied = -1;
function visionDialog(names, references) {
  if (working || publishing || !page) return;
  const revision = page.revision;
  const all = !names.length;
  const total = all ? page.total : names.length;
  const query = {
    q: $("query").value.trim(),
    library: $("library").value,
    status: $("status").value,
  };
  $("visionScope").textContent =
    (all ? "当前筛选结果（全部页）" : "已选") +
    " · " +
    fmt(total) +
    " 个语义。" +
    (references
      ? "保留原对照组：" + (references.join("、") || "无") + "。"
      : total === 1
        ? "单项审核不含其他对照组。"
        : total <= 4
          ? "选中项相互对照。"
          : "仅在本批中选取最多 3 个共享歧义词的对照组。") +
    "每次最多 144 个图标。\n" +
    names.slice(0, 10).join("、") +
    (names.length > 10 ? "…" : "");
  $("visionAuto").checked =
    $("visionForce").checked =
    $("visionCorrect").checked =
      false;
  $("visionDouble").checked = true;
  $("visionError").textContent = "";
  function estimate() {
    if ($("visionCorrect").checked) $("visionDouble").checked = true;
    $("visionDouble").disabled = !!references || $("visionCorrect").checked;
    $("visionCorrect").disabled = total === 1 && !references?.length;
    const calls = total * ($("visionDouble").checked ? 2 : 1);
    $("requestCount").textContent =
      "不计缓存约 " +
      fmt(calls) +
      " 次请求。每轮失败最多重试 2 次，最多 " +
      fmt(3 * calls) +
      " 次请求。";
  }
  $("visionDouble").onchange = $("visionCorrect").onchange = estimate;
  estimate();
  $("visionForm").onsubmit = async (e) => {
    e.preventDefault();
    const body = {
      action: "create",
      revision,
      double: $("visionDouble").checked,
      auto: $("visionAuto").checked,
      correct: $("visionCorrect").checked,
      force: $("visionForce").checked,
    };
    if (all) Object.assign(body, { query, expected: total });
    else body.names = names;
    if (references) body.references = references;
    const input = $("inRate").value,
      output = $("outRate").value,
      cached = $("hitRate").value;
    if (input || output || cached) {
      if (!input || !output) {
        $("visionError").textContent = "请同时填写输入与输出单价";
        return;
      }
      body.rates = {
        currency: $("currency").value,
        input: +input,
        cached: +(cached || input),
        output: +output,
      };
    }
    $("visionStart").disabled = true;
    try {
      const result = await api("/jobs", body);
      $("visionDialog").close();
      openJobs(result.id);
    } catch (err) {
      $("visionError").textContent = err.message;
    } finally {
      $("visionStart").disabled = false;
    }
  };
  $("visionDialog").showModal();
}
function openJobs(id = "") {
  jobID = id;
  jobOffset = 0;
  $("jobError").textContent = "";
  $("jobFailed").checked = false;
  $("jobDialog").showModal();
  refreshJobs();
}
function drawJob(j, history) {
  jobID = j.id;
  $("noJobs").hidden = true;
  $("jobBody").hidden = false;
  const options = history.map(
    (h) =>
      new Option(
        new Date(h.created * 1000).toLocaleString("zh-CN", { hour12: false }) +
          " · " +
          phases[h.state],
        h.id,
      ),
  );
  $("jobHistory").replaceChildren(...options);
  $("jobHistory").value = j.id;
  const busy = ["running", "pausing"].includes(j.state);
  $("jobState").textContent = phases[j.state];
  const processed = j.done + j.failed;
  $("jobProgress").textContent = fmt(processed) + " / " + fmt(j.total) + " 项";
  $("jobBar").max = j.total;
  $("jobBar").value = processed;
  $("jobLive").textContent = busy
    ? j.state === "pausing"
      ? "等待当前请求结束"
      : "正在处理 " + j.message
    : j.state === "paused"
      ? j.message
      : "";
  $("jobPause").hidden = j.state !== "running";
  $("jobResume").hidden = j.state !== "paused";
  $("jobRetry").hidden = busy || !j.failed || j.state !== "done";
  $("jobCancel").hidden = !busy && j.state !== "paused";
  $("jobMetrics").replaceChildren();
  for (const [label, v] of [
    ["完成初审", j.initial],
    ["完成复审", j.reviewed],
    ["两轮分歧", j.disagreements],
    ["已自动处理", j.applied],
    ["失败", j.failed],
  ]) {
    const tile = el("div");
    tile.append(el("small", label), el("strong", fmt(v)));
    $("jobMetrics").append(tile);
  }
  const usage = j.usage;
  $("editPrice").hidden = busy;
  $("editPrice").textContent = j.config.rates ? "调整单价" : "补录单价";
  $("editPrice").onclick = () => editPrice(j);
  $("allCosts").textContent =
    "全部后台任务累计 · " +
    (j.cumulative
      .map((c) =>
        c.kind
          ? (c.kind === "reported" ? "实报 " : "估算 ") +
            c.currency +
            " " +
            Number(c.amount.toFixed(8))
          : c.calls + " 次待核价",
      )
      .join(" · ") || "暂无调用");
  const costs = j.costs.map(
    (c) =>
      (c.kind === "reported" ? "网关实报 " : "估算 ") +
      c.currency +
      " " +
      Number(c.amount.toFixed(8)),
  );
  if (usage.unknown) costs.push(fmt(usage.unknown) + " 次待核价");
  $("jobBill").textContent =
    (costs.join(" · ") || "尚无计费请求") +
    "　|　" +
    fmt(usage.calls) +
    " 次调用 · " +
    fmt(usage.retries) +
    " 次重试 · " +
    fmt(j.reused) +
    " 次本机缓存";
  $("jobSummary").textContent =
    "Token 输入 " +
    fmt(usage.input) +
    "  ·  其中缓存 " +
    fmt(usage.cached) +
    "  ·  输出 " +
    fmt(usage.output) +
    (usage.unmetered ? "  ·  " + fmt(usage.unmetered) + " 次用量未返回" : "") +
    "　|　" +
    (j.config.double ? "独立复审" : "仅初审") +
    (j.config.correct ? " · 自动纠错" : "") +
    (j.config.auto ? " · 自动确认" : "");
  const total = $("jobFailed").checked ? j.failed : j.total;
  $("jobRange").textContent =
    (total ? jobOffset + 1 : 0) +
    "–" +
    (jobOffset + j.items.length) +
    " / " +
    total;
  $("jobPrev").disabled = jobOffset === 0;
  $("jobNext").disabled = jobOffset + j.items.length >= total;
  const list = $("jobItems");
  const scroll = list.scrollTop;
  const expanded = new Set(
    [...list.querySelectorAll("details[open]")].map(
      (x) => x.parentNode.dataset.key,
    ),
  );
  list.replaceChildren();
  for (const item of j.items) {
    const r = item.result;
    const line = el("div", undefined, "jobLine");
    line.dataset.key = item.name;
    const button = el("button", item.name, "link");
    button.onclick = () => {
      $("jobDialog").close();
      $("query").value = item.name;
      $("status").value = "all";
      $("library").value = "";
      offset = 0;
      load(item.name);
    };
    const text = r
      ? visionTitle(r) + (r.applied ? " · 已自动处理" : "")
      : item.error ||
        (item.reviewed
          ? "正在核对"
          : item.initial
            ? "初审完成"
            : item.calls
              ? "请求中"
              : "等待中");
    const top = el("div", undefined, "row");
    top.append(
      button,
      el("span", text),
      el("span", undefined, "space"),
      el("small", item.calls + " 次" + (item.reused ? " · 缓存" : "")),
    );
    line.append(top);
    if (r) {
      line.append(el("div", r.reason));
      if (r.second) {
        const detail = roundDetails(r);
        detail.open = expanded.has(item.name);
        line.append(detail);
      }
    }
    list.append(line);
  }
  list.scrollTop = scroll;
}
async function refreshJobs() {
  clearTimeout(jobTimer);
  const seq = ++jobSeq;
  const visible = $("jobDialog").open;
  try {
    const data = await api(
      "/jobs?" +
        new URLSearchParams({
          id: visible ? jobID : "",
          offset: visible ? jobOffset : 0,
          failed: visible && $("jobFailed").checked ? "1" : "0",
        }),
    );
    if (seq !== jobSeq) return;
    const running = data.jobs.find((h) =>
      ["running", "pausing"].includes(h.state),
    );
    const j = data.job;
    $("jobOpen").textContent = running
      ? running.id === j.id
        ? "后台 " + (j.done + j.failed) + "/" + j.total
        : "后台审核中"
      : j?.state === "paused"
        ? "后台已暂停"
        : "后台任务";
    if (j && visible) drawJob(j, data.jobs);
    if (j && lastApplied !== j.applied) {
      if (j.applied > 0 && page && !working && !$("modal").open)
        load(active?.name);
      lastApplied = j.applied;
    }
    if (running) jobTimer = setTimeout(refreshJobs, 2200);
  } catch (e) {
    $("jobError").textContent = e.message;
    jobTimer = setTimeout(refreshJobs, 8000);
  }
}
$("jobOpen").onclick = () => openJobs();
$("jobClose").onclick = () => $("jobDialog").close();
$("jobDialog").onclose = () => refreshJobs();
$("jobHistory").onchange = () => {
  jobID = $("jobHistory").value;
  jobOffset = 0;
  refreshJobs();
};
$("jobFailed").onchange = () => {
  jobOffset = 0;
  refreshJobs();
};
$("jobPrev").onclick = () => {
  jobOffset = Math.max(0, jobOffset - 40);
  refreshJobs();
};
$("jobNext").onclick = () => {
  jobOffset += 40;
  refreshJobs();
};
for (const [id, action] of [
  ["jobPause", "pause"],
  ["jobResume", "resume"],
  ["jobRetry", "retry"],
  ["jobCancel", "cancel"],
]) {
  $(id).onclick = async () => {
    if (
      action === "cancel" &&
      !window.confirm(
        "取消后无法续审，已保存的结果和已执行的操作会保留。确定取消？",
      )
    )
      return;
    $("jobError").textContent = "";
    try {
      await api("/jobs", { action, id: jobID });
      $("jobFailed").checked = false;
      jobOffset = 0;
      refreshJobs();
    } catch (e) {
      $("jobError").textContent = e.message;
    }
  };
}
$("visionClose").onclick = () => $("visionDialog").close();
$("visionOne").onclick = () => {
  if (active) visionDialog([active.name]);
};
$("visionBatch").onclick = () => visionDialog([...chosen]);
document.addEventListener("DOMContentLoaded", refreshJobs);
function editPrice(j) {
  const inputs = document.querySelector("#pricing .rates").cloneNode(true);
  const rates = j.config.rates || {};
  const fields = {};
  for (const [id, key] of [
    ["currency", "currency"],
    ["inRate", "input"],
    ["hitRate", "cached"],
    ["outRate", "output"],
  ]) {
    const field = inputs.querySelector("#" + id);
    field.removeAttribute("id");
    field.value = rates[key] ?? (key === "currency" ? "CNY" : "");
    field.required = key !== "cached";
    fields[key] = field;
  }
  $("rateInputs").replaceChildren(inputs);
  $("priceError").textContent = "";
  $("priceCancel").onclick = () => $("priceDialog").close();
  $("priceForm").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await api("/jobs", {
        action: "price",
        id: j.id,
        rates: {
          currency: fields.currency.value,
          input: +fields.input.value,
          output: +fields.output.value,
          cached: +(fields.cached.value || fields.input.value),
        },
      });
      $("priceDialog").close();
      refreshJobs();
    } catch (err) {
      $("priceError").textContent = err.message;
    }
  };
  $("priceDialog").showModal();
}
