"use strict";
(() => {
  const dialog = $("lab");
  const get = async (url) => (await request(url)).json();
  const postLocal = (url, body) =>
    request(url, { method: "POST", headers: { "X-IconLens": "1" }, body });
  const modes = {
    both: "定位与识别",
    features: "名称识别",
    detector: "YOLO 定位",
  };
  let timer,
    selection,
    summary,
    report,
    viewToken = 0,
    active = false,
    captureId = 0;
  let rankingTimer,
    rankingBusy = false,
    rankingData,
    rankingRequest = 0,
    rankingOpen = true;
  const message = (text) => ($("labMessage").textContent = text);
  const fail = (err) => message(err.message || "操作失败");
  const stamp = (s) =>
    new Date(s.started * 1000).toLocaleString("zh-CN", { hour12: false });
  const endpoint = () => "/api/runs/" + selection;
  let switching = false;
  const findRun = (id) => summary?.runs.find((r) => r.id === id);
  function versionName(id) {
    if (!id || id === "stock") return "初始模型";
    if (id === "custom") return "启动时指定的模型";
    const run = findRun(id);
    return run
      ? (run.demo ? "示例" : "训练") + " · " + stamp(run) + " · " + id.slice(-6)
      : id;
  }
  const selectedDefault = (id) =>
    id === summary.versions.active && id === summary.versions.serving;
  function versionPanel() {
    const v = summary.versions;
    $("versions").hidden = false;
    $("currentVersion").textContent = versionName(v.active);
    $("rollback").disabled = !v.previous || switching;
    $("rollback").title = v.previous
      ? "回滚至 " + versionName(v.previous)
      : "暂无切换记录";
    $("historyToggle").textContent = $("versionList").hidden
      ? "历史版本"
      : "收起历史";
    if (!switching)
      $("versionStatus").textContent =
        v.warning ||
        (v.active !== v.serving
          ? "本窗口正在预览 " + versionName(v.serving)
          : "");
    $("versionRows").replaceChildren();
    const baseline =
      (findRun(selection)?.parent ?? "stock") === "stock" ? report?.old : null;
    const rows = [
      {
        id: "stock",
        available: true,
        metrics: baseline,
        test: baseline ? report.screens.length : null,
      },
      ...summary.runs.filter((r) => r.status === "done"),
    ];
    for (const row of rows) {
      const tr = document.createElement("tr");
      const current = selectedDefault(row.id);
      const percent = (val) =>
        val == null ? "—" : (val * 100).toFixed(1) + "%";
      tr.classList.toggle("current", current);
      for (const val of [
        versionName(row.id) +
          (row.id === "stock" && baseline ? " · 本次基准" : ""),
        row.test ?? "—",
        percent(row.metrics?.precision),
        percent(row.metrics?.recall),
        percent(row.metrics?.overall),
      ]) {
        const cell = document.createElement("td");
        cell.textContent = val;
        tr.append(cell);
      }
      const actions = document.createElement("td");
      if (row.id !== "stock") {
        const show = button(
          "查看对比",
          () => {
            $("runs").value = row.id;
            $("historyToggle").click();
            showRun(row.id).catch(fail);
          },
          "",
        );
        show.disabled = switching;
        actions.append(show);
      }
      const switchBtn = button(
        !row.available ? "权重缺失" : current ? "当前默认" : "设为默认",
        () => changeVersion(row.id),
        "",
      );
      switchBtn.disabled = !row.available || current || switching;
      switchBtn.dataset.version = row.id;
      actions.append(switchBtn);
      tr.append(actions);
      $("versionRows").append(tr);
    }
    $("eventsPanel").hidden = !v.events.length;
    $("versionEvents").replaceChildren();
    for (const e of v.events) {
      const line = document.createElement("p");
      line.textContent =
        stamp({ started: e.time }) +
        " · " +
        { activate: "启用", rollback: "回滚", fallback: "故障恢复" }[e.action] +
        " · " +
        versionName(e.from) +
        " → " +
        versionName(e.to);
      $("versionEvents").append(line);
    }
    const run = findRun(selection);
    $("activate").hidden = !run || run.status !== "done";
    $("activate").disabled =
      switching || !run?.available || selectedDefault(selection);
    $("activate").textContent = !run?.available
      ? "权重缺失"
      : selectedDefault(selection)
        ? "已启用"
        : "启用新模型";
    $("runs").disabled = switching;
    $("previewRun").disabled =
      switching || active || rankingBusy || !run?.available;
    if (rankingData) rankControls();
    if (switching) $("trainNow").disabled = true;
  }
  $("historyToggle").onclick = () => {
    $("versionList").hidden = !$("versionList").hidden;
    $("historyToggle").setAttribute(
      "aria-expanded",
      String(!$("versionList").hidden),
    );
    $("historyToggle").textContent = $("versionList").hidden
      ? "历史版本"
      : "收起历史";
  };
  async function changeVersion(id, ranking) {
    if (switching) return;
    clearTimeout(timer);
    const action = id ? "activate" : "rollback";
    switching = true;
    versionPanel();
    $("versionStatus").textContent = "正在加载并验证两份权重…";
    let result;
    try {
      const response = await request("/api/models/" + action, {
        method: "POST",
        headers: { "X-IconLens": "1", "Content-Type": "application/json" },
        body: JSON.stringify({
          id,
          revision: summary.versions.revision,
          ranking,
        }),
      });
      const state = await response.json();
      summary.versions = state;
      result =
        (id ? "已启用 " : "已回滚至 ") +
        versionName(state.active) +
        "，重启后继续使用。";
      if (file)
        setStatus("模型已切换。当前标注已保留，点击「重新识别」使用新版本。");
    } catch (err) {
      result = err.message;
    } finally {
      switching = false;
      if (dialog.open) {
        try {
          await refresh(selection);
        } catch (err) {
          counts(summary);
          versionPanel();
          fail(err);
        }
        $("versionStatus").textContent = result;
      }
    }
  }
  $("activate").onclick = () => changeVersion(selection);
  $("rollback").onclick = () => changeVersion(null);
  $("capture").onclick = async () => {
    if (busy) return;
    const token = ++captureId;
    const notice = $("captureNotice");
    notice.showModal();
    $("cancelCapture").onclick = () => notice.close();
    for (let i = 3; i >= 1; i--) {
      $("countdown").textContent = i;
      await new Promise((r) => setTimeout(r, 1000));
      if (!notice.open || token !== captureId) return;
    }
    notice.close();
    busy = true;
    setStatus("正在截取主屏幕…");
    try {
      const blob = await (await postLocal("/api/capture")).blob();
      busy = false;
      setStatus("截屏已完成。");
      load(
        new File([blob], "screen-" + Date.now() + ".png", {
          type: "image/png",
        }),
      );
    } catch (err) {
      busy = false;
      setStatus(err.message);
      alert(err.message);
    }
  };
  function counts(data) {
    summary = data;
    const total = data.train + data.test;
    $("poolSize").textContent = total + " 张";
    $("trainCount").textContent = "训练 " + data.train + " 张";
    $("testCount").textContent = "测试 " + data.test + " 张";
    $("trainBar").style.width = total ? (data.train / total) * 100 + "%" : "0";
    $("trainBar").parentElement.style.background = total ? "#8b9edb" : "";
    active = data.runs.some((r) => r.status === "running");
    $("labInfo").textContent = active
      ? "训练中，可关闭面板继续校对"
      : "训练完成后可手动启用，支持回滚";
    const noNames = $("trainMode").value === "features" && !data.named;
    $("trainNow").disabled =
      !data.train || active || noNames || rankingBusy || switching;
    $("trainHint").textContent = active
      ? "当前任务完成后可再次训练。"
      : !data.train
        ? "请先在校对页确认截图入库。"
        : noNames
          ? "训练集中还没有已命名的图标。"
          : !data.test
            ? "可训练。再入库一张不同截图即可自动评测。"
            : "仅训练集参与微调，完成后自动评测测试集。";
  }
  $("trainMode").onchange = () => counts(summary);
  function renderRecord(r) {
    $("runInfo").textContent =
      (r.demo ? "示例任务 · 合成页面，训练 1 轮 · " : "") +
      modes[r.mode] +
      " · 训练 " +
      r.train +
      " 张 · 测试 " +
      r.test +
      " 张 · 训练基准 " +
      versionName(r.parent);
    $("runProgress").value = r.progress;
    $("percent").textContent = r.progress + "%";
    $("runStage").textContent = r.stage;
    $("logDetail").open = r.status === "failed" || $("logDetail").open;
    $("previewRun").hidden = r.status !== "done" || !file;
    versionPanel();
  }
  async function refresh(prefer) {
    clearTimeout(timer);
    const data = await get("/api/training");
    counts(data);
    if (!dialog.open) return;
    refreshRanking();
    const select = $("runs");
    select.replaceChildren();
    for (const r of data.runs) {
      select.add(
        new Option(
          (r.demo ? "示例 · " : "") +
            stamp(r) +
            " · " +
            { done: "完成", running: "训练中", failed: "失败" }[r.status],
          r.id,
        ),
      );
    }
    select.hidden = !data.runs.length;
    $("runDetail").hidden = select.hidden;
    if (!data.runs.length) {
      selection = null;
      versionPanel();
      message("尚无训练记录。校对整张截图后点击「确认入库」。");
      return;
    }
    select.value = data.runs.some((r) => r.id === prefer)
      ? prefer
      : data.runs[0].id;
    await showRun(select.value);
  }
  async function showRun(id) {
    selection = id;
    clearTimeout(timer);
    ++viewToken;
    message("");
    report = null;
    $("comparison").hidden = true;
    $("downloadReport").hidden = true;
    $("activate").hidden = true;
    $("previewRun").hidden = true;
    const data = await get(endpoint());
    if (id !== selection || !dialog.open) return;
    report = data.report;
    renderRecord(data.state);
    $("log").textContent = data.log.replace(/\x1b\[[0-9;]*[mK]/g, "");
    $("log").scrollTop = $("log").scrollHeight;
    if (data.state.status === "failed")
      message("任务未完成，原模型未受影响。请展开日志查看原因。");
    if (data.state.status === "done" && !report)
      message("本次没有测试截图，打开一张截图后可比较两个模型的输出。");
    if (report) {
      $("downloadReport").hidden = false;
      $("testSelect").replaceChildren(
        ...report.screens.map((s, i) => new Option(s.filename, i)),
      );
      await testCase();
    }
    if (active && dialog.open && selection === id) {
      timer = setTimeout(() => refresh(id).catch(fail), 3500);
    }
  }
  $("labOpen").onclick = () => {
    if (busy) return;
    dialog.showModal();
    $("labScroll").scrollTop = 0;
    refresh().catch(fail);
  };
  $("labClose").onclick = () => dialog.close();
  dialog.onclose = () => {
    clearTimeout(timer);
    clearTimeout(rankingTimer);
    rankingRequest++;
    viewToken++;
  };
  $("runs").onchange = () => showRun($("runs").value).catch(fail);
  $("trainNow").onclick = async () => {
    $("trainNow").disabled = true;
    try {
      const body = new URLSearchParams({ mode: $("trainMode").value });
      const state = await (await postLocal("/api/training", body)).json();
      await refresh(state.id);
    } catch (err) {
      counts(summary);
      fail(err);
    }
  };
  const metricNames = {
    precision: "检测精确率",
    recall: "检测召回率",
    accuracy: "命名准确率",
    overall: "定位且命名正确",
    center: "平均中心偏差",
  };
  function cards() {
    $("metrics").replaceChildren();
    for (const [key, title] of Object.entries(metricNames)) {
      const a = report.old[key],
        b = report.new[key],
        px = key === "center";
      const format = (v) =>
        v === null
          ? "—"
          : px
            ? v.toFixed(3) + "px"
            : (v * 100).toFixed(1) + "%";
      const el = document.createElement("div"),
        label = document.createElement("small"),
        value = document.createElement("strong");
      label.textContent = title;
      value.textContent = format(a) + " → " + format(b);
      if (a !== null && b !== null && a !== b)
        value.className = (px ? a > b : a < b) ? "better" : "worse";
      el.append(label, value);
      $("metrics").append(el);
    }
  }
  function paintResult(side, img, items, metrics) {
    const canvas = $(side + "Canvas"),
      c = canvas.getContext("2d");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    c.drawImage(img, 0, 0);
    const lines = [];
    for (const entry of items) {
      const { state, truth } = entry;
      const icon = entry.icon || truth;
      const [x, y, r, b] = icon.bbox;
      const color = {
        correct: "#008563",
        extra: "#e24738",
        miss: "#a347c2",
        wrong: "#c26d00",
        unlabeled: "#137cb1",
        live: "#007961",
      }[state];
      c.strokeStyle = color;
      c.lineWidth = 2;
      c.strokeRect(x - 1, y - 1, r - x + 2, b - y + 2);
      c.fillStyle = color;
      c.fillRect((x + r) / 2 - 1.5, (y + b) / 2 - 1.5, 3, 3);
      c.font = "bold 11px Arial";
      const width = Math.ceil(c.measureText(icon.name).width) + 8;
      const left = Math.max(0, Math.min(x - 2, canvas.width - width)),
        top = y >= 18 ? y - 17 : b + 2;
      c.fillRect(left, top, width, 15);
      c.fillStyle = "white";
      c.fillText(icon.name, left + 4, top + 11);
      if (["wrong", "miss", "extra"].includes(state)) {
        const label =
          state === "wrong"
            ? "错名 " + icon.name + " → " + truth.name
            : state === "miss"
              ? "漏检 " + icon.name
              : "误报 " + icon.name;
        lines.push(label + " (" + mid(icon.bbox).join(", ") + ")");
      }
    }
    $(side + "Text").textContent = metrics
      ? "定位 " +
        metrics.matched +
        "/" +
        metrics.targets +
        " · 漏检 " +
        metrics.missed +
        " · 误报 " +
        metrics.extra
      : items.length + " 个结果";
    const details = document.createElement("div");
    details.textContent = metrics ? lines.join(" · ") || "没有发现差异。" : "";
    $("diff").append(details);
  }
  async function comparison(img, oldItems, newItems, screen, token, pair) {
    await img.decode();
    if (token !== viewToken) return;
    $("diff").replaceChildren();
    $("comparison").hidden = false;
    const left = screen ? findRun(selection)?.parent : pair.left;
    const right = screen ? selection : pair.right;
    $("leftLabel").textContent = versionName(left);
    $("rightLabel").textContent = versionName(right);
    $("testSelect").hidden = !screen;
    $("backToReport").hidden = !!screen || !report;
    $("metrics").hidden = !screen;
    $("comparisonTitle").textContent = screen
      ? "测试集汇总 · " + report.screens.length + " 张"
      : "当前截图 · 未使用人工标注";
    $("legend").textContent = screen
      ? "下图为单张截图。绿色正确，橙色错名，红色误报，紫色漏检，蓝色仅核对位置。"
      : "仅对比输出，不计入测试成绩。";
    paintResult("old", img, oldItems, screen?.old);
    paintResult("new", img, newItems, screen?.new);
    for (const side of ["old", "new"]) $(side + "View").scrollTo(0, 0);
  }
  async function testCase() {
    const token = ++viewToken;
    const screen = report.screens[Number($("testSelect").value)];
    const url = endpoint() + "/screen/" + screen.id + "/";
    const img = new Image();
    img.src = url + "image";
    cards();
    const [oldItems, newItems] = await Promise.all([
      get(url + "old"),
      get(url + "new"),
    ]);
    await comparison(img, oldItems, newItems, screen, token);
  }
  $("testSelect").onchange = $("backToReport").onclick = () =>
    testCase().catch(fail);
  $("previewRun").onclick = async () => {
    const token = ++viewToken;
    $("previewRun").disabled = true;
    message("正在对同一张原图运行两个模型…");
    try {
      const result = await post(endpoint() + "/preview", file);
      if (token !== viewToken) return;
      message("");
      const rows = (icons) => icons.map((icon) => ({ state: "live", icon }));
      await comparison(
        image,
        rows(result.old),
        rows(result.new),
        null,
        token,
        result,
      );
    } catch (e) {
      fail(e);
    } finally {
      $("previewRun").disabled = false;
    }
  };
  $("compareZoom").onclick = () => {
    const on = $("oldView").classList.toggle("zoomed");
    $("newView").classList.toggle("zoomed", on);
    $("compareZoom").textContent = on ? "适应窗口" : "原图尺寸";
  };
  for (const [a, b] of [
    ["oldView", "newView"],
    ["newView", "oldView"],
  ]) {
    $(a).onscroll = () => $(b).scrollTo($(a).scrollLeft, $(a).scrollTop);
  }
  $("downloadReport").onclick = () => {
    const link = document.createElement("a");
    link.download = selection + ".json";
    link.href = URL.createObjectURL(
      new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
    );
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  };
  const rankPct = (value) =>
    value == null ? "—" : (100 * value).toFixed(2) + "%";
  function rankNotice(text) {
    $("rankNotice").textContent = text;
    $("rankNotice").hidden = !text;
  }
  function rankControls() {
    const { job, plan, stale } = rankingData;
    const winner = job.report?.recommended;
    const current = winner && selectedDefault(winner);
    $("rankApply").disabled = !!(
      current ||
      !winner ||
      stale ||
      switching ||
      rankingBusy
    );
    $("rankApply").textContent = current
      ? "已是默认模型"
      : stale
        ? "需重新评测"
        : "启用推荐模型";
    $("rankStart").disabled =
      active || switching || rankingBusy || !plan.screens;
    $("rankStart").textContent = rankingBusy
      ? "评测中…"
      : plan.source === "demo"
        ? "用示例评测全部版本"
        : "一键评测全部版本";
  }
  function drawRanking(data) {
    rankingData = data;
    const { job, plan, stale } = data;
    const result = job.report;
    rankingBusy = job.status === "running";
    $("ranking").hidden = false;
    counts(summary);
    $("previewRun").disabled =
      active || switching || rankingBusy || !findRun(selection)?.available;
    $("rankSource").textContent =
      plan.source === "demo" ? "示例测试集" : "人工确认测试集";
    $("rankPlan").textContent =
      plan.models +
      " 个版本 · " +
      plan.screens +
      " 张测试截图 · " +
      plan.targets +
      " 个图标（" +
      plan.named +
      " 个已命名）" +
      (plan.excluded
        ? " · 已排除 " + plan.excluded + " 张曾用于训练的截图"
        : "");
    $("rankProgress").hidden = !rankingBusy;
    $("rankToggle").hidden = $("rankExport").hidden = !result;
    $("rankDetail").hidden = !result || !rankingOpen;
    $("rankToggle").textContent = rankingOpen ? "收起榜单" : "展开榜单";
    $("rankToggle").setAttribute("aria-expanded", String(rankingOpen));
    rankControls();
    rankNotice("");
    if (rankingBusy) {
      $("rankMeter").value = job.progress;
      $("rankStage").textContent = job.model
        ? job.number +
          "/" +
          job.dataset.models +
          " · " +
          versionName(job.model) +
          " · " +
          job.screen +
          "/" +
          job.dataset.screens +
          " 张"
        : "正在准备…";
      return;
    }
    if (job.status === "failed") rankNotice(job.error);
    else if (stale)
      rankNotice(
        "测试截图、标注或模型已变化。下方为上次结果，请重新评测后再启用推荐版本。",
      );
    else if (!plan.screens)
      rankNotice("暂无可用的独立测试图。请先确认不同的截图入库。");
    else if (plan.source === "demo")
      rankNotice(
        "正式测试集为空。使用示例训练留出的截图，仅供试用，不代表实际应用效果。",
      );
    else if (!plan.targets)
      rankNotice("测试图没有标注目标，只统计误报，不推荐版本。");
    else if (!plan.named) rankNotice("没有已命名目标，本次仅按召回率评分。");
    if (!result) return;
    const winner = result.rows[0],
      best = result.recommended;
    const previous = result.rows.find((r) => r.id === summary.versions.active);
    $("rankWinner").textContent = best
      ? (stale
          ? "上次第一名"
          : result.dataset.source === "demo"
            ? "示例推荐"
            : "推荐模型") +
        " · " +
        versionName(best)
      : "暂无推荐模型";
    $("rankApply").hidden = !best;
    let reason = "没有可用的命中结果，请检查测试图或模型权重。";
    if (best) {
      reason = "检出 " + winner.matched + "/" + winner.targets + " 个图标";
      if (result.dataset.named)
        reason += "，其中定位且命名正确 " + winner.correct + " 个";
      if (previous && previous.id !== best) {
        const diff = (winner.score - previous.score) * 100;
        reason +=
          diff > 0
            ? "，比当前默认高 " + diff.toFixed(2) + " 分"
            : "，与当前默认综合分相同，按同分规则优先";
      }
      if (result.rows.length === 1)
        reason += "。仅一个版本完成评测，无法横向比较";
    }
    $("rankReason").textContent = reason;
    $("rankRows").replaceChildren();
    for (const row of result.rows) {
      const tr = document.createElement("tr");
      tr.classList.toggle("winner", row.id === best);
      const name =
        versionName(row.id) +
        (row.id === summary.versions.active ? " · 默认" : "");
      for (const value of [
        row.rank,
        name,
        row.score == null ? "—" : (100 * row.score).toFixed(2),
        rankPct(row.recall),
        rankPct(row.overall),
        rankPct(row.precision),
        row.missed,
        row.extra,
        row.center == null ? "—" : row.center.toFixed(3) + " px",
      ]) {
        const td = document.createElement("td");
        td.textContent = value;
        tr.append(td);
      }
      $("rankRows").append(tr);
    }
    $("rankRule").textContent =
      new Date(result.finished * 1000).toLocaleString("zh-CN", {
        hour12: false,
      }) +
      " · " +
      (result.dataset.source === "demo" ? "示例" : "正式") +
      "测试 " +
      result.dataset.screens +
      " 张 · " +
      (result.dataset.named
        ? "召回率与定位且命名正确率各占 50%"
        : "按召回率计分") +
      "。同分依次比较精确率、中心偏差和误报数。";
    $("rankErrors").textContent = result.failed
      .map((r) => versionName(r.id) + " 未计入排名 · " + r.reason)
      .join(" / ");
  }
  async function refreshRanking() {
    clearTimeout(rankingTimer);
    const token = ++rankingRequest;
    try {
      const data = await get("/api/leaderboard");
      if (token !== rankingRequest || !dialog.open) return;
      drawRanking(data);
      if (rankingBusy) rankingTimer = setTimeout(refreshRanking, 1400);
    } catch (e) {
      if (token !== rankingRequest) return;
      $("ranking").hidden = false;
      rankNotice(e.message);
      $("rankApply").disabled = true;
      if (dialog.open) rankingTimer = setTimeout(refreshRanking, 4000);
    }
  }
  $("rankStart").onclick = async () => {
    if (rankingBusy || switching) return;
    rankingBusy = true;
    rankingOpen = true;
    ++rankingRequest;
    rankControls();
    $("trainNow").disabled = true;
    try {
      await postLocal("/api/leaderboard");
      await refreshRanking();
    } catch (e) {
      await refreshRanking();
      rankNotice(e.message);
    }
  };
  $("rankApply").onclick = () => {
    const job = rankingData.job;
    if (job.report?.recommended && !rankingData.stale)
      changeVersion(job.report.recommended, job.batch);
  };
  $("rankToggle").onclick = () => {
    rankingOpen = !rankingOpen;
    drawRanking(rankingData);
  };
  $("rankExport").onclick = async () => {
    try {
      const id = rankingData.job.batch;
      const data = await get("/api/leaderboard/" + id);
      const link = document.createElement("a");
      link.download = "IconLens-ranking-" + id + ".json";
      link.href = URL.createObjectURL(
        new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
      );
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 2000);
    } catch (e) {
      rankNotice(e.message);
    }
  };
})();
