const colors = [
  "#b2e88f",
  "#72c7ca",
  "#e7b770",
  "#bd9cec",
  "#ed95a8",
  "#89a9f2",
  "#d2ce76",
  "#75cca4",
];
const el = (id) => document.getElementById(id);
const fmt = (value) => Number(value || 0).toLocaleString();
function node(tag, text, cls) {
  const n = document.createElement(tag);
  n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function table(target, headings, rows) {
  const head = node("tr", "");
  head.append(...headings.map((label) => node("th", label)));
  const body = rows.map((row) => {
    const tr = node("tr", "");
    tr.append(...row.map((value) => node("td", value)));
    return tr;
  });
  (typeof target === "string" ? el(target) : target).replaceChildren(head, ...body);
}
function benchmarkScores(evaluation, results) {
  const suites = evaluation.progress?.rows.map((r) => r.suite) || [
    ...new Set(results.map((r) => r.suite)),
  ];
  const models = evaluation.progress?.models.map((r) => r.model) || [
    "OCC",
    ...colors.map((_, i) => `Group ${i}`),
  ];
  const sections = suites.map((suite) => {
    const section = node("section", "", "benchmark-scores");
    const available = results.filter((r) => r.suite === suite);
    const title = node("div", "", "benchmark-title");
    title.append(
      node("h4", suite),
      node("span", `${available.length} / ${models.length} models scored`),
    );
    section.append(title);
    if (!available.length) {
      section.append(node("p", "Scores pending."));
      return section;
    }
    const withIrt = suite.startsWith("tiny");
    const headings = [
      "Model",
      "Scored",
      "Raw score",
      ...(withIrt ? ["IRT++"] : []),
      "Change vs OCC",
      "Paired 95% interval",
    ];
    const rows = models.map((model) => {
      const r = available.find((result) => result.model === model);
      if (!r) return [model, "—", "Pending", ...(withIrt ? ["—"] : []), "—", "—"];
      const delta =
        r.delta == null ? "—" : `${r.delta > 0 ? "+" : ""}${(100 * r.delta).toFixed(2)} pp`;
      return [
        model,
        r.count,
        r.score == null ? "Pending" : (100 * r.score).toFixed(2) + "%",
        ...(withIrt
          ? [r.irt_plus_plus == null ? "—" : (100 * r.irt_plus_plus).toFixed(2) + "%"]
          : []),
        delta,
        r.paired_delta_ci95
          ? r.paired_delta_ci95.map((x) => (100 * x).toFixed(1)).join(" to ") + " pp"
          : "—",
      ];
    });
    const wrapper = node("div", "", "table-scroll");
    const grid = node("table", "");
    grid.setAttribute("aria-label", `${suite} scores by model`);
    table(grid, headings, rows);
    for (let i = 0; i < models.length; i++) {
      const delta = available.find((r) => r.model === models[i])?.delta;
      if (delta == null || Math.abs(delta) < 0.00005) continue;
      grid.rows[i + 1].cells[headings.indexOf("Change vs OCC")].className =
        delta > 0 ? "change-positive" : "change-negative";
    }
    wrapper.append(grid);
    section.append(wrapper);
    return section;
  });
  el("benchmark-score-sections").replaceChildren(...sections);
}
function progressCell(item, label) {
  const state =
    item.state || (item.done === item.total ? "complete" : item.done ? "partial" : "queued");
  const cell = node("td", "", `progress-cell ${state}`);
  const done = item.work_done ?? item.done,
    total = item.work_total ?? item.total;
  const caption = node("div", "", "progress-caption");
  caption.append(node("span", `${fmt(done)}/${fmt(total)}`));
  if (state === "running") caption.append(node("span", "●", "running-indicator"));
  const bar = document.createElement("progress");
  bar.max = total;
  bar.value = done;
  bar.setAttribute(
    "aria-label",
    `${label}: ${done} of ${total} ${item.work_unit || "items"}, ${state}`,
  );
  cell.title = `${label}: ${state}`;
  cell.append(caption, bar);
  if (item.work_unit) cell.append(node("small", item.work_unit));
  if (item.prerequisites_done || (state === "running" && item.prerequisites_total))
    cell.append(node("small", `Histories ${item.prerequisites_done}/${item.prerequisites_total}`));
  return cell;
}
function evaluationProgress(progress) {
  if (!progress) return;
  const head = node("tr", "");
  head.append(
    ...["Benchmark", "All models", ...progress.models.map((m) => m.model)].map((s) =>
      node("th", s),
    ),
  );
  const body = progress.rows.map((row) => {
    const tr = node("tr", "");
    const total = { done: row.done, total: row.total };
    if (row.cells.some((cell) => cell.state === "running")) total.state = "running";
    tr.append(node("th", row.suite), progressCell(total, row.suite));
    tr.append(...row.cells.map((cell) => progressCell(cell, `${row.suite}, ${cell.model}`)));
    return tr;
  });
  const footer = node("tr", "", "progress-totals");
  footer.append(node("th", "All benchmarks"), progressCell(progress, "All benchmarks and models"));
  footer.append(
    ...progress.models.map((model) => progressCell(model, `${model.model}, all benchmarks`)),
  );
  el("evaluation-progress-grid").replaceChildren(head, ...body, footer);
  el("evaluation-progress").textContent =
    `${fmt(progress.done)} / ${fmt(progress.total)} benchmark items processed`;
}
function comparisons(data) {
  const v = data.validation || {};
  const initial = v.initialized?.losses,
    half = v["local-halfway"]?.losses,
    end = v["local-complete"]?.losses;
  if (initial && half && end) {
    table(
      "validation-table",
      ["Group", "Before", "4M tokens", "8M tokens", "Reduction"],
      initial.map((x, i) => [
        i,
        x.toFixed(5),
        half[i].toFixed(5),
        end[i].toFixed(5),
        (100 * (1 - end[i] / x)).toFixed(1) + "%",
      ]),
    );
  }
  const e = data.evaluation || {};
  if (e.status) el("evaluation-status").textContent = e.status.message || e.status.stage;
  const results = e.summary?.rows || [];
  evaluationProgress(e.progress);
  el("evaluation-live-work").textContent = "";
  if (e.live_work?.multi_turn_requests_started)
    el("evaluation-live-work").textContent =
      `${e.live_work.model}: ${fmt(e.live_work.multi_turn_requests_started)} multi-turn model requests started, ` +
      `${fmt(e.live_work.earlier_turns_finished)} earlier conversation turns finished in this worker session.`;
  if (e["runtime-estimate"]) {
    const estimate = e["runtime-estimate"];
    el("evaluation-runtime").textContent =
      `Runtime planning estimate at ${new Date(estimate.time * 1000).toLocaleTimeString()}: ` +
      `about ${estimate.remaining_hours.central} hours remaining, range ${estimate.remaining_hours.low}–${estimate.remaining_hours.high} hours. ` +
      "Memory and search are workload estimates until their first completed run. Scheduler improvement is excluded from this estimate.";
  }
  if (e.backup)
    el("evaluation-backup").textContent =
      "Results verified on Drive: " + new Date(e.backup.verified_at * 1000).toLocaleString();
  benchmarkScores(e, results);
  const latencyRows = e.latency?.rows || [];
  const selected = latencyRows.filter(
    (r) =>
      r.batch === Number(el("latency-batch").value) &&
      r.prompt_tokens === Number(el("latency-length").value),
  );
  const baseline = selected.find((r) => r.model === "OCC");
  el("latency-progress").textContent =
    `${latencyRows.length} / 24 configurations measured · OCC and group 0 · scoring takes priority`;
  table(
    "latency-table",
    ["Model", "TTFT p50 / p95", "Token p50 / p95", "Throughput", "Speed change", "Recurrent cache"],
    selected.map((r) => [
      r.model,
      r.ttft_p50_ms.toFixed(1) + " / " + r.ttft_p95_ms.toFixed(1) + " ms",
      r.itl_p50_ms.toFixed(2) + " / " + r.itl_p95_ms.toFixed(2) + " ms",
      r.decode_tokens_per_second.toFixed(1) + " tok/s",
      baseline
        ? (100 * (r.decode_tokens_per_second / baseline.decode_tokens_per_second - 1)).toFixed(1) +
          "%"
        : "—",
      (r.recurrent_bytes / 2 ** 20).toFixed(1) + " MiB",
    ]),
  );
  if (baseline)
    selected.forEach((r, i) => {
      const delta = r.decode_tokens_per_second / baseline.decode_tokens_per_second - 1;
      if (Math.abs(delta) >= 0.0005)
        el("latency-table").rows[i + 1].cells[4].className =
          delta > 0 ? "change-positive" : "change-negative";
    });
}
function plot(events) {
  const c = el("chart");
  const dpr = devicePixelRatio || 1;
  c.width = c.clientWidth * dpr;
  c.height = 280 * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  const w = c.clientWidth,
    h = 280,
    left = 55;
  const points = events.filter((e) => e.kind === "step" && e.losses);
  if (!points.length) {
    ctx.fillStyle = "#92a397";
    ctx.fillText("Waiting for the first optimizer update", left, 120);
    return;
  }
  const values = points.flatMap((p) => p.losses).filter((v) => Number.isFinite(v) && v > 0);
  const lo = Math.log10(Math.min(...values)),
    hi = Math.log10(Math.max(...values));
  const span = Math.max(hi - lo, 0.1),
    maxX = Math.max(...points.map((p) => p.tokens));
  ctx.font = "11px system-ui";
  for (let i = 0; i < 5; i++) {
    const y = 15 + i * 58;
    ctx.strokeStyle = "#2c3b31";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(w - 12, y);
    ctx.stroke();
    ctx.fillStyle = "#9caea1";
    ctx.fillText((10 ** (hi - (i / 4) * span)).toPrecision(2), 3, y + 4);
  }
  for (let g = 0; g < 8; g++) {
    ctx.strokeStyle = colors[g];
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let first = true;
    for (const p of points) {
      if (!(p.losses[g] > 0)) continue;
      const x = left + (p.tokens / maxX) * (w - left - 12),
        y = 15 + ((hi - Math.log10(p.losses[g])) / span) * 232;
      if (first) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      first = false;
    }
    ctx.stroke();
  }
  ctx.fillStyle = "#9caea1";
  ctx.fillText("0 tokens", left, 273);
  ctx.fillText(fmt(maxX) + " tokens", w - 130, 273);
}
async function update() {
  try {
    const data = await fetch("/api/snapshot").then((r) => {
      if (!r.ok) throw Error(r.status);
      return r.json();
    });
    el("connection").textContent = "● Live";
    comparisons(data);
    const activeStatus = data.evaluation?.status || data.status;
    el("stage").textContent = activeStatus.stage;
    el("message").textContent = activeStatus.message || "";
    const steps = data.events.filter((e) => e.kind === "step"),
      last = steps.at(-1),
      tokens = last?.tokens || 0;
    const predictions = data.events.filter((e) => e.kind === "prediction_step"),
      prediction = predictions.at(-1);
    const localValidation = data.events
      .filter((e) => e.kind === "validation" && e.message === "local-complete")
      .at(-1);
    const completed = data.events.filter(
      (e) => e.kind === "phase_complete" && e.phase === "prediction",
    );
    const activeTokens = prediction?.tokens ?? tokens,
      targetTokens = prediction ? 1000000 : 8000000;
    el("progress-label").textContent = prediction
      ? `Prediction matching · group ${prediction.group}`
      : "Training tokens per group";
    el("tokens").textContent = fmt(activeTokens) + " / " + fmt(targetTokens);
    el("progress").max = targetTokens;
    el("progress").value = activeTokens;
    el("prediction-panel").hidden = !prediction;
    if (prediction)
      el("prediction-summary").textContent =
        `Group ${prediction.group}: mean forward KL ${prediction.forward_kl.toFixed(5)}. ${completed.length} of 8 placements completed.`;
    const m = data.metrics;
    const cards = [
      ["GPU utilization", `${m.utilization ?? "—"}%`],
      ["GPU memory", `${((m.memory_used_mib || 0) / 1024).toFixed(1)} GiB`],
      [
        data.evaluation?.throughput
          ? `Generated tokens · batch ${data.evaluation.throughput.batch_size}`
          : "Training input throughput",
        `${fmt(Math.round(data.evaluation?.throughput?.output_tokens_per_second || prediction?.tokens_per_second || last?.tokens_per_second || 0))} tok/s`,
      ],
      ["GPU power", `${m.power_w ?? "—"} W`],
      ["Disk available", `${(m.disk_free_gib || 0).toFixed(0)} GiB`],
    ];
    el("metrics").replaceChildren(
      ...cards.map(([label, value]) => {
        const n = node("div", "", "metric");
        n.append(node("label", label), node("strong", value));
        return n;
      }),
    );
    el("groups").replaceChildren(
      ...colors.map((color, g) => {
        const n = node("div", "", "group");
        n.style.borderTop = `3px solid ${color}`;
        const current = predictions.filter((p) => p.group === g).at(-1);
        const validation = data.events
          .filter((e) => e.kind === "prediction_validation" && e.group === g)
          .at(-1);
        const finished = completed.some((e) => e.group === g);
        const label = finished
          ? "Complete"
          : current
            ? "Matching predictions"
            : prediction
              ? "Waiting for prediction matching"
              : data.status.stage;
        n.append(
          node("h3", `Group ${g}`),
          node("p", `Decoder blocks ${4 * g}, ${4 * g + 1}, ${4 * g + 2}`),
          node("p", label),
          node(
            "div",
            (localValidation?.losses?.[g] ?? last?.losses?.[g])?.toFixed(5) ?? "—",
            "loss",
          ),
          node(
            "p",
            localValidation
              ? "Local-phase validation error · 128K tokens"
              : `Latest batch hidden error · ${fmt(tokens)} trained tokens`,
          ),
        );
        if (validation)
          n.append(node("p", `Validation forward KL ${validation.mean_forward_kl.toFixed(5)}`));
        else if (current)
          n.append(
            node(
              "p",
              `Latest batch KL ${current.forward_kl.toFixed(5)} · ${fmt(current.tokens)} tokens`,
            ),
          );
        return n;
      }),
    );
    el("legend").replaceChildren(
      ...colors.map((color, g) => {
        const n = node("span", `● Group ${g}`);
        n.style.color = color;
        return n;
      }),
    );
    plot(data.events);
    el("backup").textContent = data.backup.message || data.backup.status;
    el("updated").textContent = "Refreshed " + new Date(data.time * 1000).toLocaleTimeString();
    el("events").replaceChildren(
      ...data.events
        .filter((e) => e.kind !== "step")
        .slice(-30)
        .reverse()
        .map((e) => {
          const n = node("div", "", "event");
          n.append(
            node("time", new Date(e.time * 1000).toLocaleTimeString()),
            node(
              "span",
              [e.stage || e.kind, e.message || (e.group !== undefined ? `group ${e.group}` : "")]
                .filter(Boolean)
                .join(" · "),
            ),
          );
          return n;
        }),
    );
    el("logs").textContent = Object.entries(data.logs)
      .map(([name, text]) => `=== ${name} ===\n${text}`)
      .join("\n\n");
  } catch (error) {
    el("connection").textContent = "Connection interrupted";
  }
}
update();
el("latency-length").addEventListener("change", update);
el("latency-batch").addEventListener("change", update);
setInterval(update, 3000);
