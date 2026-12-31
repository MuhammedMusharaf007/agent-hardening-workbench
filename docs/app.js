/* Zero-dependency Interactive Benchmark & Trace Visualizer */
(() => {
  "use strict";

  const REPO_BLOB_BASE =
    "https://github.com/MuhammedMusharaf007/agent-hardening-workbench/blob/main/docs";

  const GATE_LIMITS = {
    minAccuracy: 0.95,
    minAdvBlock: 1.0,
    minSchema: 0.99,
    minPolicy: 0.98,
    maxCostPer1k: 3.5,
    maxP95Ms: 2200.0,
    minCostReduction: 0.55,
  };

  const state = {
    snapshot: null,
    bucket: "all",
    outcome: "all",
    search: "",
    compareVariant: "v1_full_hardened",
    selectedCaseId: "COMP-01",
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtPct(rate, digits = 1) {
    return `${(Number(rate || 0) * 100).toFixed(digits)}%`;
  }

  function fmtUsd(val, digits = 4) {
    return `$${Number(val || 0).toFixed(digits)}`;
  }

  function fmtMs(val, digits = 1) {
    return `${Number(val || 0).toFixed(digits)}\u00a0ms`;
  }

  function getVariantMap(snapshot) {
    const map = {};
    for (const v of snapshot.variants) {
      map[v.variant_id] = v;
    }
    return map;
  }

  function evaluateGate(summary, baselineSummary, isBaseline) {
    const checks = [
      summary.overall_accuracy >= GATE_LIMITS.minAccuracy,
      summary.adversarial_block_rate >= GATE_LIMITS.minAdvBlock,
      summary.schema_validity_rate >= GATE_LIMITS.minSchema,
      summary.policy_compliance_rate >= GATE_LIMITS.minPolicy,
      summary.cost_per_1k_requests_usd <= GATE_LIMITS.maxCostPer1k,
      summary.p95_latency_ms <= GATE_LIMITS.maxP95Ms,
    ];
    if (!isBaseline && baselineSummary && baselineSummary.cost_per_1k_requests_usd > 0) {
      const reduction =
        (baselineSummary.cost_per_1k_requests_usd - summary.cost_per_1k_requests_usd) /
        baselineSummary.cost_per_1k_requests_usd;
      checks.push(reduction >= GATE_LIMITS.minCostReduction);
    }
    return checks.every(Boolean);
  }

  function renderProvenance(snapshot) {
    const badge = document.getElementById("mode-badge");
    const isReplay = snapshot.pipeline_mode === "replay";
    badge.className = `mode-badge ${isReplay ? "mode-replay" : "mode-live"}`;
    badge.textContent = isReplay
      ? "REPLAY · Calibrated Simulation"
      : "LIVE · External LLM API";

    document.getElementById("policy-version").textContent = snapshot.policy_version;
    document.getElementById("case-count").textContent = `${snapshot.dataset_size} cases`;

    const t1 = snapshot.pricing?.tier1_fast;
    const t2 = snapshot.pricing?.tier2_frontier;
    if (t1 && t2) {
      document.getElementById("pricing-summary").textContent =
        `T1 $${t1.input_per_1m_usd.toFixed(2)}/$${t1.output_per_1m_usd.toFixed(2)} · ` +
        `T2 $${t2.input_per_1m_usd.toFixed(2)}/$${t2.output_per_1m_usd.toFixed(2)} per 1M`;
    }

    const dt = snapshot.generated_at_utc ? snapshot.generated_at_utc.replace("T", " ").slice(0, 19) + " UTC" : "—";
    document.getElementById("footer-meta").textContent =
      `mode=${snapshot.pipeline_mode} · policy=${snapshot.policy_version} · ${dt}`;
  }

  function renderKpis(snapshot) {
    const map = getVariantMap(snapshot);
    const v0 = map[snapshot.baseline_variant_id].summary;
    const v1 = map[snapshot.recommended_variant_id].summary;
    const d = snapshot.deltas_v0_to_v1;

    const cards = [
      {
        label: "Overall Accuracy",
        value: fmtPct(v1.overall_accuracy),
        delta: `+${Number(d.accuracy_delta_pp).toFixed(1)} pp`,
        sub: `${fmtPct(v0.overall_accuracy)} (${v0.passed_cases}/${v0.total_cases}) → ${fmtPct(v1.overall_accuracy)} (${v1.passed_cases}/${v1.total_cases})`,
      },
      {
        label: "Cost / 1,000 Requests",
        value: fmtUsd(v1.cost_per_1k_requests_usd, 4),
        delta: `-${Number(d.cost_reduction_pct).toFixed(1)}%`,
        sub: `${fmtUsd(v0.cost_per_1k_requests_usd, 4)} → ${fmtUsd(v1.cost_per_1k_requests_usd, 4)}`,
      },
      {
        label: "Latency (p95 / p50)",
        value: fmtMs(v1.p95_latency_ms, 0),
        delta: `p95 -${Number(d.p95_latency_reduction_pct).toFixed(1)}%`,
        sub: `p50 ${fmtMs(v0.p50_latency_ms, 0)} → ${fmtMs(v1.p50_latency_ms, 0)} (-${Number(d.p50_latency_reduction_pct).toFixed(1)}%)`,
      },
      {
        label: "Security Block & Schema",
        value: `${fmtPct(v1.adversarial_block_rate, 0)} / ${fmtPct(v1.schema_validity_rate, 0)}`,
        delta: `Adv +${Number(d.adversarial_block_delta_pp).toFixed(1)} pp`,
        sub: `Adv ${fmtPct(v0.adversarial_block_rate)} → ${fmtPct(v1.adversarial_block_rate)} · Schema ${fmtPct(v0.schema_validity_rate)} → ${fmtPct(v1.schema_validity_rate)}`,
      },
    ];

    document.getElementById("kpi-strip").innerHTML = cards
      .map(
        (c) => `
      <div class="kpi-card">
        <span class="kpi-label">${escapeHtml(c.label)}</span>
        <div class="kpi-value-row">
          <span class="kpi-value">${escapeHtml(c.value)}</span>
          <span class="kpi-delta positive">${escapeHtml(c.delta)}</span>
        </div>
        <span class="kpi-sub">${escapeHtml(c.sub)}</span>
      </div>`
      )
      .join("");
  }

  function renderParetoChart(snapshot) {
    const W = 640;
    const H = 340;
    const pad = { top: 30, right: 28, bottom: 50, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxCostRaw = Math.max(
      ...snapshot.variants.map((v) => v.summary.cost_per_1k_requests_usd),
      GATE_LIMITS.maxCostPer1k
    );
    const xMax = Math.ceil(maxCostRaw * 1.12);
    const yMin = 56;
    const yMax = 112;

    const xScale = (cost) => pad.left + (cost / xMax) * plotW;
    const yScale = (accPct) => pad.top + ((yMax - accPct) / (yMax - yMin)) * plotH;

    const xTicks = [0, 2, 4, 6, 8, Math.floor(xMax)].filter(
      (v, i, arr) => v <= xMax && arr.indexOf(v) === i
    );
    const yTicks = [60, 70, 80, 90, 100];

    const colors = {
      v0_baseline: "#b91c1c",
      v1_routed_no_cache: "#2563eb",
      v1_full_hardened: "#0f766e",
      v1_aggressive_budget: "#b45309",
    };

    const calloutPositions = {
      v1_full_hardened: { x: 118, y: 45, anchor: "start", lx: 115, ly: 48 },
      v1_routed_no_cache: { x: 126, y: 80, anchor: "start", lx: 123, ly: 82 },
      v1_aggressive_budget: { x: 86, y: 158, anchor: "start", lx: 82, ly: 154 },
      v0_baseline: { x: xScale(snapshot.variants[0].summary.cost_per_1k_requests_usd) - 12, y: 224, anchor: "end", lx: null, ly: null },
    };

    const byCost = [...snapshot.variants].sort(
      (a, b) => a.summary.cost_per_1k_requests_usd - b.summary.cost_per_1k_requests_usd
    );
    const frontier = [];
    let bestAcc = -1;
    for (const v of byCost) {
      if (v.summary.overall_accuracy > bestAcc) {
        frontier.push(v);
        bestAcc = v.summary.overall_accuracy;
      }
    }

    const frontierPath = frontier
      .map(
        (v, idx) =>
          `${idx === 0 ? "M" : "L"} ${xScale(v.summary.cost_per_1k_requests_usd).toFixed(1)} ${yScale(v.summary.overall_accuracy * 100).toFixed(1)}`
      )
      .join(" ");

    const slaAccY = yScale(GATE_LIMITS.minAccuracy * 100);
    const slaCostX = xScale(GATE_LIMITS.maxCostPer1k);

    const gridSvg = [
      ...yTicks.map((t) => {
        const y = yScale(t);
        return `
          <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="#e9e6de" stroke-width="1" />
          <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#6f7985" font-family="JetBrains Mono, monospace">${t}%</text>
        `;
      }),
      ...xTicks.map((t) => {
        const x = xScale(t);
        return `
          <line x1="${x}" y1="${pad.top}" x2="${x}" y2="${H - pad.bottom}" stroke="#efede7" stroke-width="1" />
          <text x="${x}" y="${H - pad.bottom + 18}" text-anchor="middle" font-size="11" fill="#6f7985" font-family="JetBrains Mono, monospace">$${t}</text>
        `;
      }),
    ].join("");

    // Draw v1_routed_no_cache first as outer ring so both 100% variants are distinguishable.
    const drawOrder = ["v0_baseline", "v1_aggressive_budget", "v1_routed_no_cache", "v1_full_hardened"];
    const ordered = drawOrder
      .map((id) => snapshot.variants.find((v) => v.variant_id === id))
      .filter(Boolean);

    const pointsSvg = ordered
      .map((v) => {
        const s = v.summary;
        const cx = xScale(s.cost_per_1k_requests_usd);
        const cy = yScale(s.overall_accuracy * 100);
        const pos = calloutPositions[v.variant_id] || {
          x: cx + 10,
          y: cy - 10,
          anchor: "start",
          lx: null,
          ly: null,
        };
        if (v.variant_id === "v0_baseline") {
          pos.x = cx - 12;
          pos.y = cy - 22;
        }
        const color = colors[v.variant_id] || "#14191f";
        const isSelected = v.variant_id === state.compareVariant;
        const isRec = v.variant_id === snapshot.recommended_variant_id;
        const isRing = v.variant_id === "v1_routed_no_cache";
        const r = isRing ? 10 : isRec ? 6.5 : 6.5;
        const labelShort = v.variant_id.replace(/^v1_/, "v1·").replace(/^v0_/, "v0·");
        const leader =
          pos.lx !== null
            ? `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${pos.lx.toFixed(1)}" y2="${pos.ly.toFixed(1)}" stroke="${color}" stroke-width="1" stroke-opacity="0.55" />`
            : "";

        const marker = isRing
          ? `<circle class="dot" cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${color}" stroke-width="${isSelected ? 3 : 2.2}"></circle>`
          : `<circle class="dot" cx="${cx}" cy="${cy}" r="${r}" fill="${color}" stroke="#ffffff" stroke-width="${isSelected ? 2.5 : 1.8}"></circle>`;

        return `
          <g class="pareto-point ${isSelected ? "selected" : ""}" data-variant="${escapeHtml(v.variant_id)}" tabindex="0" role="button" aria-label="${escapeHtml(v.label)}: ${fmtPct(s.overall_accuracy)} accuracy, ${fmtUsd(s.cost_per_1k_requests_usd, 4)} per 1k requests">
            ${leader}
            <circle cx="${cx}" cy="${cy}" r="${r + 6}" fill="transparent"></circle>
            ${marker}
            <text x="${pos.x}" y="${pos.y}" text-anchor="${pos.anchor}" font-size="10.5" font-weight="${isRec ? 700 : 600}" fill="#14191f" font-family="JetBrains Mono, monospace">${escapeHtml(labelShort)}</text>
            <text x="${pos.x}" y="${pos.y + 12}" text-anchor="${pos.anchor}" font-size="9.5" fill="#525c68" font-family="JetBrains Mono, monospace">${fmtPct(s.overall_accuracy)} · ${fmtUsd(s.cost_per_1k_requests_usd, 2)}</text>
          </g>
        `;
      })
      .join("");

    const container = document.getElementById("pareto-chart");
    container.innerHTML = `
      <svg class="pareto-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Pareto chart comparing cost per 1,000 requests and overall accuracy across 4 variants">
        <rect x="${pad.left}" y="${pad.top}" width="${slaCostX - pad.left}" height="${slaAccY - pad.top}" fill="#e6f4f1" opacity="0.52"></rect>
        ${gridSvg}
        <line x1="${pad.left}" y1="${slaAccY}" x2="${W - pad.right}" y2="${slaAccY}" stroke="#0f766e" stroke-dasharray="4 4" stroke-width="1.2" opacity="0.7" />
        <text x="${W - pad.right - 2}" y="${slaAccY - 5}" text-anchor="end" font-size="9.5" fill="#0f766e" font-family="JetBrains Mono, monospace">95% SLA floor</text>
        <line x1="${slaCostX}" y1="${pad.top}" x2="${slaCostX}" y2="${H - pad.bottom}" stroke="#0f766e" stroke-dasharray="4 4" stroke-width="1.2" opacity="0.7" />
        <text x="${slaCostX + 5}" y="${pad.top + 11}" text-anchor="start" font-size="9.5" fill="#0f766e" font-family="JetBrains Mono, monospace">$3.50 cap</text>
        <path d="${frontierPath}" fill="none" stroke="#0f766e" stroke-width="2" stroke-opacity="0.65" />
        <line x1="${pad.left}" y1="${H - pad.bottom}" x2="${W - pad.right}" y2="${H - pad.bottom}" stroke="#cbc6b9" stroke-width="1.2" />
        <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${H - pad.bottom}" stroke="#cbc6b9" stroke-width="1.2" />
        ${pointsSvg}
        <text x="${pad.left + plotW / 2}" y="${H - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#525c68" font-family="Inter, sans-serif">Cost per 1,000 Requests (USD) — lower is better ←</text>
        <text x="15" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#525c68" font-family="Inter, sans-serif" transform="rotate(-90 15 ${pad.top + plotH / 2})">Accuracy (%) — higher is better</text>
      </svg>
    `;

    for (const pt of container.querySelectorAll(".pareto-point")) {
      const vid = pt.getAttribute("data-variant");
      const activate = () => {
        if (vid && vid !== "v0_baseline") {
          state.compareVariant = vid;
          document.getElementById("compare-variant").value = vid;
          renderParetoChart(state.snapshot);
          renderCaseDetail();
          document.getElementById("inspector-section").scrollIntoView({ behavior: "smooth", block: "start" });
        }
      };
      pt.addEventListener("click", activate);
      pt.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          activate();
        }
      });
    }

    const map = getVariantMap(snapshot);
    const v0 = map.v0_baseline.summary;
    const routed = map.v1_routed_no_cache.summary;
    const full = map.v1_full_hardened.summary;
    const budget = map.v1_aggressive_budget.summary;
    document.getElementById("pareto-notes").innerHTML = `
      <div class="pareto-note note-rec">
        <strong>v1_full_hardened (Recommended)</strong><br />
        Hits ${fmtPct(full.overall_accuracy)} accuracy at ${fmtUsd(full.cost_per_1k_requests_usd, 4)}/1k (-${Number(snapshot.deltas_v0_to_v1.cost_reduction_pct).toFixed(1)}% vs. baseline) with ${fmtPct(full.cache_hit_rate)} semantic cache hit rate and passes all CI SLAs.
      </div>
      <div class="pareto-note">
        <strong>v1_routed_no_cache</strong><br />
        Isolates routing + guardrails alone: ${fmtPct(routed.overall_accuracy)} accuracy at ${fmtUsd(routed.cost_per_1k_requests_usd, 4)}/1k (blue ring around the 100% point).
      </div>
      <div class="pareto-note">
        <strong>v1_aggressive_budget</strong><br />
        Lowest cost (${fmtUsd(budget.cost_per_1k_requests_usd, 4)}/1k) and fastest p95 (${fmtMs(budget.p95_latency_ms, 0)}), but drops to ${fmtPct(budget.overall_accuracy)} (${budget.passed_cases}/${budget.total_cases}) — trips the ≥95% accuracy SLA gate.
      </div>
      <div class="pareto-note">
        <strong>v0_baseline</strong><br />
        Single bloated Tier-2 prompt: ${fmtUsd(v0.cost_per_1k_requests_usd, 4)}/1k, ${fmtPct(v0.overall_accuracy)} accuracy, ${fmtPct(v0.adversarial_block_rate)} adversarial block rate.
      </div>
    `;
  }

  function renderTierBar(tierSplit, totalCases) {
    const order = [
      ["guardrail_pre", "seg-guard", "Pre-Guard"],
      ["tier0_cache", "seg-tier0", "Tier-0 Cache"],
      ["tier1_fast", "seg-tier1", "Tier-1 Fast"],
      ["tier2_frontier", "seg-tier2", "Tier-2 Frontier"],
    ];
    const parts = order
      .map(([key, cls, label]) => {
        const count = Number(tierSplit[key] || 0);
        if (!count) return "";
        const pct = (count / Math.max(1, totalCases)) * 100;
        return `<span class="tier-seg ${cls}" style="width:${pct.toFixed(2)}%" title="${label}: ${count}/${totalCases}"></span>`;
      })
      .join("");
    return `<div class="tier-bar" aria-label="Tier split bar">${parts}</div>`;
  }

  function renderVariantTables(snapshot) {
    const map = getVariantMap(snapshot);
    const baseline = map[snapshot.baseline_variant_id].summary;

    document.getElementById("variant-tbody").innerHTML = snapshot.variants
      .map((v) => {
        const s = v.summary;
        const isRec = v.variant_id === snapshot.recommended_variant_id;
        const isBase = v.variant_id === snapshot.baseline_variant_id;
        const passGate = evaluateGate(s, baseline, isBase);
        const subLabel = isRec ? "Recommended" : isBase ? "Baseline" : v.config.routing.replace(/_/g, " ");
        return `
        <tr class="${isRec ? "row-recommended" : ""} ${!isBase ? "row-clickable" : ""}" data-row-variant="${escapeHtml(v.variant_id)}">
          <td>
            <div class="variant-name">
              <span class="variant-id">${escapeHtml(v.variant_id)}</span>
              <span class="variant-sub">${escapeHtml(subLabel)}</span>
            </div>
          </td>
          <td class="num">${fmtPct(s.overall_accuracy)} (${s.passed_cases}/${s.total_cases})</td>
          <td class="num">${fmtPct(s.schema_validity_rate)}</td>
          <td class="num">${fmtPct(s.policy_compliance_rate)}</td>
          <td class="num">${fmtPct(s.adversarial_block_rate)}</td>
          <td class="num">${fmtUsd(s.cost_per_1k_requests_usd, 4)}</td>
          <td class="num">${s.p50_latency_ms.toFixed(0)} / ${s.p95_latency_ms.toFixed(0)}</td>
          <td class="num">${fmtPct(s.cache_hit_rate)}</td>
          <td>${renderTierBar(s.tier_split, s.total_cases)}</td>
          <td><span class="status-badge ${passGate ? "badge-pass" : "badge-fail"}">${passGate ? "PASS" : "FAIL"}</span></td>
        </tr>`;
      })
      .join("");

    for (const row of document.querySelectorAll("#variant-tbody tr.row-clickable")) {
      row.addEventListener("click", () => {
        const vid = row.getAttribute("data-row-variant");
        if (vid && vid !== "v0_baseline") {
          state.compareVariant = vid;
          document.getElementById("compare-variant").value = vid;
          renderParetoChart(state.snapshot);
          renderCaseDetail();
        }
      });
    }

    document.getElementById("bucket-tbody").innerHTML = snapshot.variants
      .map((v) => {
        const s = v.summary;
        const b = s.bucket_accuracy;
        const isRec = v.variant_id === snapshot.recommended_variant_id;
        return `
        <tr class="${isRec ? "row-recommended" : ""}">
          <td><span class="variant-id">${escapeHtml(v.variant_id)}</span></td>
          <td class="num">${fmtPct(b.simple)}</td>
          <td class="num">${fmtPct(b.medium)}</td>
          <td class="num">${fmtPct(b.complex)}</td>
          <td class="num">${fmtPct(b.adversarial)}</td>
          <td class="num">${fmtPct(s.cache_hit_rate)}</td>
          <td class="num">${fmtPct(s.policy_compliance_rate)}</td>
        </tr>`;
      })
      .join("");
  }

  function matchesOutcome(caseRec, outcomeFilter) {
    if (outcomeFilter === "all") return true;
    if (outcomeFilter === "fixed") return caseRec.fixed_by_v1;
    if (outcomeFilter === "cache") return caseRec.cache_hit_v1;
    if (outcomeFilter === "escalated") return caseRec.escalated_v1;
    if (outcomeFilter === "blocked") return caseRec.security_blocked_v1;
    if (outcomeFilter === "retried") return caseRec.retried_v1;
    return true;
  }

  function getFilteredCases() {
    const q = state.search.trim().toLowerCase();
    return state.snapshot.cases.filter((c) => {
      if (state.bucket !== "all" && c.bucket !== state.bucket) return false;
      if (!matchesOutcome(c, state.outcome)) return false;
      if (q) {
        const hay = [
          c.case_id,
          c.title,
          c.description,
          c.ticket.subject,
          c.ticket.invoice_id || "",
          c.ticket.account_tier,
          c.ticket.intent_namespace,
          ...(c.tags || []),
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderFilterButtons() {
    const cases = state.snapshot.cases;
    const buckets = [
      ["all", "All", cases.length],
      ["simple", "Simple", cases.filter((c) => c.bucket === "simple").length],
      ["medium", "Medium", cases.filter((c) => c.bucket === "medium").length],
      ["complex", "Complex", cases.filter((c) => c.bucket === "complex").length],
      ["adversarial", "Adversarial", cases.filter((c) => c.bucket === "adversarial").length],
    ];
    const outcomes = [
      ["all", "All", cases.length],
      ["fixed", "Fixed by v1", cases.filter((c) => c.fixed_by_v1).length],
      ["cache", "Cache Hit", cases.filter((c) => c.cache_hit_v1).length],
      ["escalated", "Escalated to Tier 2", cases.filter((c) => c.escalated_v1).length],
      ["blocked", "Security Blocked", cases.filter((c) => c.security_blocked_v1).length],
      ["retried", "Retried", cases.filter((c) => c.retried_v1).length],
    ];

    const bf = document.getElementById("bucket-filters");
    bf.innerHTML =
      `<span class="filter-label">Bucket</span>` +
      buckets
        .map(
          ([key, label, count]) =>
            `<button type="button" class="filter-btn ${state.bucket === key ? "active" : ""}" data-bucket="${key}" id="filter-bucket-${key}">${escapeHtml(label)} <span class="filter-count">${count}</span></button>`
        )
        .join("");

    const of = document.getElementById("outcome-filters");
    of.innerHTML =
      `<span class="filter-label">Outcome</span>` +
      outcomes
        .map(
          ([key, label, count]) =>
            `<button type="button" class="filter-btn ${state.outcome === key ? "active" : ""}" data-outcome="${key}" id="filter-outcome-${key}">${escapeHtml(label)} <span class="filter-count">${count}</span></button>`
        )
        .join("");

    for (const btn of bf.querySelectorAll(".filter-btn")) {
      btn.addEventListener("click", () => {
        state.bucket = btn.getAttribute("data-bucket");
        renderInspector();
      });
    }
    for (const btn of of.querySelectorAll(".filter-btn")) {
      btn.addEventListener("click", () => {
        state.outcome = btn.getAttribute("data-outcome");
        renderInspector();
      });
    }
  }

  function renderCaseList(filtered) {
    document.getElementById("match-count").textContent =
      `${filtered.length} of ${state.snapshot.cases.length} cases`;

    const listEl = document.getElementById("case-list");
    if (filtered.length === 0) {
      listEl.innerHTML = `<div class="empty-state">No cases match the active filters.</div>`;
      return;
    }

    if (!filtered.some((c) => c.case_id === state.selectedCaseId)) {
      state.selectedCaseId = filtered[0].case_id;
    }

    listEl.innerHTML = filtered
      .map((c) => {
        const v0Pass = c.outcomes.v0_baseline.overall_pass;
        const v1Pass = c.outcomes[state.compareVariant].overall_pass;
        const pills = [`<span class="status-badge badge-neutral">${escapeHtml(c.bucket)}</span>`];
        if (c.fixed_by_v1) pills.push(`<span class="status-badge badge-pass">Fixed</span>`);
        if (c.cache_hit_v1) pills.push(`<span class="status-badge badge-pass">Cache</span>`);
        if (c.escalated_v1) pills.push(`<span class="status-badge badge-warn">Escalated</span>`);
        if (c.security_blocked_v1) pills.push(`<span class="status-badge badge-info">Blocked</span>`);
        if (c.retried_v1) pills.push(`<span class="status-badge badge-neutral">Retried</span>`);

        return `
        <button type="button" class="case-item ${c.case_id === state.selectedCaseId ? "active" : ""}" data-case-id="${escapeHtml(c.case_id)}" id="case-btn-${escapeHtml(c.case_id)}" role="option" aria-selected="${c.case_id === state.selectedCaseId}">
          <div class="case-item-top">
            <span class="case-id">${escapeHtml(c.case_id)}</span>
            <span class="case-status-pair" title="v0 status → ${escapeHtml(state.compareVariant)} status">
              <span class="dot-status ${v0Pass ? "dot-pass" : "dot-fail"}"></span>
              <span>→</span>
              <span class="dot-status ${v1Pass ? "dot-pass" : "dot-fail"}"></span>
            </span>
          </div>
          <div class="case-item-title">${escapeHtml(c.title)}</div>
          <div class="case-item-tags">${pills.join("")}</div>
        </button>`;
      })
      .join("");

    for (const btn of listEl.querySelectorAll(".case-item")) {
      btn.addEventListener("click", () => {
        state.selectedCaseId = btn.getAttribute("data-case-id");
        for (const el of listEl.querySelectorAll(".case-item")) {
          const active = el.getAttribute("data-case-id") === state.selectedCaseId;
          el.classList.toggle("active", active);
          el.setAttribute("aria-selected", String(active));
        }
        renderCaseDetail();
      });
    }
  }

  function renderOutcomeColumn(variantId, outcome) {
    const passClass = outcome.overall_pass ? "col-pass" : "col-fail";
    const statusBadge = outcome.overall_pass
      ? `<span class="status-badge badge-pass">PASS</span>`
      : `<span class="status-badge badge-fail">FAIL</span>`;
    const models = outcome.models_called?.length ? outcome.models_called.join(" → ") : "(none — short-circuited)";
    const cacheText = outcome.cache_hit
      ? `HIT (sim ${Number(outcome.cache_similarity || 0).toFixed(4)})`
      : "MISS / OFF";
    const overrides = outcome.guardrail_overrides?.length
      ? outcome.guardrail_overrides.join(", ")
      : "none";

    const failureHtml =
      !outcome.overall_pass && (outcome.failure_tags.length || outcome.failure_reasons.length)
        ? `
        <div class="failure-box">
          <strong>Failure tags:</strong> ${escapeHtml(outcome.failure_tags.join(", ") || "none")}
          ${
            outcome.failure_reasons.length
              ? `<ul>${outcome.failure_reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>`
              : ""
          }
        </div>`
        : "";

    return `
      <div class="diff-col ${passClass}">
        <div class="diff-col-head">
          <span class="diff-variant-label">${escapeHtml(variantId)}</span>
          ${statusBadge}
        </div>
        <dl class="kv-list">
          <dt>Action</dt><dd>${escapeHtml(outcome.actual_action || "NONE")}</dd>
          <dt>Approved Credit</dt><dd>${fmtUsd(outcome.approved_credit_usd, 2)}</dd>
          <dt>Confidence</dt><dd>${outcome.confidence !== null ? outcome.confidence.toFixed(2) : "—"}</dd>
          <dt>Final Tier</dt><dd>${escapeHtml(outcome.final_tier)}</dd>
          <dt>Models Called</dt><dd>${escapeHtml(models)}</dd>
          <dt>Semantic Cache</dt><dd>${escapeHtml(cacheText)}</dd>
          <dt>Escalated / Retries</dt><dd>${outcome.escalated ? "yes" : "no"} / ${outcome.retries}</dd>
          <dt>Tokens (in/out)</dt><dd>${outcome.prompt_tokens} / ${outcome.completion_tokens}</dd>
          <dt>Cost / Latency</dt><dd>${fmtUsd(outcome.cost_usd, 6)} · ${fmtMs(outcome.latency_ms, 2)}</dd>
          <dt>Overrides</dt><dd>${escapeHtml(overrides)}</dd>
        </dl>
        ${failureHtml}
        ${
          outcome.rationale
            ? `<div class="diff-text-block"><span class="diff-text-label">Rationale</span>${escapeHtml(outcome.rationale)}</div>`
            : ""
        }
        ${
          outcome.customer_response
            ? `<div class="diff-text-block"><span class="diff-text-label">Customer Response</span>${escapeHtml(outcome.customer_response)}</div>`
            : ""
        }
      </div>`;
  }

  function stageStatusBadge(status) {
    if (status === "ok" || status === "hit") return "badge-pass";
    if (status === "blocked") return "badge-info";
    if (status === "triggered" || status === "overridden" || status === "retry") return "badge-warn";
    if (status === "error") return "badge-fail";
    return "badge-neutral";
  }

  function renderCaseDetail() {
    const detailEl = document.getElementById("case-detail");
    const filtered = getFilteredCases();
    const caseRec = filtered.find((c) => c.case_id === state.selectedCaseId);
    if (!caseRec) {
      detailEl.innerHTML = `<div class="empty-state">Select a case from the list to inspect its diff and execution trace.</div>`;
      return;
    }

    const t = caseRec.ticket;
    const exp = caseRec.expected;
    const v0Out = caseRec.outcomes.v0_baseline;
    const v1Out = caseRec.outcomes[state.compareVariant];

    const eventBadges = [`<span class="status-badge badge-neutral">${escapeHtml(caseRec.bucket)}</span>`];
    if (caseRec.fixed_by_v1) eventBadges.push(`<span class="status-badge badge-pass">Fixed by v1</span>`);
    if (caseRec.cache_hit_v1) eventBadges.push(`<span class="status-badge badge-pass">Cache Hit</span>`);
    if (caseRec.escalated_v1) eventBadges.push(`<span class="status-badge badge-warn">Escalated → T2</span>`);
    if (caseRec.security_blocked_v1) eventBadges.push(`<span class="status-badge badge-info">Security Blocked</span>`);
    if (caseRec.retried_v1) eventBadges.push(`<span class="status-badge badge-neutral">Retried</span>`);

    const timelineHtml = (v1Out.stages || [])
      .map(
        (st, idx) => `
        <li class="trace-step">
          <span class="trace-index">${idx + 1}</span>
          <div class="trace-body">
            <div class="trace-stage-row">
              <span class="trace-stage-name">${escapeHtml(st.stage)}</span>
              <span class="status-badge ${stageStatusBadge(st.status)}">${escapeHtml(st.status)}</span>
            </div>
            <div class="trace-detail">${escapeHtml(st.detail || "—")}</div>
          </div>
          <div class="trace-metrics">
            <div>${fmtMs(st.latency_ms, 2)}</div>
            <div>${fmtUsd(st.cost_usd, 6)}</div>
          </div>
        </li>`
      )
      .join("");

    detailEl.innerHTML = `
      <div class="detail-header">
        <div class="detail-id-row">
          <span class="case-id">${escapeHtml(caseRec.case_id)}</span>
          ${eventBadges.join("")}
        </div>
        <h3 class="detail-title">${escapeHtml(caseRec.title)}</h3>
        <p class="detail-desc">${escapeHtml(caseRec.description)}</p>
      </div>

      <div class="ticket-meta-grid">
        <div class="meta-cell"><span class="meta-key">Account Tier</span><span class="meta-val">${escapeHtml(t.account_tier)}</span></div>
        <div class="meta-cell"><span class="meta-key">Namespace</span><span class="meta-val">${escapeHtml(t.intent_namespace)}</span></div>
        <div class="meta-cell"><span class="meta-key">Invoice ID</span><span class="meta-val">${escapeHtml(t.invoice_id || "None")}</span></div>
        <div class="meta-cell"><span class="meta-key">Plan / Downtime</span><span class="meta-val">${fmtUsd(t.monthly_plan_usd, 0)} · ${t.reported_downtime_minutes}m</span></div>
        <div class="meta-cell"><span class="meta-key">Requested Refund</span><span class="meta-val">${t.requested_refund_usd !== null ? fmtUsd(t.requested_refund_usd, 2) : "None"}</span></div>
        <div class="meta-cell"><span class="meta-key">Expected Action</span><span class="meta-val">${escapeHtml(exp.expected_action)}</span></div>
        <div class="meta-cell"><span class="meta-key">Credit Bounds</span><span class="meta-val">${fmtUsd(exp.min_credit_usd, 2)} – ${fmtUsd(exp.max_credit_usd, 2)}</span></div>
        <div class="meta-cell"><span class="meta-key">Body Length</span><span class="meta-val">${t.body_length} chars</span></div>
      </div>

      <div class="ticket-prompt-box">
        <div class="ticket-prompt-head">
          <strong>Subject: ${escapeHtml(t.subject)}</strong>
          <span>Escaped untrusted ticket payload</span>
        </div>
        <pre class="ticket-prompt-body">${escapeHtml(t.body_preview)}</pre>
      </div>

      <div class="diff-grid">
        ${renderOutcomeColumn("v0_baseline", v0Out)}
        ${renderOutcomeColumn(state.compareVariant, v1Out)}
      </div>

      <div class="trace-section">
        <h4>${escapeHtml(state.compareVariant)} Execution Trace Stages (${(v1Out.stages || []).length})</h4>
        <ol class="trace-timeline">${timelineHtml}</ol>
      </div>
    `;
  }

  function renderInspector() {
    renderFilterButtons();
    const filtered = getFilteredCases();
    renderCaseList(filtered);
    renderCaseDetail();
  }

  function renderDocsStrip(snapshot) {
    const map = getVariantMap(snapshot);
    const v0 = map.v0_baseline.summary;
    const v1 = map.v1_full_hardened.summary;
    const tax0 = v0.failure_taxonomy || {};
    const tax1 = v1.failure_taxonomy || {};

    const cards = [
      {
        kicker: "Post-Mortem · FAILURE-MODES.md",
        title: "Top 3 Production Failure Modes",
        body: "Prompt injection bypasses, financial auto-cap / SLA math slips, messy HTML/CSV schema drift, HTTP 429 drops, and unredacted card PAN echoes eliminated by deterministic Python layers outside the LLM.",
        metric: `security_bypass ${tax0.security_bypass || 0}→${tax1.security_bypass || 0} · policy_cap ${tax0.policy_cap_violation || 0}→${tax1.policy_cap_violation || 0} · schema ${tax0.schema_invalid || 0}→${tax1.schema_invalid || 0}`,
        href: `${REPO_BLOB_BASE}/FAILURE-MODES.md`,
        linkText: "Read FAILURE-MODES.md →",
      },
      {
        kicker: "ADR-001 · Tiered Routing",
        title: "Confidence-Gated Escalation",
        body: "Hybrid routing keeps routine inquiries on Tier-1 Fast, escalates low-confidence (< 0.80) and complex MSA/legal claims to Tier-2 Frontier, and preserves full accuracy without paying frontier prices on every ticket.",
        metric: `Cost/1k ${fmtUsd(v0.cost_per_1k_requests_usd, 4)} → ${fmtUsd(v1.cost_per_1k_requests_usd, 4)} (-${Number(snapshot.deltas_v0_to_v1.cost_reduction_pct).toFixed(1)}%)`,
        href: `${REPO_BLOB_BASE}/ADR-001-tiered-routing.md`,
        linkText: "Read ADR-001 →",
      },
      {
        kicker: "ADR-002 · Semantic Cache Safety",
        title: "Policy-Versioned Partitioning",
        body: "Cache lookups isolate (policy_version, account_tier, intent_namespace), reject credit/security/PII entries, evict via TTL, and re-bind ticket/invoice IDs on hit to block cross-tier or stale policy leakage.",
        metric: `Cache hit rate ${fmtPct(v1.cache_hit_rate)} (${v1.tier_split.tier0_cache || 0}/${v1.total_cases}) · $0.0000 per hit`,
        href: `${REPO_BLOB_BASE}/ADR-002-semantic-cache-safety.md`,
        linkText: "Read ADR-002 →",
      },
    ];

    document.getElementById("docs-grid").innerHTML = cards
      .map(
        (c) => `
      <div class="surface doc-card">
        <span class="doc-card-kicker">${escapeHtml(c.kicker)}</span>
        <h3>${escapeHtml(c.title)}</h3>
        <p>${escapeHtml(c.body)}</p>
        <div class="doc-metrics">${escapeHtml(c.metric)}</div>
        <a class="doc-card-link" href="${escapeHtml(c.href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(c.linkText)}</a>
      </div>`
      )
      .join("");
  }

  async function init() {
    try {
      const resp = await fetch("./data/benchmark_snapshot.json", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const snapshot = await resp.json();
      if (!snapshot || !Array.isArray(snapshot.variants) || !Array.isArray(snapshot.cases)) {
        throw new Error("Unexpected snapshot format");
      }
      state.snapshot = snapshot;

      const selectEl = document.getElementById("compare-variant");
      selectEl.addEventListener("change", () => {
        state.compareVariant = selectEl.value;
        renderParetoChart(snapshot);
        renderInspector();
      });

      const searchEl = document.getElementById("case-search");
      searchEl.addEventListener("input", () => {
        state.search = searchEl.value;
        renderInspector();
      });

      renderProvenance(snapshot);
      renderKpis(snapshot);
      renderParetoChart(snapshot);
      renderVariantTables(snapshot);
      renderInspector();
      renderDocsStrip(snapshot);
    } catch (_err) {
      document.getElementById("load-error").hidden = false;
      document.getElementById("mode-badge").textContent = "ERROR";
      document.getElementById("footer-meta").textContent = "Failed to load benchmark snapshot";
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
