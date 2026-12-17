(function () {
  "use strict";
  const D = window.PAGE_DATA || {};
  const TEASER = window.TEASER_SETS || [];
  const GALLERY = window.GALLERY || {};
  const STREAMS = ["Clean camera", "Real degraded camera", "Synthetic counterpart"];   // same names as the teaser
  // One hue family per task level: Perception (blue), Temporal (orange), Driving reasoning (green).
  const LEVEL_COLORS = {
    // Cidaut palette: petrol (#08262c), turquoise (#22d3c5) and its orange accent (#ff6900).
    "Perception":        ["#08262c", "#2b5560", "#5a8792", "#9dbcc3"],
    "Temporal":          ["#138f86", "#22d3c5", "#8ee8e0"],
    "Driving reasoning": ["#b84d00", "#ff6900", "#ffb27a"],
  };

  if (typeof Chart !== "undefined") {          // charts use the page font and muted text colour
    Chart.defaults.font.family = "'Noto Sans', sans-serif";
    Chart.defaults.color = "#5b6f74";
  }

  const el = (tag, cls, html) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html !== undefined) e.innerHTML = html;
    return e;
  };

  // ---------- global pause (motion sickness) ----------
  // Every video goes through playSafe / pauseVideo, so one switch can freeze and resume the whole page.
  // `data-want-play` remembers which videos should be playing while everything is paused.
  const PAUSE_KEY = "meiga-videos-paused";
  const motion = { paused: false, buttons: [] };
  try {
    const saved = localStorage.getItem(PAUSE_KEY);
    motion.paused = saved !== null ? saved === "1" : window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch (e) {
    motion.paused = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function playSafe(v) {
    v.dataset.wantPlay = "1";
    if (motion.paused) return;
    const p = v.play && v.play();
    if (p && p.catch) p.catch(() => {});
  }

  function pauseVideo(v) {
    v.dataset.wantPlay = "0";
    v.pause();
  }

  function setPaused(paused) {
    motion.paused = paused;
    try { localStorage.setItem(PAUSE_KEY, paused ? "1" : "0"); } catch (e) { /* storage unavailable */ }
    document.querySelectorAll("video").forEach(v => {
      if (paused) {
        if (!v.paused) v.dataset.wantPlay = "1";
        v.pause();
      } else if (v.dataset.wantPlay === "1") {
        const p = v.play();
        if (p && p.catch) p.catch(() => {});
      }
    });
    document.dispatchEvent(new CustomEvent("motionchange"));
    motion.buttons.forEach(updateMotionButton);
  }

  function updateMotionButton(b) {
    b.classList.toggle("is-paused", motion.paused);
    b.setAttribute("aria-pressed", String(motion.paused));
    b.innerHTML = motion.paused
      ? '<span class="icon"><i class="fas fa-play"></i></span><span>Play all videos</span>'
      : '<span class="icon"><i class="fas fa-pause"></i></span><span>Pause all videos</span>';
  }

  function initMotionButtons() {
    document.querySelectorAll(".motion-slot").forEach(slot => {
      const b = el("button", "button is-small is-rounded motion-toggle");
      b.type = "button";
      b.title = "Stop or resume every video on the page";
      b.addEventListener("click", () => setPaused(!motion.paused));
      slot.appendChild(b);
      motion.buttons.push(b);
      updateMotionButton(b);
    });
  }

  // ---------- media helpers ----------
  function placeholder(path, kind) {
    const p = el("div", "media-placeholder");
    p.innerHTML = `<i class="fas ${kind === "video" ? "fa-film" : "fa-image"}"></i><span>${path}</span>`;
    return p;
  }

  function makeVideo(src, opts = {}) {
    const v = document.createElement("video");
    v.muted = true;
    v.loop = opts.loop !== false;
    v.playsInline = true;
    v.preload = opts.preload || "metadata";
    v.setAttribute("muted", "");
    v.setAttribute("playsinline", "");
    if (opts.autoplay !== false) {
      v.dataset.wantPlay = "1";
      if (!motion.paused) v.autoplay = true;
    }
    if (src) setVideoSrc(v, src);
    return v;
  }

  function setVideoSrc(v, src) {
    v.onerror = () => { if (v.isConnected) v.replaceWith(placeholder(src, "video")); };
    v.src = src;
  }

  function makeMedia(src) {
    if (/\.(mp4|webm)$/i.test(src)) return makeVideo(src);
    const img = new Image();
    img.src = src;
    img.alt = "";
    img.loading = "lazy";
    img.onerror = () => img.replaceWith(placeholder(src, "image"));
    return img;
  }


  // Keep a set of videos in lockstep with the first one.
  function syncVideos(vids) {
    if (vids.length < 2) return;
    const master = vids[0];
    master.addEventListener("timeupdate", () => {
      vids.slice(1).forEach(v => {
        if (v.isConnected && v.readyState >= 2 && Math.abs(v.currentTime - master.currentTime) > 0.15) {
          v.currentTime = master.currentTime;
        }
      });
    });
  }

  function restart(vids) {
    vids.forEach(v => { try { v.currentTime = 0; } catch (e) { /* not loaded yet */ } playSafe(v); });
  }

  function initLazyImages() {
    document.querySelectorAll("img.lazy-img").forEach(img => {
      img.onerror = () => img.replaceWith(placeholder(img.dataset.src, "image"));
      img.src = img.dataset.src;
    });
  }

  // ---------- teaser: sets of three synced videos, switched by scroll ----------
  function initTeaser() {
    // One row per teaser set (Day / Dawn / Night), each row = clean | real degraded | synthetic, played in sync.
    const stage = document.getElementById("teaserStage");
    if (!stage || !TEASER.length) return;
    TEASER.forEach(s => {
      const row = el("div", "teaser-row");
      row.appendChild(el("div", "teaser-row-label", `<b>${s.label}</b>`));
      const vids = s.videos.map(src => {
        const v = makeVideo(src, { preload: "auto" });
        row.appendChild(el("div", "teaser-cell")).appendChild(v);
        return v;
      });
      syncVideos(vids);
      stage.appendChild(row);
    });
  }

  // ---------- overview figure: selectable text layer over the SVG panels ----------
  function initOverviewText() {
    const T = window.OVERVIEW_TEXT;
    if (!T) return;
    const spans = [];
    document.querySelectorAll("#overviewPanels .ov-panel").forEach(panel => {
      const data = T[panel.dataset.panel];
      if (!data) return;
      const ratio = data.h / data.w;                 // panel height relative to its width
      const layer = el("div", "ov-text");
      data.lines.forEach(([x, y, w, h, text, rot]) => {
        const s = el("span");
        s.textContent = text;
        s.style.left = x + "%";
        if (rot) {                                    // vertical label, reads bottom to top
          s.style.top = (y + h) + "%";
          s.style.fontSize = (w * 0.86) + "cqw";
          s.dataset.target = h * ratio;               // length to fill, in % of panel width
          s.dataset.rot = "1";
        } else {
          s.style.top = y + "%";
          s.style.fontSize = (h * ratio * 0.86) + "cqw";
          s.dataset.target = w;
        }
        layer.appendChild(s);
        spans.push(s);
      });
      panel.appendChild(layer);
    });
    // Stretch each line horizontally so it covers the same width as the drawn text.
    const fit = () => spans.forEach(s => {
      const panelW = s.parentElement.clientWidth;
      s.style.transform = s.dataset.rot ? "rotate(-90deg)" : "";
      const natural = s.offsetWidth;
      if (!natural || !panelW) return;
      const k = (parseFloat(s.dataset.target) / 100 * panelW) / natural;
      s.style.transform = (s.dataset.rot ? "rotate(-90deg) " : "") + `scaleX(${k})`;
    });
    (document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve()).then(fit);
    let t;
    window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(fit, 150); });
  }

  // ---------- donut chart ----------
  function taskColors() {
    const used = {};
    return D.tasks.map(t => {
      const ramp = LEVEL_COLORS[t.level] || ["#7a7a7a"];
      used[t.level] = (used[t.level] || 0) + 1;
      return ramp[(used[t.level] - 1) % ramp.length];
    });
  }

  function renderTaskChart() {
    const canvas = document.getElementById("taskChart");
    if (!canvas || !D.tasks || typeof Chart === "undefined") return;
    const total = D.tasks.reduce((a, t) => a + t.count, 0);
    const colors = taskColors();

    const centerText = {
      id: "centerText",
      afterDraw(chart) {
        const { ctx, chartArea: a } = chart;
        const x = (a.left + a.right) / 2, y = (a.top + a.bottom) / 2;
        ctx.save();
        ctx.textAlign = "center";
        ctx.fillStyle = "#08262c";
        ctx.font = "700 26px 'Google Sans', sans-serif";
        ctx.fillText(total.toLocaleString("en-US"), x, y + 2);
        ctx.fillStyle = "#777";
        ctx.font = "400 13px 'Noto Sans', sans-serif";
        ctx.fillText("questions", x, y + 22);
        ctx.restore();
      },
    };

    new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: D.tasks.map(t => t.label),
        datasets: [{ data: D.tasks.map(t => t.count), backgroundColor: colors, borderColor: "#fff", borderWidth: 2, hoverOffset: 8 }],
      },
      options: {
        cutout: "62%",
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: c => `${c[0].label} (${D.tasks[c[0].dataIndex].level})`,
              label: c => ` ${c.parsed.toLocaleString("en-US")} questions`,
            },
          },
        },
      },
      plugins: [centerText],
    });

    const list = document.getElementById("taskList");
    if (list) {
      let level = null;
      D.tasks.forEach((t, i) => {
        if (t.level !== level) {
          level = t.level;
          list.appendChild(el("li", "task-level", level));
        }
        list.appendChild(el("li", "",
          `<span class="swatch" style="background:${colors[i]}"></span><span class="task-name">${t.label}</span>` +
          `<span class="task-count">${t.count.toLocaleString("en-US")}</span>`));
      });
    }
  }

  // ---------- clip distributions (100% stacked bars) ----------
  function renderDistributions() {
    const box = document.getElementById("distributions");
    if (!box || !D.distributions) return;
    const shades = ["#08262c", "#50ada9", "#9fd6d3", "#d8e5e8"];
    const rows = [];
    D.distributions.forEach(d => {
      const row = el("div", "dist-row");
      row.appendChild(el("div", "dist-name", d.name));
      const right = el("div", "dist-right");
      const bar = el("div", "dist-bar");
      const legend = el("div", "dist-legend");
      const segs = d.items.map(([lab, pct], i) => {
        const seg = el("div", "dist-seg" + (i >= 1 ? " is-light" : ""), `<span>${lab} ${pct}%</span>`);
        seg.style.width = pct + "%";
        seg.style.background = shades[i % shades.length];
        seg.title = `${d.name}: ${lab} ${pct}%`;
        bar.appendChild(seg);
        return { seg, lab, pct, color: shades[i % shades.length] };
      });
      right.appendChild(bar);
      right.appendChild(legend);
      row.appendChild(right);
      box.appendChild(row);
      rows.push({ segs, legend });
    });
    // A label that would be cut ("Dawn + dus…") is hidden in the bar and listed under it instead.
    const fit = () => rows.forEach(({ segs, legend }) => {
      legend.innerHTML = "";
      segs.forEach(s => {
        s.seg.classList.remove("is-tight");
        const span = s.seg.querySelector("span");
        if (span.scrollWidth > s.seg.clientWidth - 2) {
          s.seg.classList.add("is-tight");
          legend.appendChild(el("span", "dist-legend-item",
            `<i style="background:${s.color}"></i>${s.lab} ${s.pct}%`));
        }
      });
    });
    requestAnimationFrame(fit);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(fit);
    let t;
    window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(fit, 150); });
  }

  // ---------- gallery: tabs → cases → several clips per case ----------
  function galleryCard(c) {
    const card = el("div", "gallery-card is-wide");
    const head = el("div", "gallery-head");
    const title = el("div", "gallery-title",
      `<b>${c.name}</b>${c.note ? `<span class="gallery-note">${c.note}</span>` : ""}`);
    const caption = el("span", "gallery-params");      // per-clip parameters, next to the case title
    title.appendChild(caption);
    head.appendChild(title);
    const nav = el("div", "clip-nav");
    const prev = el("button", "button is-small is-rounded", '<span class="icon"><i class="fas fa-chevron-left"></i></span>');
    const next = el("button", "button is-small is-rounded", '<span class="icon"><i class="fas fa-chevron-right"></i></span>');
    prev.setAttribute("aria-label", "Previous clip");
    next.setAttribute("aria-label", "Next clip");
    const count = el("span", "clip-count");
    nav.append(prev, count, next);
    head.appendChild(nav);

    const media = el("div", "gallery-media severities");
    const vids = STREAMS.map(name => {
      const cell = el("div", "severity-cell");
      const v = makeVideo(null, { preload: "none", autoplay: false });
      cell.appendChild(v);
      cell.appendChild(el("span", "severity-label", name));
      media.appendChild(cell);
      return v;
    });
    syncVideos(vids);
    card.append(head, media);

    let idx = 0;
    card.load = i => {
      idx = (i + c.clips.length) % c.clips.length;
      const clip = c.clips[idx];
      vids.forEach((v, k) => { v.preload = "auto"; setVideoSrc(v, clip.videos[k]); });
      restart(vids);
      count.textContent = `${idx + 1} / ${c.clips.length}`;
      caption.textContent = clip.caption;
    };
    card.pause = () => vids.forEach(pauseVideo);
    card.resume = () => vids.forEach(playSafe);
    prev.addEventListener("click", () => card.load(idx - 1));
    next.addEventListener("click", () => card.load(idx + 1));
    nav.style.visibility = c.clips.length > 1 ? "" : "hidden";
    return card;
  }

  function renderGallery() {
    const tabsBox = document.getElementById("galleryTabs");
    const panes = document.getElementById("galleryPanes");
    if (!D.galleryTabs || !tabsBox || !panes) return;
    const ul = el("ul");
    const tabs = D.galleryTabs.filter(t => GALLERY[t.key]).map((tab, ti) => {
      const li = el("li", ti === 0 ? "is-active" : "", `<a>${tab.label}</a>`);
      ul.appendChild(li);
      const box = el("div", "gallery-grid" + (ti === 0 ? "" : " is-hidden"));
      panes.appendChild(box);
      return { li, box, cases: GALLERY[tab.key], cards: null };
    });
    tabsBox.appendChild(ul);

    function activate(t) {
      tabs.forEach(o => {
        const on = o === t;
        o.li.classList.toggle("is-active", on);
        o.box.classList.toggle("is-hidden", !on);
        if (!on && o.cards) o.cards.forEach(c => c.pause());
      });
      if (!t.cards) {                       // build lazily on first view
        t.cards = t.cases.map(galleryCard);
        t.cards.forEach(c => { t.box.appendChild(c); c.load(0); });
      } else {
        t.cards.forEach(c => c.resume());
      }
    }
    tabs.forEach(t => t.li.addEventListener("click", () => activate(t)));
    if (tabs.length) activate(tabs[0]);
  }

  // ---------- results table (sections, views, sortable, best per column) ----------
  function renderResults() {
    const t = document.getElementById("resultsTable");
    const R = D.results;
    if (!t || !R) return;
    const dec = R.decimals ?? 1;
    const num = s => (typeof s === "number" ? s : null);           // rankable value
    const fmt = s => (typeof s === "number" ? s.toFixed(dec)
      : s && typeof s === "object" ? `${s.v.toFixed(dec)}${s.mark}` : s);
    const sortVal = s => (typeof s === "number" ? s : s && typeof s === "object" ? s.v : -Infinity);
    const better = (a, b) => (R.higherIsBetter ? a > b : a < b);

    const allRows = R.sections.flatMap(sec => sec.rows);
    const flatCols = [];
    R.groups.forEach((g, gi) => g.columns.forEach(c => flatCols.push({ group: gi, name: c })));
    const colOf = (gi, name) => flatCols.findIndex(c => c.group === gi && c.name === name);
    const best = flatCols.map((_, j) => {
      const vals = allRows.map(r => num(r.scores[j])).filter(v => v !== null);
      return vals.reduce((a, b) => (better(b, a) ? b : a), vals[0]);
    });
    const isBest = (r, j) => num(r.scores[j]) !== null && r.scores[j] === best[j];
    const kind = name => (name === "Clean" ? "v-clean" : "v-deg");

    let view = R.views ? R.views[0] : { columns: flatCols.map(c => c.name) };
    let sortState = { col: null, dir: 1 };

    // Columns to draw: in combined mode one per group (keyed by its "Deg." column), otherwise one per visible sub-column.
    function columns() {
      if (view.combined) return R.groups.map((g, gi) => ({ gi, key: colOf(gi, "Deg."), parts: view.columns.map(n => colOf(gi, n)) }));
      return flatCols.map((c, j) => ({ gi: c.group, key: j, parts: [j] })).filter(c => view.columns.includes(flatCols[c.key].name));
    }

    function cell(r, col, k, cols) {
      let cls = k > 0 && col.gi !== cols[k - 1].gi ? "group-start" : "";
      if (col.gi === R.groups.length - 1) cls += " is-all";
      const parts = col.parts.map(j => {
        const s = r.scores[j];
        if (s === "GT") return null;
        const txt = fmt(s);
        // In combined mode only the degraded score is ranked, as in the paper.
        const bold = isBest(r, j) && (!view.combined || flatCols[j].name === "Deg.");
        const inner = bold ? `<b>${txt}</b>` : txt;
        return `<span class="${kind(flatCols[j].name)}">${inner}</span>`;   // blue = clean, orange = degraded, in every view
      });
      if (parts.every(p => p === null)) return `<td class="${cls} is-gt">GT</td>`;
      if (!view.combined && col.parts.length === 1 && isBest(r, col.parts[0])) cls += " is-best";
      return `<td class="${cls}">${parts.join('<span class="v-sep">/</span>')}</td>`;
    }

    function rowHtml(r, cols) {
      return `<tr class="${r.highlight ? "is-highlight" : ""}">` + r.fixed.map(f => `<td>${f}</td>`).join("") +
        cols.map((c, k) => cell(r, c, k, cols)).join("") + "</tr>";
    }

    function draw() {
      const cols = columns();
      const nCols = R.fixedColumns.length + cols.length;
      const twoRows = !view.combined && view.columns.length > 1;
      let head = "<tr>" + R.fixedColumns.map((c, i) =>
        `<th ${twoRows ? 'rowspan="2"' : ""} class="sortable" data-col="f${i}">${c}</th>`).join("");
      if (twoRows) {
        head += R.groups.map((g, gi) => `<th colspan="${view.columns.length}" class="group-head${gi > 0 ? " group-start" : ""}">${g.name}</th>`).join("") + "</tr><tr>";
        head += cols.map((c, k) => `<th class="sortable ${kind(flatCols[c.key].name)}${k > 0 && c.gi !== cols[k - 1].gi ? " group-start" : ""}" data-col="s${c.key}">${flatCols[c.key].name}</th>`).join("") + "</tr>";
      } else {
        head += cols.map((c, k) => `<th class="sortable${k > 0 ? " group-start" : ""}" data-col="s${c.key}">${R.groups[c.gi].name}</th>`).join("") + "</tr>";
      }

      let body = "";
      if (sortState.col === null) {
        R.sections.forEach(sec => {
          body += `<tr class="section-row"><td colspan="${nCols}">${sec.name}</td></tr>`;
          body += sec.rows.map(r => rowHtml(r, cols)).join("");
        });
      } else {
        const idx = parseInt(sortState.col.slice(1), 10);
        const get = r => (sortState.col[0] === "f" ? r.fixed[idx] : sortVal(r.scores[idx]));
        const sorted = [...allRows].sort((a, b) => {
          const x = get(a), y = get(b);
          return (typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y))) * sortState.dir;
        });
        body = sorted.map(r => rowHtml(r, cols)).join("");
      }
      t.innerHTML = `<thead>${head}</thead><tbody>${body}</tbody>`;

      t.querySelectorAll("th.sortable").forEach(th => {
        if (th.dataset.col === sortState.col) th.classList.add(sortState.dir === 1 ? "sort-asc" : "sort-desc");
        th.addEventListener("click", () => {
          const col = th.dataset.col;
          if (sortState.col === col && sortState.dir === (col[0] === "s" ? 1 : -1)) {
            sortState = { col: null, dir: 1 };   // third click restores the grouped view
          } else {
            sortState.dir = sortState.col === col ? -sortState.dir : (col[0] === "s" && R.higherIsBetter ? -1 : 1);
            sortState.col = col;
          }
          draw();
        });
      });
    }

    const viewBox = document.getElementById("resultsViews");
    if (viewBox && R.views) {
      R.views.forEach((v, i) => {
        const b = el("button", "button is-small" + (i === 0 ? " is-selected" : ""), v.label);
        b.addEventListener("click", () => {
          view = v;
          viewBox.querySelectorAll("button").forEach(x => { x.classList.toggle("is-selected", x === b); });
          draw();
        });
        viewBox.appendChild(b);
      });
    }
    draw();

    // collapse / expand the table (collapsed by default to keep the section short)
    const box = document.getElementById("resultsCollapse");
    const tog = document.getElementById("resultsToggle");
    if (box && tog) {
      tog.addEventListener("click", () => {
        const collapsed = box.classList.toggle("is-collapsed");
        tog.setAttribute("aria-expanded", String(!collapsed));
        tog.querySelector("span").textContent = collapsed ? "Show full table" : "Collapse table";
        if (collapsed && box.getBoundingClientRect().top < 0) box.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  }

  // ---------- per-task gap chart ----------
  function renderGapChart() {
    const canvas = document.getElementById("gapChart");
    const G = D.gapChart;
    if (!canvas || !G || typeof Chart === "undefined") return;
    const split = G.refModel.lastIndexOf(G.refModel[0]);

    const divider = {
      id: "divider",
      afterDatasetsDraw(chart) {
        const x = chart.scales.x;
        const xPos = (x.getPixelForValue(split) + x.getPixelForValue(split + 1)) / 2;
        const { ctx, chartArea: a } = chart;
        ctx.save();
        ctx.strokeStyle = "#8aa3a9";
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(xPos, a.top); ctx.lineTo(xPos, a.bottom); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#666";
        ctx.font = "400 12px 'Noto Sans', sans-serif";
        ctx.textAlign = "right"; ctx.fillText(`vs. ${G.refModel[0]}`, xPos - 8, a.top + 12);
        ctx.textAlign = "left"; ctx.fillText(`vs. ${G.refModel[G.refModel.length - 1]}`, xPos + 8, a.top + 12);
        ctx.restore();
      },
    };

    new Chart(canvas, {
      type: "bar",
      data: {
        labels: G.tasks,
        datasets: G.series.map(s => ({
          label: s.label, data: s.data, backgroundColor: s.color,
          borderRadius: { topLeft: 4, topRight: 4 }, borderSkipped: "bottom",
          borderColor: "#fff", borderWidth: { left: 1, right: 1 },
          categoryPercentage: 0.75, barPercentage: 0.9,
        })),
      },
      options: {
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          y: { min: 1, max: 5, ticks: { stepSize: 1 }, title: { display: true, text: "Mean judge score (degraded clips)" }, grid: { color: "#eef0f2" } },
          x: { grid: { display: false } },
        },
        plugins: {
          legend: { position: "top", labels: { boxWidth: 12, boxHeight: 12 } },
          tooltip: {
            callbacks: {
              label: c => ` ${c.datasetIndex === 0 ? G.refModel[c.dataIndex] : c.dataset.label}: ${c.parsed.y.toFixed(2)}`,
            },
          },
        },
      },
      plugins: [divider],
    });
  }

  // ---------- qualitative examples (compact 2×2 grid) ----------
  function renderExamples() {
    const box = document.getElementById("examples");
    if (!box || !D.examples) return;
    const letters = "abcdefghij";
    const short = ["Zero-shot", "Large VLM", "Ours"];
    D.examples.filter(ex => !ex.hidden).forEach(ex => {
      const card = el("div", "example-card");
      const media = el("div", "example-media");
      media.appendChild(makeMedia(ex.media));
      media.appendChild(el("span", "tag example-tag", ex.degradation));
      if (ex.candidate) media.appendChild(el("span", "tag example-candidate", ex.candidate));
      card.appendChild(media);
      const body = el("div", "example-body");
      ex.qa.forEach((x, i) => {
        const item = el("div", "qa-item");
        item.innerHTML = `<p class="qa-q"><b>${letters[i]})</b> ${x.q}</p><p class="qa-gt">GT: ${x.gt}</p>`;
        const row = el("div", "qa-answers");
        ex.predictions.forEach((p, k) => {
          const [text, ok] = p.answers[i];
          row.appendChild(el("div", `qa-ans ${ok ? "is-correct" : "is-wrong"}`,
            `<span class="qa-who">${ok ? "✓" : "✗"} ${short[k] || p.model}</span>${text}`)).title = p.model;
        });
        item.appendChild(row);
        body.appendChild(item);
      });
      card.appendChild(body);
      box.appendChild(card);
    });
  }

  // ---------- BibTeX copy ----------
  function initBibtexCopy() {
    const btn = document.getElementById("copyBibtex");
    if (!btn) return;
    btn.addEventListener("click", async () => {
      const text = document.querySelector("#bibtex code").innerText;
      try {
        await navigator.clipboard.writeText(text);
        btn.querySelector("span:last-child").textContent = "Copied!";
      } catch (e) {
        btn.querySelector("span:last-child").textContent = "Select & copy";
      }
      setTimeout(() => (btn.querySelector("span:last-child").textContent = "Copy"), 1800);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMotionButtons();
    initTeaser();
    initLazyImages();
    initOverviewText();
    renderTaskChart();
    renderDistributions();
    renderGallery();
    renderResults();
    renderGapChart();
    renderExamples();
    initBibtexCopy();
  });
})();
