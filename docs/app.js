(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

  /* ---------- decision replay ---------- */
  var cases = window.REPLAY_CASES || [];
  var tabs = document.querySelector(".case-tabs");
  var cur = null, raf = 0, t0 = 0, elapsed = 0, playing = false;

  function buildTokens(host, c) {
    host.textContent = "";
    var ends = {}, acc = 0;
    c.steps.forEach(function (n) { acc += n; ends[acc] = true; });
    c.tokens.forEach(function (tk, i) {
      var special = tk.indexOf("<|") === 0;
      var s = el("span", "tok pending" + (special ? " special" : ""), tk.replace(/^ /, "·"));
      if (host.id === "sp-tokens" && ends[i] && i < c.tokens.length - 1) s.className += " step-end";
      host.appendChild(s);
    });
  }
  function show(host, n, flashFrom) {
    var kids = host.children;
    for (var i = 0; i < kids.length; i++) {
      var on = i < n;
      if (on && kids[i].classList.contains("pending")) {
        kids[i].classList.remove("pending"); kids[i].classList.add("on");
        if (flashFrom != null && i >= flashFrom) kids[i].classList.add("flash");
      } else if (!on && !kids[i].classList.contains("pending")) {
        kids[i].classList.add("pending"); kids[i].classList.remove("on", "flash");
      }
    }
  }
  function render(ms) {
    var c = cur, nTok = c.tokens.length;
    var arDone = Math.min(1, ms / c.ar_reason_ms), spDone = Math.min(1, ms / c.sp_reason_ms);
    var arN = 1 + Math.floor(arDone * (nTok - 1) + 1e-9);
    var stepsDone = Math.floor(spDone * c.steps.length + 1e-9), spN = 1, prevN = 1;
    for (var i = 0; i < stepsDone; i++) { prevN = spN; spN += c.steps[i]; }
    show($("ar-tokens"), arN); show($("sp-tokens"), spN, prevN);
    $("ar-bar").style.width = (arDone * 100) + "%"; $("sp-bar").style.width = (spDone * 100) + "%";
    $("ar-clock").textContent = Math.round(Math.min(ms, c.ar_reason_ms)) + " ms";
    $("sp-clock").textContent = Math.round(Math.min(ms, c.sp_reason_ms)) + " ms";
    $("ar-meta").textContent = (arN - 1) + " of " + (nTok - 1) + " tokens · one pass of the 10B model per token";
    $("sp-meta").textContent = "verification step " + Math.min(stepsDone, c.steps.length) + " of " + c.steps.length +
      " · committed per step: " + c.steps.join(" + ");
    if (spDone >= 1 && arDone < 1) $("verdict").textContent = "Speculative decoding has finished. The baseline is still writing.";
    else if (arDone >= 1) $("verdict").textContent = "Same " + (nTok - 1) + " tokens. Reasoning " + c.ar_reason_ms + " ms → " + c.sp_reason_ms +
      " ms (" + (c.ar_reason_ms / c.sp_reason_ms).toFixed(1) + "×); whole decision " + c.e2e_ar_ms + " ms → " + c.e2e_sp_ms + " ms (" +
      (c.e2e_ar_ms / c.e2e_sp_ms).toFixed(2) + "×).";
    else $("verdict").textContent = "";
  }
  function frame(now) {
    var speed = parseFloat($("speed").value);
    elapsed += (now - t0) * speed; t0 = now;
    render(elapsed);
    if (elapsed < cur.ar_reason_ms) raf = requestAnimationFrame(frame);
    else { playing = false; $("play").textContent = "Replay"; }
  }
  function stop() { cancelAnimationFrame(raf); playing = false; }
  function reset() { stop(); elapsed = 0; $("play").textContent = "Play"; render(0); }
  function select(i) {
    cur = cases[i];
    Array.prototype.forEach.call(tabs.children, function (b, j) { b.classList.toggle("active", j === i); b.setAttribute("aria-selected", j === i); });
    $("case-img").src = cur.img; $("case-img").alt = "Front camera frame at the decision: " + cur.text;
    $("case-source").textContent = cur.source;
    $("case-decision").textContent = "prefill " + cur.prefill_ms + " ms · trajectory head " + cur.plan_ms + " ms (same for both)";
    buildTokens($("ar-tokens"), cur); buildTokens($("sp-tokens"), cur);
    reset();
  }
  if (cases.length && tabs) {
    cases.forEach(function (c, i) {
      var b = el("button", "", c.label); b.setAttribute("role", "tab");
      b.addEventListener("click", function () { select(i); });
      tabs.appendChild(b);
    });
    $("play").addEventListener("click", function () {
      if (playing) { stop(); $("play").textContent = "Resume"; return; }
      if (elapsed >= cur.ar_reason_ms) elapsed = 0;
      playing = true; $("play").textContent = "Pause"; t0 = performance.now(); raf = requestAnimationFrame(frame);
    });
    $("reset").addEventListener("click", reset);
    select(1);
    if (location.hash === "#replay-end") { elapsed = cur.ar_reason_ms; render(elapsed); }
  }

  /* ---------- attention budget ---------- */
  var ATTN = {
    mrope: { visual: 84.5, trajectory: 7.1, generated: 8.4, entropy: "0.404",
      note: "Mirroring the target: the softmax pools on the image block and leaves little for the positions that determine the next routine token." },
    flat: { visual: 70.8, trajectory: 8.4, generated: 20.8, entropy: "0.540",
      note: "FlatRoPE: attention on the tokens generated so far rises from 8.4% to 20.8%, and the entropy over non-visual tokens from 0.404 to 0.540." }
  };
  var LABELS = { visual: "Visual tokens", trajectory: "Trajectory history", generated: "Generated text" };
  var bars = $("attn-bars");
  if (bars) {
    Object.keys(LABELS).forEach(function (k) {
      var row = el("div", "bar-row"); row.dataset.k = k;
      row.appendChild(el("span", "", LABELS[k]));
      var tr = el("div", "bar-track"); tr.appendChild(el("div", "bar-fill")); row.appendChild(tr);
      row.appendChild(el("span", "bar-val", "")); bars.appendChild(row);
    });
    var setRope = function (key) {
      var d = ATTN[key];
      Array.prototype.forEach.call(bars.children, function (row) {
        var v = d[row.dataset.k];
        row.querySelector(".bar-fill").style.width = v + "%"; row.querySelector(".bar-val").textContent = v.toFixed(1) + "%";
      });
      $("attn-note").textContent = d.note + " Entropy over non-visual tokens: " + d.entropy + ".";
      document.querySelectorAll("[data-rope]").forEach(function (b) { b.classList.toggle("active", b.dataset.rope === key); });
    };
    document.querySelectorAll("[data-rope]").forEach(function (b) { b.addEventListener("click", function () { setRope(b.dataset.rope); }); });
    setRope("mrope");
  }

  /* ---------- results (Table 1 of the paper) ---------- */
  // row: [draft, rotary, K, ours?, L_on, dL_on, reason_on, e2e_on, L_off, dL_off, reason_off, e2e_off, bold flags "LRE/LRE"]
  var RESULTS = {
    "Alpamayo-R1": { note: "10B, Qwen3-VL backbone. Drafts distilled on PhysicalAI-AV.", rows: [
      ["EAGLE-3", "3D M-RoPE", 16, 0, "7.03", "", "1.78", "1.32", "7.74", "", "1.96", "1.36", "--E/---"],
      ["EAGLE-3", "FlatRoPE (ours)", 16, 1, "6.92", "-0.11", "1.74", "1.30", "7.79", "+0.05", "1.98", "1.38", "---/---"],
      ["EAGLE-3", "FlatRoPE + AARL (ours)", 16, 1, "7.07", "+0.04", "1.80", "1.31", "7.81", "+0.07", "2.02", "1.41", "LR-/LRE"],
      ["DFlash", "3D M-RoPE", 16, 0, "4.73", "", "3.04", "1.46", "5.36", "", "3.54", "1.51", "---/-RE", 1],
      ["DFlash", "FlatRoPE (ours)", 16, 1, "5.10", "+0.37", "3.24", "1.50", "5.33", "-0.03", "3.54", "1.51", "LRE/-RE"],
      ["DFlash", "FlatRoPE + AARL (ours)", 16, 1, "5.10", "+0.37", "3.24", "1.50", "5.38", "+0.02", "3.54", "1.51", "LRE/LRE"]] },
    "Alpamayo-R1.5": { note: "10B successor on the same backbone. FlashDrive is the released drafter for this target.", rows: [
      ["DFlash", "3D M-RoPE", 16, 0, "5.63", "", "3.72", "1.51", "6.56", "", "4.51", "1.55", "---/---"],
      ["DFlash", "FlashDrive", 8, 0, "3.52", "", "2.46", "1.38", "3.58", "", "2.51", "1.38", "---/---"],
      ["DFlash", "FlatRoPE (ours)", 16, 1, "5.80", "+0.17", "3.93", "1.53", "6.62", "+0.06", "4.66", "1.56", "---/---"],
      ["DFlash", "FlatRoPE + AARL (ours)", 16, 1, "5.86", "+0.23", "3.99", "1.54", "6.66", "+0.10", "4.70", "1.57", "LRE/LRE"],
      ["EAGLE-3", "3D M-RoPE", 16, 0, "7.29", "", "1.80", "1.30", "8.59", "", "2.13", "1.37", "---/---", 1],
      ["EAGLE-3", "FlatRoPE (ours)", 16, 1, "7.69", "+0.40", "1.90", "1.32", "8.72", "+0.13", "2.17", "1.37", "---/---"],
      ["EAGLE-3", "FlatRoPE + AARL (ours)", 16, 1, "7.92", "+0.63", "1.96", "1.34", "8.91", "+0.32", "2.20", "1.38", "LRE/LRE"]] },
    "AutoVLA": { note: "Qwen2.5-VL-3B backbone, about 430 reasoning tokens per decision. Drafts distilled on nuPlan.", rows: [
      ["DFlash", "3D M-RoPE", 8, 0, "2.99", "", "2.42", "2.30", "2.66", "", "1.98", "2.21", "---/---"],
      ["DFlash", "FlatRoPE (ours)", 8, 1, "3.07", "+0.08", "2.43", "2.38", "2.73", "+0.07", "2.19", "2.19", "L--/---"],
      ["DFlash", "FlatRoPE + AARL (ours)", 8, 1, "3.07", "+0.08", "2.45", "2.39", "2.74", "+0.08", "2.28", "2.28", "LRE/LRE"]] },
    "ORION": { note: "LLaVA / LLaMA backbone with native 1D positions, so no 3D mirror exists. Drafts distilled on Bench2Drive.", rows: [
      ["DFlash", "FlatRoPE (native 1D)", 16, 0, "5.68", "", "2.74", "2.59", "3.84", "", "1.98", "1.91", "---/---"],
      ["DFlash", "FlatRoPE + AARL (ours)", 16, 1, "6.31", "+0.63", "3.00", "2.81", "4.04", "+0.20", "2.06", "1.99", "LRE/LRE"],
      ["EAGLE-3", "FlatRoPE (native 1D)", 8, 0, "6.38", "", "3.83", "3.48", "5.54", "", "3.34", "3.08", "---/---", 1],
      ["EAGLE-3", "FlatRoPE + AARL (ours)", 8, 1, "6.64", "+0.26", "3.98", "3.60", "5.64", "+0.10", "3.39", "3.12", "LRE/LRE"]] }
  };
  var rtabs = $("result-tabs"), tbody = document.querySelector("#result-table tbody");
  function cell(text, bold, delta, suffix) {
    var td = el("td", "num"), main = bold ? el("b", "", text + (suffix || "")) : document.createTextNode(text + (suffix || ""));
    td.appendChild(main);
    if (delta) td.appendChild(el("span", "delta " + (delta.charAt(0) === "+" ? "up" : "down"), delta.replace("-", "−")));
    return td;
  }
  function showTarget(name) {
    var d = RESULTS[name]; tbody.textContent = "";
    d.rows.forEach(function (r) {
      var tr = el("tr", (r[3] ? "ours" : "") + (r[13] ? " sep" : "")), b = r[12].split("/");
      tr.appendChild(el("td", "", r[0])); tr.appendChild(el("td", "", r[1])); tr.appendChild(el("td", "num", String(r[2])));
      tr.appendChild(cell(r[4], b[0][0] === "L", r[5])); tr.appendChild(cell(r[6], b[0][1] === "R", "", "×")); tr.appendChild(cell(r[7], b[0][2] === "E", "", "×"));
      tr.appendChild(cell(r[8], b[1][0] === "L", r[9])); tr.appendChild(cell(r[10], b[1][1] === "R", "", "×")); tr.appendChild(cell(r[11], b[1][2] === "E", "", "×"));
      tbody.appendChild(tr);
    });
    $("result-note").textContent = name + ": " + d.note + " Small coloured numbers are the change in L against the first row of the same draft family; highlighted rows are ours; bold marks the best of each family.";
    Array.prototype.forEach.call(rtabs.children, function (b) { b.classList.toggle("active", b.textContent === name); });
  }
  if (rtabs && tbody) {
    Object.keys(RESULTS).forEach(function (name) {
      var b = el("button", "", name); b.setAttribute("role", "tab");
      b.addEventListener("click", function () { showTarget(name); }); rtabs.appendChild(b);
    });
    showTarget("Alpamayo-R1.5");
  }

  /* ---------- device figures ---------- */
  document.querySelectorAll("#device-tabs button").forEach(function (b) {
    b.addEventListener("click", function () {
      $("device-img").src = b.dataset.img;
      document.querySelectorAll("#device-tabs button").forEach(function (o) { o.classList.toggle("active", o === b); });
    });
  });

  /* ---------- copy BibTeX ---------- */
  var copy = $("copy-bib");
  if (copy) copy.addEventListener("click", function () {
    var text = $("bibtex").textContent, done = function () { $("copy-state").textContent = "Copied"; setTimeout(function () { $("copy-state").textContent = ""; }, 1800); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, function () {});
    else { var r = document.createRange(); r.selectNodeContents($("bibtex")); var s = getSelection(); s.removeAllRanges(); s.addRange(r); try { document.execCommand("copy"); done(); } catch (e) {} }
  });
})();
