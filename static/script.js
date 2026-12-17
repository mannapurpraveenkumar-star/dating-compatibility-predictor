// THE DATING GAME — front end. All results shown here come from the backend.
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const els = {
    form: $("upload-form"), input: $("file-input"), drop: $("dropzone"), dropEmpty: $("drop-empty"),
    strip: $("preview-strip"), fileName: $("file-name"), analyse: $("analyse-btn"), change: $("change-btn"),
    status: $("status"), error: $("error"), limits: $("limits"),
    results: $("results"), count: $("count-line"), annotatedList: $("annotated-list"),
    galleryBlock: $("gallery-block"), gallery: $("gallery"),
    matchList: $("match-list"), matchNote: $("match-note"), photosNote: $("photos-note"),
    otherPairs: $("other-pairs"), pairsEmpty: $("pairs-empty"), otherPairsLink: $("other-pairs-link"),
    peopleSimple: $("people-simple"), peoplePanel: $("people-panel"),
    consent: $("consent"), consentBlock: $("consent-block"), consentThanks: $("consent-thanks"),
    viewMain: $("view-main"), viewPairs: $("view-pairs"), viewDev: $("view-dev"), devBadge: $("dev-badge"),
    devEmpty: $("dev-empty"), devResults: $("dev-results"), devStatus: $("dev-status"),
    evaluationNote: $("evaluation-note"), evaluationReport: $("evaluation-report"), evaluationView: $("evaluation-view"), modelsNote: $("models-note"),
    viewer: $("viewer"), viewerImg: $("viewer-img"), viewerCaption: $("viewer-caption"), viewerClose: $("viewer-close"),
    weightsPanel: $("weights-panel"), weightList: $("weight-list"), recalc: $("recalc"),
    presetSimilarity: $("preset-similarity"), presetPosition: $("preset-position"),
    ratingsPanel: $("ratings-panel"), peopleTable: $("people-table"), pairsTable: $("pairs-table"), attrNote: $("attr-note"),
    ageCheck: $("age-check"), ageList: $("age-list"), findPairs: $("find-pairs"),
    dlHtml: $("download-html"), dlMd: $("download-md"), again: $("again-btn"),
    couplesFigure: $("couples-figure"), couplesImg: $("couples-img"), couplesOpen: $("couples-open"),
    focusPanel: $("focus-panel"), focusList: $("focus-list"), focusGo: $("focus-go"), focusClear: $("focus-clear"),
    targetOptions: $("target-options"), resultsTitle: $("results-title"),
    genderRule: $("gender-rule"), privacyUnless: $("privacy-unless"), restoredNote: $("restored-note"),
    limitationsList: $("limitations-list"), ageSafetyNote: $("age-safety-note"),
    sharedLoad: $("shared-load"), sharedList: $("shared-list"), sharedNote: $("shared-note"),
    devLogin: $("dev-login"), devPassword: $("dev-password"), devLoginError: $("dev-login-error"), devContent: $("dev-content"),
  };

  const ACCEPTED = ["image/jpeg", "image/png", "image/webp"];
  let maxBytes = 10 * 1024 * 1024;
  let maxPixels = 16_000_000;
  let maxPhotos = 5;
  let files = [];
  let previewUrls = [];
  let lastResult = null;
  let factors = [];          // [{key, name, group, default_weight, description}]
  let weights = null;        // {key: 0-100}; null until the factor list has loaded
  let answers = null;        // the user's "Check ages" answers, kept for recalculations
  let genderRuleDefault = true;
  let restoring = false;
  let targets = [];          // people to find matches for ("Find a match for someone"); empty = everyone
  let askedToKeep = false;
  let runId = 0;             // which analysis is current; an older one finishing late is ignored
  let inFlight = null;       // AbortController of the analysis being waited for

  // Photos changed or "Start again" while an analysis was running: stop waiting for it,
  // so its results (for photos no longer chosen) never appear.
  function cancelRun() {
    runId++;
    if (inFlight) { inFlight.abort(); inFlight = null; }
  }   // consent is sent with the first analysis only, never with recalculations

  // ---- helpers -------------------------------------------------------------
  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "class") node.className = v;
      else if (k === "style") node.setAttribute("style", v);
      else if (k === "dataset") Object.assign(node.dataset, v);
      else if (k.includes("-")) node.setAttribute(k, v);       // aria-label, aria-hidden ...
      else node[k] = v;
    }
    for (const c of children) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    return node;
  }

  function setStatus(text, busy = false) {
    for (const node of [els.status, els.devStatus]) {
      node.textContent = text;
      node.classList.toggle("busy", busy);
    }
  }

  function showError(text) {
    els.error.textContent = text;
    els.error.hidden = !text;
  }

  function formatBytes(n) {
    return n >= 1024 * 1024 ? `${(n / 1024 / 1024).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`;
  }

  const pct = (v) => (v === null || v === undefined ? "–" : String(Math.round(v * 100)));

  // ---- limits and factors from the server --------------------------------
  let health = null;
  // The free server sleeps when nobody uses it; the first visit wakes it (up to a minute).
  const wakeTimer = setTimeout(() => setStatus("Waking up the server… The free server sleeps when nobody has used it for a while. This can take up to a minute.", true), 2500);
  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => {
      clearTimeout(wakeTimer);
      if (els.status.textContent.startsWith("Waking up")) setStatus("");
      health = h;
      genderRuleDefault = h.gender_rule_default !== false;
      if (!lastResult) els.genderRule.checked = genderRuleDefault;
      renderModels();
      if (h.limits) {
        maxBytes = h.limits.max_upload_mb * 1024 * 1024;
        maxPhotos = h.limits.max_photos || maxPhotos;
        maxPixels = (h.limits.max_megapixels || 16) * 1_000_000;
        els.limits.textContent = `JPEG, PNG, WebP or iPhone (HEIC) photos, up to ${maxPhotos} at a time. Large photos are made smaller automatically.`;
      }
      if (!h.detector_ready) showError(`The face detector isn't ready: ${h.detector_error}`);
      els.consentBlock.hidden = h.consent_collection === false;
      els.privacyUnless.hidden = h.consent_collection === false;
      if (currentView() === "dev") route();       // the developer page may need its password
    })
    .catch(() => { clearTimeout(wakeTimer); setStatus(""); showError("Can't reach the server. Check that it is running, then reload this page."); });

  fetch("/api/factors")
    .then((r) => r.json())
    .then((d) => {
      factors = d.factors;
      weights = Object.fromEntries(factors.map((f) => [f.key, f.default_weight]));
      renderWeights();
    })
    .catch(() => { /* sliders stay empty; the server's defaults apply */ });

  // ---- choosing photos ----------------------------------------------------
  // Photos are ADDED to the selection (by dropping or choosing, one or many at a time),
  // up to maxPhotos. Each one can be removed on its own, or all at once.
  const sameFile = (a, b) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;

  const isHeic = (f) => /image\/hei[cf]/.test(f.type) || /\.(heic|heif)$/i.test(f.name);
  const isAccepted = (f) => ACCEPTED.includes(f.type) || isHeic(f) || (!f.type && /\.(jpe?g|png|webp)$/i.test(f.name));

  // Photos that are too big (bytes or megapixels), and iPhone HEIC photos, are redrawn
  // in the browser as a JPEG that fits the limits, so the user never has to resize them.
  async function preparePhoto(f) {
    const needsWork = isHeic(f) || f.size > maxBytes || !ACCEPTED.includes(f.type);
    let bitmap;
    try {
      bitmap = await createImageBitmap(f, { imageOrientation: "from-image" });
    } catch {
      if (isHeic(f)) throw new Error(`“${f.name}” is an iPhone HEIC photo, which this browser can't open. Please convert it to JPEG first, or upload it straight from the iPhone (the iPhone converts it automatically). To make new iPhone photos JPEG: Settings → Camera → Formats → Most Compatible`);
      if (!needsWork) return f;                      // let the server give its own, exact message
      throw new Error(`“${f.name}” couldn't be opened as an image`);
    }
    const pixels = bitmap.width * bitmap.height;
    const limit = Math.min(maxPixels * 0.9, 4096 * 4096);
    if (!needsWork && pixels <= maxPixels) { bitmap.close(); return f; }
    const s = Math.min(1, Math.sqrt(limit / pixels));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * s);
    canvas.height = Math.round(bitmap.height * s);
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    let quality = 0.92, blob;
    do {
      blob = await new Promise((ok) => canvas.toBlob(ok, "image/jpeg", quality));
      quality -= 0.1;
    } while (blob && blob.size > maxBytes && quality > 0.5);
    if (!blob || blob.size > maxBytes) throw new Error(`“${f.name}” is too large even after making it smaller`);
    const name = f.name.replace(/\.[^.]+$/, "") + ".jpg";
    return new File([blob], name, { type: "image/jpeg", lastModified: f.lastModified });
  }

  async function addFiles(list) {
    showError("");
    const problems = [];
    let added = 0, shrunk = 0;
    const incoming = Array.from(list || []);
    if (incoming.length) setStatus("Preparing photos…", true);
    for (const f of incoming) {
      if (!isAccepted(f)) { problems.push(`“${f.name}” isn't a photo (JPEG, PNG, WebP or HEIC)`); continue; }
      if (files.some((g) => g.original && sameFile(f, g.original))) continue;    // already chosen
      if (files.length >= maxPhotos) { problems.push(`only ${maxPhotos} photos can be used at once, so “${f.name}” was left out`); continue; }
      try {
        const ready = await preparePhoto(f);
        if (ready !== f) shrunk++;
        ready.original = f;
        files.push(ready);
        previewUrls.push(URL.createObjectURL(ready));
        added++;
      } catch (err) {
        problems.push(err.message);
      }
    }
    setStatus("");
    if (problems.length) showError(`Not added: ${problems.join("; ")}.`);
    if (added || !files.length) selectionChanged();
    if (shrunk) setStatus(`${shrunk === 1 ? "One photo was" : `${shrunk} photos were`} made smaller to upload faster. Ready. Press Find couples.`);
  }

  function removeFile(i) {
    URL.revokeObjectURL(previewUrls[i]);
    files.splice(i, 1);
    previewUrls.splice(i, 1);
    showError("");
    selectionChanged();
  }

  function clearFiles() {
    previewUrls.forEach((u) => URL.revokeObjectURL(u));
    files = [];
    previewUrls = [];
    selectionChanged();
  }

  // Wipe everything shown about an earlier analysis, so nothing from old photos stays on the page.
  function clearResults() {
    lastResult = null;
    try { sessionStorage.removeItem("dg-last-result"); } catch { /* nothing kept */ }
    answers = null;
    targets = [];
    els.results.hidden = true;
    for (const node of [els.annotatedList, els.matchList, els.otherPairs, els.peopleSimple, els.targetOptions,
      els.focusList, els.limitationsList]) node.replaceChildren();
    els.couplesFigure.hidden = true;
    els.couplesImg.removeAttribute("src");
    els.consentThanks.hidden = true;
    els.consent.checked = false;          // consent was for the old photos; ask again for new ones
    els.restoredNote.hidden = true;
    els.devResults.hidden = true;
    els.devEmpty.hidden = false;
    els.genderRule.checked = genderRuleDefault;
    if (factors.length) {                 // sliders back to the default weights
      weights = Object.fromEntries(factors.map((f) => [f.key, f.default_weight]));
      renderWeights();
    }
    if (currentView() !== "main" && currentView() !== "dev") location.hash = "#/";
  }

  function selectionChanged() {
    if (inFlight) cancelRun();            // an analysis of the old photos is running: drop it
    if (lastResult) clearResults();       // new or removed photos: the old results no longer apply
    answers = null;                       // age answers belong to the old set of faces
    targets = [];                         // so do the chosen people
    els.restoredNote.hidden = true;
    els.input.value = "";                 // so the same photo can be chosen again after removing it
    const n = files.length;
    const tiles = files.map((f, i) => {
      const remove = el("button", { type: "button", class: "remove", "aria-label": `Remove photo ${i + 1} (${f.name})`, title: "Remove this photo" }, "×");
      remove.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); removeFile(i); });
      return el("span", { class: "thumb-wrap" },
        el("img", { src: previewUrls[i], alt: `Photo ${i + 1}: ${f.name}`, class: "thumb" }), remove);
    });
    if (n && n < maxPhotos) tiles.push(el("span", { class: "thumb-add", "aria-hidden": "true" }, "+", el("small", {}, "Add photo")));
    els.strip.replaceChildren(...tiles);
    els.strip.hidden = !n;
    els.dropEmpty.hidden = !!n;
    els.fileName.textContent = n === 0 ? ""
      : `${n} of ${maxPhotos} photos chosen` + (n > 1 ? ": faces from all of them form one group." : ".")
        + (n < maxPhotos ? " Drop or choose more to add them." : "");
    els.fileName.hidden = !n;
    els.analyse.disabled = !n;
    els.change.hidden = !n;
    els.change.textContent = n > 1 ? "Remove all photos" : "Remove photo";
    setStatus(n ? "Ready. Press Find couples." : "");
  }

  els.input.addEventListener("change", () => addFiles(els.input.files));
  els.change.addEventListener("click", () => { startAgain(); setStatus("Cleared. Add photos to start again."); });

  ["dragenter", "dragover"].forEach((t) =>
    els.drop.addEventListener(t, (e) => { e.preventDefault(); els.drop.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((t) =>
    els.drop.addEventListener(t, (e) => { e.preventDefault(); els.drop.classList.remove("dragging"); }));
  els.drop.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    if (dt && dt.files.length) addFiles(dt.files);
    else if (dt && [...dt.types].some((t) => t === "text/uri-list" || t === "text/html"))
      showError("That looks like a picture from a website. Please save it to your computer first, then drop the file here.");
  });
  // Stop the browser opening a photo dropped just outside the zone.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  // ---- analyse ------------------------------------------------------------
  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    answers = null;
    targets = [];
    askedToKeep = els.consent.checked;
    run("Looking at everyone in the photos…");
  });

  async function run(message) {
    if (!files.length) {
      if (lastResult) showError("The photos aren't loaded any more (the page was reloaded). Please choose them again.");
      return;
    }
    showError("");
    cancelRun();
    const myRun = runId;
    for (const b of [els.analyse, els.change, els.findPairs, els.recalc, els.focusGo, els.focusClear]) b.disabled = true;
    const started = Date.now();
    const tick = () => {
      if (myRun !== runId) return;
      const secs = Math.round((Date.now() - started) / 1000);
      setStatus(`${message} ${secs} s` + (secs >= 6 ? " · this can take up to a minute for big groups or several photos." : ""), true);
    };
    tick();
    const ticker = setInterval(tick, 1000);
    const controller = new AbortController();
    inFlight = controller;
    const timeout = setTimeout(() => controller.abort(), 180_000);

    const body = new FormData();
    for (const f of files) body.append("photo", f, f.name);
    if (answers) {
      body.append("adults", answers.adults.join(","));
      body.append("children", answers.children.join(","));
    }
    if (weights) body.append("weights", JSON.stringify(weights));
    if (targets.length) body.append("targets", targets.join(","));
    if (els.genderRule) body.append("gender_rule", els.genderRule.checked ? "on" : "off");
    if (askedToKeep) body.append("consent", "yes");
    askedToKeep = false;
    try {
      const res = await fetch("/api/analyse", { method: "POST", body, signal: controller.signal });
      let data = null;
      try { data = await res.json(); } catch { /* non-JSON error page */ }
      if (myRun !== runId) return;              // the photos changed meanwhile: these results are stale
      if (!res.ok) {
        const msg = data && data.detail && (data.detail.message || data.detail);
        throw new Error(typeof msg === "string" ? msg : `The server returned an error (${res.status}).`);
      }
      lastResult = data;
      els.restoredNote.hidden = true;
      render(data);
      try { sessionStorage.setItem("dg-last-result", JSON.stringify(data)); }
      catch { /* too big or storage blocked: results just won't survive a reload */ }
      setStatus(data.measurements_reused ? "Updated." : "Analysis complete.");
    } catch (err) {
      if (myRun !== runId) return;              // cancelled because the photos changed: nothing to report
      const msg = err.name === "AbortError"
        ? "This is taking too long, so it was stopped. Try fewer or smaller photos, or try again in a minute."
        : err instanceof TypeError ? "Can't reach the server. Check your connection, then try again." : err.message;
      showError(msg);
      setStatus("");
    } finally {
      clearInterval(ticker);
      clearTimeout(timeout);
      if (inFlight === controller) inFlight = null;
      els.analyse.disabled = !files.length;
      for (const b of [els.change, els.findPairs, els.recalc, els.focusClear]) b.disabled = false;
      updateFocusButton();
    }
  }

  // ---- importance of each factor -------------------------------------------
  function renderWeights() {
    if (!weights) return;
    const groups = [["similarity", "Who they are"], ["proximity", "Where they stand (only within one photo)"]];
    els.weightList.replaceChildren(...groups.map(([group, title]) => el("fieldset", { class: "weight-group" },
      el("legend", {}, title),
      ...factors.filter((f) => f.group === group).map((f) => {
        const id = `w-${f.key}`;
        const out = el("output", { htmlFor: id, class: "w-val" }, weights[f.key]);
        const input = el("input", { type: "range", id, min: 0, max: 100, step: 5, value: weights[f.key] });
        input.addEventListener("input", () => {
          weights[f.key] = Number(input.value);
          out.textContent = input.value;
        });
        return el("div", { class: "weight-row", title: f.description },
          el("label", { htmlFor: id }, f.name), input, out);
      }))));
  }

  function preset(withPosition) {
    if (!weights) return;
    for (const f of factors) weights[f.key] = f.default_weight;
    if (withPosition) Object.assign(weights, { closeness: 20, side_by_side: 10, leaning_in: 10 });
    renderWeights();
  }
  els.presetSimilarity.addEventListener("click", () => preset(false));
  els.presetPosition.addEventListener("click", () => preset(true));
  els.recalc.addEventListener("click", () => run("Recalculating with your weights…"));

  // ---- "Check ages": the user's answers override the models ----------------
  function renderAgeCheck(r) {
    const unreadable = (age) => ["face too small to check age", "face too blurry to check age",
      "age could not be checked"].includes(age.reason);
    const cropOf = Object.fromEntries(r.crops.map((c) => [c.label, c]));
    // Only the people the app couldn't judge (and anyone the user already answered for).
    const needed = (f) => unreadable(f.features.age || {}) || (f.features.age || {}).confirmed_by_user;
    els.ageList.replaceChildren(...r.faces.filter((f) => !f.features.duplicate_of && needed(f)).map((f) => {
      const age = f.features.age || {};
      const crop = cropOf[f.label];
      const name = `age-${f.letter}`;
      const preset = age.confirmed_by_user ? (age.adult ? "adult" : "child")
        : unreadable(age) ? null : (age.adult ? "adult" : "child");
      const radio = (value, text) => {
        const input = el("input", { type: "radio", name, value });
        if (preset === value) input.checked = true;
        return el("label", { class: "age-opt" }, input, text);
      };
      const hint = age.confirmed_by_user ? "Your answer"
        : unreadable(age) ? "Too small for the app to check" : age.adult ? "App: adult" : "App: may be under 18";
      return el("li", { dataset: { label: f.label } },
        el("img", { src: crop.image, alt: `Face of ${f.label}` }),
        el("div", {}, el("strong", {}, f.label), el("div", { class: "meta" }, hint),
          el("div", { class: "age-opts", role: "radiogroup", ariaLabel: `Age group of ${f.label}` },
            radio("adult", "Adult"), radio("child", "Under 18"))));
    }));
    // Shown only when the app needs help: someone's face was too small or blurry to check.
    const needsHelp = r.prediction.needs_age_check || r.faces.some((f) => !f.features.duplicate_of && unreadable(f.features.age || {}));
    els.ageCheck.hidden = !needsHelp && !answers;
  }

  els.findPairs.addEventListener("click", () => {
    answers = { adults: [], children: [] };
    for (const li of els.ageList.children) {
      const picked = li.querySelector("input:checked");
      if (picked) answers[picked.value === "adult" ? "adults" : "children"].push(li.dataset.label);
    }
    run("Finding couples with your answers…");
  });

  // ---- score breakdown on each match card -----------------------------------
  function breakdown(rows, uninstalled = []) {
    const measured = rows.filter((b) => b.points !== null);
    const list = el("ul", { class: "breakdown", ariaLabel: "How the score was made" },
      ...measured.map((b) => el("li", {},
        el("span", { class: "bd-name" }, b.name),
        el("span", { class: "bd-bar", ariaHidden: "true" },
          el("span", { class: "bd-max", style: `width:${b.max_points}%` },
            el("span", { class: "bd-fill", style: `width:${b.max_points ? (100 * b.points) / b.max_points : 0}%` }))),
        el("span", { class: "bd-pts" }, `+${Math.round(b.points)} of ${Math.round(b.max_points)}`))));
    return el("div", {}, list);
  }

  // ---- why each pair was or wasn't chosen (shared by the list and the table) ----
  function pairStatus(r) {
    const partner = {};
    for (const x of r.prediction.pairs) { partner[x.pair[0]] = x.pair[1]; partner[x.pair[1]] = x.pair[0]; }
    const reasonOf = Object.fromEntries(r.prediction.excluded_people.map((x) => [x.label, x.reason]));
    const dupOf = Object.fromEntries(r.faces.filter((f) => f.features.duplicate_of)
      .map((f) => [f.label, f.features.duplicate_of]));
    const cutOff = r.min_match_score ?? 35;
    return (p) => {
      if (partner[p.a] === p.b) return { key: "chosen", text: "Predicted couple" };
      if (dupOf[p.a] === p.b || dupOf[p.b] === p.a) return { key: "same", text: "The same person in two photos" };
      if (dupOf[p.a] || dupOf[p.b]) {
        const rep = dupOf[p.a] ? p.a : p.b;
        return { key: "same", text: `${rep} is the same person as ${dupOf[rep]}` };
      }
      const out = [p.a, p.b].find((x) => reasonOf[x]);
      if (out) {
        const why = reasonOf[out] === "may be under 18" ? "may be under 18"
          : reasonOf[out] === "marked as under 18 by you" ? "is under 18 (your answer)"
            : reasonOf[out].startsWith("face too") ? `’s ${reasonOf[out].replace("face ", "face is ")}` : reasonOf[out];
        const known = ["may be under 18", "is under 18 (your answer)"].includes(why) || why.startsWith("’s");
        return { key: "excluded", text: why.startsWith("’s") ? `${out}${why}` : known ? `${out} ${why}` : `${out}: ${why}` };
      }
      if (p.blocked) return { key: "blocked", text: "Both look like the same gender" };
      if (p.match_score < cutOff) return { key: "low", text: "Score too low to be a match" };
      const taken = [p.a, p.b].find((x) => partner[x]);
      if (taken) return { key: "other", text: `${taken} is paired with ${partner[taken]}` };
      return { key: "other", text: "Another set of couples scores higher" };
    };
  }

  // ---- all ratings tables ------------------------------------------------------
  function table(node, header, rows) {
    node.replaceChildren(
      el("thead", {}, el("tr", {}, ...header.map((h) => el("th", { scope: "col" }, h)))),
      el("tbody", {}, ...rows));
  }

  function renderRatings(r) {
    const crops = Object.fromEntries(r.crops.map((c) => [c.label, c]));
    const hasAttr = r.faces.some((f) => f.features.attractiveness);
    const multi = r.photo_count > 1;
    table(els.peopleTable,
      ["Person", ...(multi ? ["Photo"] : []), "Age (est.)", "Apparent gender", "Attractiveness (1–5)", "Outfit", "Adult"],
      r.faces.map((f) => {
        const age = f.features.age || {};
        const g = age.gender;
        const a = f.features.attractiveness;
        const o = f.features.outfit || {};
        const adult = f.features.duplicate_of ? `Same person as ${f.features.duplicate_of}`
          : age.adult ? "Yes" : `No: ${age.reason || "unknown"}`;
        return el("tr", {},
          el("td", {}, el("span", { class: "rt-person" },
            el("img", { src: crops[f.label].image, alt: "" }), f.label)),
          ...(multi ? [el("td", {}, f.photo)] : []),
          el("td", { class: "num" }, age.years ?? "–"),
          el("td", {}, g ? `${g.apparent} (${Math.round(g.confidence * 100)}%)` : "–"),
          a ? el("td", { class: "num" }, a.score.toFixed(2) + (a.reliable ? "" : " *"))
            : el("td", { class: "muted" }, "not installed"),
          el("td", {}, o.visible ? el("span", { class: "rt-colour" },
            el("span", { class: "swatch", style: `--c:${o.hex}` }), o.name) : "not visible"),
          el("td", {}, adult + (age.confirmed_by_user ? " (your answer)" : "")));
      }));
    els.attrNote.textContent = hasAttr
      ? "Attractiveness comes from a model trained on 5,500 faces (73% East Asian, 27% white) rated by 60 volunteers. " +
        "It reflects their taste, not a fact, and is unreliable for other groups. * = face too small to rate reliably."
      : "Attractiveness ratings appear once the model is installed (see the handover document).";

    const status = pairStatus(r);
    table(els.pairsTable,
      ["Pair", "Score", ...r.factors.map((f) => `${f.name}${r.weights[f.key] ? "" : " (off)"}`), "Status"],
      sortedPairs(r, status).map((p) => {
        const st = status(p);
        return el("tr", { class: st.key === "chosen" ? "rt-chosen" : ["excluded", "same"].includes(st.key) ? "rt-muted" : "" },
          el("td", {}, `${p.a} & ${p.b}`),
          el("td", { class: "num strong" }, p.match_score),
          ...r.factors.map((f) => el("td", { class: `num${r.weights[f.key] ? "" : " off"}` }, pct(p.components[f.key]))),
          el("td", {}, st.text));
      }));
  }

  // Couples first, then pairs that could still be matched (highest score first),
  // then pairs with someone who can't be matched.
  function sortedPairs(r, status) {
    const rank = { chosen: 0, other: 1, low: 1, blocked: 1, excluded: 2, same: 2 };
    return [...r.pair_scores].sort((x, y) => rank[status(x).key] - rank[status(y).key] || y.match_score - x.match_score);
  }

  // ---- everyone's ratings, for users ---------------------------------------------
  function renderPeopleSimple(r) {
    const crops = Object.fromEntries(r.crops.map((c) => [c.label, c]));
    const multi = r.photo_count > 1;
    const byLabel = Object.fromEntries(r.faces.map((f) => [f.label, f]));
    table(els.peopleSimple,
      ["Person", ...(multi ? ["Photo"] : []), "Age", "Looks like", "Attractiveness (1–5)", "Outfit"],
      r.faces.map((f) => {
        const age = f.features.age || {};
        const g = age.gender;
        const a = f.features.attractiveness;
        const o = f.features.outfit || {};
        const same = f.features.duplicate_of;
        // Children are never rated for attractiveness on this page.
        const adult = same ? Boolean((byLabel[same].features.age || {}).adult) : Boolean(age.adult);
        let attr;
        if (!a) attr = el("td", { class: "muted" }, "not available");
        else if (!adult) {
          const reason = ((same ? byLabel[same].features.age : age) || {}).reason || "";
          const why = reason.startsWith("face too") || reason === "age could not be checked"
            ? "not rated: age not checked (see Help us check ages)"
            : reason === "marked as under 18 by you" ? "not rated: under 18" : "not rated: may be under 18";
          attr = el("td", { class: "muted" }, why);
        }
        else {
          attr = el("td", {}, el("span", { class: "attr" },
            el("span", { class: "attr-num" }, a.score.toFixed(1)),
            el("span", { class: "attr-bar", ariaHidden: "true" }, el("span", { style: `width:${((a.score - 1) / 4) * 100}%` })),
            a.reliable ? "" : el("span", { class: "attr-hint" }, "rough guess: small face")));
        }
        return el("tr", { class: same ? "rt-muted" : "" },
          el("td", {}, el("span", { class: "rt-person" }, el("img", { src: crops[f.label].image, alt: "" }),
            f.label + (same ? ` (same as ${same})` : ""))),
          ...(multi ? [el("td", {}, f.photo)] : []),
          el("td", { class: "num" }, age.years ?? "–"),
          el("td", {}, g ? (g.apparent === "male" ? "Man" : "Woman") : "–"),
          attr,
          el("td", {}, o.visible ? el("span", { class: "rt-colour" },
            el("span", { class: "swatch", style: `--c:${o.hex}` }), o.name) : "–"));
      }));
    els.peoplePanel.hidden = r.face_count === 0;
  }

  // ---- every other pair, small -----------------------------------------------
  function renderOtherPairs(r) {
    const crops = Object.fromEntries(r.crops.map((c) => [c.label, c]));
    const status = pairStatus(r);
    const focus = (r.prediction.targets || []);
    const others = sortedPairs(r, status).filter((p) => status(p).key !== "chosen"
      && (!focus.length || focus.includes(p.a) || focus.includes(p.b)));
    els.otherPairs.replaceChildren(...others.map((p) => {
      const st = status(p);
      return el("li", { class: `op op-${st.key}` },
        el("span", { class: "op-faces", ariaHidden: "true" },
          el("img", { src: crops[p.a].image, alt: "" }), el("img", { src: crops[p.b].image, alt: "" })),
        el("span", { class: "op-main" },
          el("span", { class: "op-names" }, `${p.a} & ${p.b}`),
          el("span", { class: "op-why" }, st.text)),
        el("span", { class: "op-score" },
          el("span", { class: "op-num" }, p.match_score),
          el("span", { class: "op-bar", ariaHidden: "true" }, el("span", { style: `width:${p.match_score}%` }))));
    }));
    els.pairsEmpty.hidden = others.length > 0;
    els.otherPairsLink.textContent = others.length ? `See other pairs (${others.length})` : "See other pairs";
  }

  // ---- photos: small squares; press one to see it full size --------------------
  function renderPhotos(r) {
    const p = r.prediction;
    els.couplesFigure.hidden = !r.couples_image;
    if (r.couples_image) els.couplesImg.src = r.couples_image;
    const facesIn = (i) => r.faces.filter((f) => (f.photo || 1) === i + 1).length;
    els.annotatedList.replaceChildren(...r.annotated_images.map((src, i) => {
      const caption = `${r.photo_count > 1 ? `Photo ${i + 1}` : "Your photo"} · ${facesIn(i)} ${facesIn(i) === 1 ? "face" : "faces"}`;
      const tile = el("button", { type: "button", class: "photo-tile", ariaLabel: `${caption}. Open full size` },
        el("img", { src, alt: `${caption}, with detected faces outlined${p.pairs.length ? " and predicted couples highlighted" : ""}` }));
      tile.addEventListener("click", () => openViewer(src, caption));
      return el("li", {}, tile, el("span", { class: "photo-cap" }, caption));
    }));
    const capped = r.detector && r.detector.capped_at
      ? ` Only the ${r.detector.capped_at} clearest faces were used (${r.detector.total_detected} were found).` : "";
    els.photosNote.textContent = (p.pairs.length
      ? "Couples are outlined in pink. Press a photo to see it bigger."
      : r.face_count ? "Press a photo to see it bigger."
        : "No faces found. Faces may be too small, turned away, covered or poorly lit.") + capped;
  }

  function openViewer(src, caption) {
    els.viewerImg.src = src;
    els.viewerImg.alt = caption;
    els.viewerCaption.textContent = caption;
    if (typeof els.viewer.showModal === "function") els.viewer.showModal();
    else window.open(src, "_blank");
  }
  els.couplesOpen.addEventListener("click", () => openViewer(els.couplesImg.src, "All photos together"));
  els.couplesImg.addEventListener("click", () => openViewer(els.couplesImg.src, "All photos together"));
  els.viewerClose.addEventListener("click", () => els.viewer.close());
  els.viewer.addEventListener("click", (e) => { if (e.target === els.viewer) els.viewer.close(); });

  // ---- render -------------------------------------------------------------
  function render(r) {
    const n = r.face_count;
    const p = r.prediction;
    els.count.replaceChildren();
    const people = r.people_count ?? n;
    if (n === 0) els.count.append("No faces found.");
    else {
      els.count.append(el("strong", {}, `${people} ${people === 1 ? "person" : "people"}`), " found");
      if (r.photo_count > 1) els.count.append(` in ${r.photo_count} photos`);
      if (people < n) els.count.append(" (the same person in two photos is counted once)");
      els.count.append(".");
    }

    // one card per predicted pair
    const crops = Object.fromEntries(r.crops.map((c) => [c.label, c]));
    const where = (x) => (r.photo_count > 1 ? ` · photo ${crops[x].photo}` : "");
    const cards = p.pairs.map((x, i) => {
      const [a, b] = x.pair;
      return el("article", { class: "match-card" + (i ? " secondary" : "") },
        el("p", { class: "match-rank" }, focusTitle(p, x, i)),
        el("div", { class: "match-faces" },
          el("figure", {}, el("img", { src: crops[a].image, alt: `Face of ${a}` }), el("figcaption", {}, a + where(a))),
          el("span", { class: "match-heart", ariaHidden: "true" }, "♥"),
          el("figure", {}, el("img", { src: crops[b].image, alt: `Face of ${b}` }), el("figcaption", {}, b + where(b)))),
        el("div", { class: "match-text" },
          el("p", { class: "match-names" }, `${a} & ${b}`),
          el("p", { class: "match-score" },
            el("span", { class: "score-num" }, x.match_score), el("span", { class: "score-max" }, "/100"),
            el("span", { class: "stamp" }, x.level)),
          breakdown(x.breakdown, r.faces.some((f) => f.features.attractiveness) ? [] : ["attractiveness"])));
    });
    if (!cards.length) {
      cards.push(el("article", { class: "match-card none" },
        el("div", { class: "match-text" }, el("p", { class: "match-names" }, "No couple predicted"))));
    }
    els.matchList.replaceChildren(...cards);
    els.matchNote.textContent = p.pairs.length
      ? "This is a guess for fun, not proof that anyone is a couple."
      : p.message;

    if (r.consent && r.consent.saved) {
      els.consentThanks.textContent = `Thank you for helping. Your photos were saved for training with reference ${r.consent.reference}. ` +
        "To have them deleted, send this reference to the project team.";
      els.consentThanks.hidden = false;
    }
    els.resultsTitle.textContent = (p.targets || []).length ? `Best match for ${p.targets.join(", ")}` : "Your match";
    renderTargetOptions(r);
    renderFocus(r);
    renderPhotos(r);
    renderOtherPairs(r);
    renderPeopleSimple(r);
    els.otherPairsLink.hidden = n < 2;
    els.limitationsList.replaceChildren(...(r.limitations || []).map((x) => el("li", {}, x)));
    els.weightsPanel.hidden = n < 2;      // with fewer than two people there is nothing to weigh
    els.ageSafetyNote.hidden = !p.excluded_people.some((x) => x.reason === "may be under 18");
    if (typeof r.gender_rule === "boolean") els.genderRule.checked = r.gender_rule;

    // gallery: every person's result, so nobody is left unexplained
    const status = Object.fromEntries((p.people_status || []).map((s) => [s.label, s]));
    els.gallery.replaceChildren(...r.crops.map((c) => {
      const st = status[c.label] || { status: "", detail: "" };
      return el("li", { class: `${c.in_pair ? "in-pair" : ""} st-${st.status}`, style: `--c:${c.colour}` },
        el("img", { src: c.image, alt: `Face crop of ${c.label}` }),
        el("div", { class: "who" }, el("span", { class: "swatch" }), c.label + (r.photo_count > 1 ? ` · photo ${c.photo}` : "")),
        el("div", { class: "meta" }, st.detail));
    }));
    els.galleryBlock.hidden = n === 0;

    if (r.factors && !weights) {
      factors = r.factors;
      weights = { ...r.weights };
    }
    renderWeights();
    if (n) renderRatings(r);
    els.devResults.hidden = n === 0;
    els.devEmpty.hidden = n > 0;
    renderAgeCheck(r);
    els.results.hidden = false;
    if (currentView() === "main" && !restoring) {
      els.results.focus({ preventScroll: true });
      els.results.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    }
  }

  // ---- find a match for someone --------------------------------------------------
  function focusTitle(p, x, i) {
    const t = (p.targets || []).filter((l) => x.pair.includes(l));
    if (t.length === 1) return `Best match for ${t[0]}`;
    if (t.length === 2) return `${t[0]} and ${t[1]} match each other`;
    return p.pairs.length > 1 ? `Couple ${i + 1} of ${p.pairs.length}` : "Most likely couple";
  }

  function updateFocusButton() {
    const picked = [...els.focusList.querySelectorAll("input:checked")].map((i) => i.value);
    els.focusGo.disabled = !picked.length;
    els.focusGo.textContent = picked.length === 1 ? `Find ${picked[0]}'s matches`
      : picked.length ? `Find matches for ${picked.length} people` : "Find their matches";
  }

  function renderFocus(r) {
    const crops = Object.fromEntries(r.crops.map((c) => [c.label, c]));
    const reasonOf = Object.fromEntries(r.prediction.excluded_people.map((x) => [x.label, x.reason]));
    const people = r.faces.filter((f) => !f.features.duplicate_of);
    const chosen = r.prediction.targets || [];
    els.focusList.replaceChildren(...people.map((f) => {
      const id = `focus-${f.label.replace(/\s+/g, "-")}`;
      const out = reasonOf[f.label];
      const input = el("input", { type: "checkbox", id, value: f.label });
      input.checked = chosen.includes(f.label);
      input.disabled = Boolean(out);
      input.addEventListener("change", updateFocusButton);
      return el("li", {}, input,
        el("label", { htmlFor: id }, el("img", { src: crops[f.label].image, alt: "" }), f.label,
          out ? el("span", { class: "focus-note" }, out === "may be under 18" || out.startsWith("marked")
            ? "can't be matched (may be under 18)" : "can't be matched (age not checked)") : ""));
    }));
    els.focusPanel.hidden = people.length < 3;      // with two people there's nobody to choose between
    els.focusClear.hidden = !chosen.length;
    updateFocusButton();
  }

  els.focusGo.addEventListener("click", () => {
    targets = [...els.focusList.querySelectorAll("input:checked")].map((i) => i.value);
    if (targets.length) run(`Finding the best matches for ${targets.join(", ")}…`);
  });
  els.focusClear.addEventListener("click", () => {
    targets = [];
    run("Finding everyone's matches…");
  });

  // Why a chosen person's best partner can differ from the whole-group result.
  function groupNote(t) {
    const mine = t.chosen_partner;
    if (t.excluded_reason || !mine || !t.group_partner || t.group_partner === mine) return "";
    const best = t.options.find((o) => o.partner === mine);
    const taken = best && best.group_partner && best.group_partner !== t.label
      ? ` ${mine} is paired with ${best.group_partner} there, which adds more to the group overall.` : "";
    return el("p", { class: "to-group" },
      `When everyone is matched together, ${t.label} is paired with ${t.group_partner} instead.${taken} ` +
      `Here you see ${t.label}'s own best match.`);
  }

  function renderTargetOptions(r) {
    const opts = r.prediction.target_options || [];
    const crops = Object.fromEntries(r.crops.map((c) => [c.label, c]));
    els.targetOptions.replaceChildren(...opts.map((t) => el("section", {},
      el("h4", {}, el("img", { src: crops[t.label].image, alt: "" }), `${t.label}'s best options`),
      t.excluded_reason ? el("p", { class: "to-none" }, `${t.label} can't be matched: ${t.excluded_reason}.`)
        : !t.options.length ? el("p", { class: "to-none" }, `Nobody else could be paired with ${t.label}.`)
          : el("ol", {}, ...t.options.map((o) => el("li", {},
            el("img", { src: crops[o.partner].image, alt: "" }),
            el("span", {}, o.partner, o.below_cut_off ? el("span", { class: "to-low" }, " · below the match cut-off") : "",
              el("span", { class: "to-bar", ariaHidden: "true" }, el("span", { style: `width:${o.match_score}%` }))),
            el("span", { class: "to-score" }, `${o.match_score}/100`)))),
      groupNote(t))));
    els.targetOptions.hidden = !opts.length;
  }

  // ---- pages: #/ main, #/pairs other pairs, #/developer background details ----
  function currentView() {
    const h = location.hash.replace(/^#\/?/, "");
    return h === "pairs" ? "pairs" : h === "developer" ? "dev" : "main";
  }

  function route() {
    let view = currentView();
    if (view === "pairs" && !lastResult) { location.hash = "#/"; return; }
    els.viewMain.hidden = view !== "main";
    els.viewPairs.hidden = view !== "pairs";
    els.viewDev.hidden = view !== "dev";
    els.devBadge.hidden = view !== "dev";
    if (view === "dev") {
      const locked = Boolean(health && health.developer_password) && !devPass();
      els.devLogin.hidden = !locked;
      els.devContent.hidden = locked;
      if (!locked) loadEvaluation();
    }
    const target = view === "pairs" ? els.viewPairs : view === "dev" ? els.viewDev : null;
    if (target) { window.scrollTo({ top: 0 }); target.focus({ preventScroll: true }); }
    else if (lastResult) els.results.scrollIntoView();
  }
  // Bring back the last results after a page reload (they are kept only in this browser tab).
  try {
    const saved = sessionStorage.getItem("dg-last-result");
    if (saved) {
      lastResult = JSON.parse(saved);
      restoring = true;
      render(lastResult);
      restoring = false;
      els.restoredNote.hidden = false;
    }
  } catch { lastResult = null; restoring = false; }

  window.addEventListener("hashchange", route);
  route();

  function renderModels() {
    if (!health) return;
    const yes = (v) => (v ? "installed" : "not installed");
    els.modelsNote.textContent = `Version ${health.version} · OpenCV ${health.opencv_version} · ` +
      `face finder: ${health.detector_ready ? "ready" : "not ready"} · age and gender: ${yes(health.age_model)} · ` +
      `attractiveness: ${yes(health.attractiveness_model)} · same person: ${yes(health.same_person_model)} · ` +
      `up to ${health.limits?.max_photos ?? "?"} photos · photos shared for training: ` +
      `${health.consent_collection ? `${health.consented_uploads ?? "?"} (${health.consent_storage === "github" ? "private GitHub repository" : "data/consented"})` : "collection switched off"}.`;
  }

  function devPass() {
    try { return sessionStorage.getItem("dg-dev-password") || ""; } catch { return ""; }
  }

  els.devLogin.addEventListener("submit", async (e) => {
    e.preventDefault();
    els.devLoginError.hidden = true;
    const pass = els.devPassword.value;
    const res = await fetch("/api/developer/check", { method: "POST", headers: { "X-Developer-Password": pass } })
      .catch(() => null);
    if (res && res.ok) {
      try { sessionStorage.setItem("dg-dev-password", pass); } catch { /* asked again next time */ }
      els.devPassword.value = "";
      route();
    } else {
      els.devLoginError.textContent = res ? "That password isn't right." : "Can't reach the server.";
      els.devLoginError.hidden = false;
    }
  });

  // ---- developer page: photos people agreed to share -------------------------
  // Fetched with the developer password; images are loaded as blobs because an
  // <img> tag can't send the password header.
  const sharedUrls = [];
  async function devFetch(url) {
    const res = await fetch(url, { headers: { "X-Developer-Password": devPass() } });
    if (!res.ok) {
      let msg = `The server returned an error (${res.status}).`;
      try { msg = (await res.json()).detail.message || msg; } catch { /* keep default */ }
      throw new Error(msg);
    }
    return res;
  }

  els.sharedLoad.addEventListener("click", async () => {
    els.sharedLoad.disabled = true;
    els.sharedNote.textContent = "Loading…";
    sharedUrls.splice(0).forEach((u) => URL.revokeObjectURL(u));
    try {
      const d = await (await devFetch("/api/developer/shared")).json();
      const where = d.storage === "github" ? "your private GitHub repository" : "data/consented on this computer";
      els.sharedNote.textContent = d.uploads.length
        ? `${d.uploads.length} shared upload${d.uploads.length > 1 ? "s" : ""}, newest first, kept in ${where}. They show real people: don't share them.`
        : `No shared photos yet (kept in ${where}).` + (d.collection ? "" : " Collection is switched off (CONSENT_COLLECTION=0).");
      els.sharedList.replaceChildren(...d.uploads.map((u) => {
        const photos = el("div", { class: "sh-photos" });
        for (const name of u.photos) {
          const btn = el("button", { type: "button", "aria-label": `Open ${name} of ${u.reference}` });
          photos.append(btn);
          devFetch(`/api/developer/shared/${u.reference}/${name}`).then((r) => r.blob()).then((b) => {
            const url = URL.createObjectURL(b);
            sharedUrls.push(url);
            btn.append(el("img", { src: url, alt: `${u.reference} ${name}` }));
            btn.addEventListener("click", () => openViewer(url, `${u.reference} · ${name}`));
          }).catch(() => btn.append("not found"));
        }
        const couples = u.couples.length ? u.couples.map((c) => `${c.pair.join(" & ")} (${c.score})`).join(", ") : "none";
        return el("li", {},
          el("div", { class: "sh-head" },
            el("span", { class: "sh-ref" }, u.reference),
            el("span", { class: "sh-meta" }, `${(u.saved_at || "").replace("T", " ").replace("+00:00", " UTC")} · ${u.people} people · couples: ${couples}`)),
          photos);
      }));
    } catch (err) {
      els.sharedNote.textContent = err.message;
    } finally {
      els.sharedLoad.disabled = false;
      els.sharedLoad.textContent = "Refresh";
    }
  });

  function loadEvaluation() {
    fetch("/api/evaluation", { headers: { "X-Developer-Password": devPass() } })
      .then((r) => r.json())
      .then((d) => {
        els.evaluationReport.hidden = true;
        els.evaluationView.hidden = true;
        if (d.available && d.results) {
          els.evaluationNote.textContent = `From scripts/evaluate_attractiveness.py, last run ${d.results.generated}.`;
          renderEvaluation(d.results);
          els.evaluationView.hidden = false;
        } else if (d.available) {
          els.evaluationNote.textContent = `Last run ${d.updated}. Run the evaluation again to see these results laid out as tables.`;
          els.evaluationReport.textContent = d.report_markdown;
          els.evaluationReport.hidden = false;
        } else {
          els.evaluationNote.textContent = "Not run yet. Download the SCUT-FBP5500 dataset, then run: " + d.how_to_run;
        }
      })
      .catch(() => { els.evaluationNote.textContent = "Couldn't load the evaluation."; });
  }

  // ---- evaluation results, laid out for reading -------------------------------
  function renderEvaluation(res) {
    const o = res.overall;
    const f3 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(3));
    const f2 = (v) => (v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(2));
    const p1 = (v) => `${(v * 100).toFixed(1)}%`;
    const tile = (value, name, help) => el("div", { class: "eval-tile" },
      el("span", { class: "eval-num" }, value), el("span", { class: "eval-name" }, name), el("span", { class: "eval-help" }, help));
    const word = (v) => (v < 0.5 ? "poor" : v < 0.75 ? "moderate" : v < 0.9 ? "good" : "excellent");

    const parts = [
      el("p", { class: "eval-lead" },
        `The model’s score for each of ${res.faces_rated.toLocaleString()} test faces was compared with the average rating `,
        "given by the dataset’s 60 raters. The question is how closely it reproduces ", el("b", {}, "their"), " ratings."),
      el("h4", {}, "How close the model is to the raters’ average"),
      el("div", { class: "eval-tiles" },
        tile(f3(o.mae), "Mean absolute error", "Average distance on the 1–5 scale. Lower is better."),
        tile(f3(o.pearson), "Pearson correlation", "Do its scores rise and fall with people’s? 1 = perfectly."),
        tile(f3(o.spearman), "Spearman correlation", "Does it rank faces in the same order? 1 = perfectly."),
        tile(f3(o.quadratic_kappa), "Quadratic weighted kappa", "Agreement on whole levels 1–5, beyond chance."),
        tile(p1(o.within_one_accuracy), "Within one level", "Share of faces no more than one level off."),
        tile(p1(o.exact_accuracy), "Exact level", "Share of faces on exactly the right level.")),
      el("h4", {}, "Results for each group"),
      el("div", { class: "table-scroll" }, (() => {
        const t = el("table", { class: "rt eval-table" });
        table(t, ["Group", "Faces", "MAE", "RMSE", "Pearson", "Spearman", "QWK", "Within one", "Exact", "Macro F1"],
          [{ group: "All faces", ...o }, ...res.by_group].map((g, i) => el("tr", { class: i === 0 ? "eval-all" : "" },
            el("td", {}, g.group), el("td", { class: "num" }, g.n.toLocaleString()),
            el("td", { class: "num" }, f3(g.mae)), el("td", { class: "num" }, f3(g.rmse)),
            el("td", { class: "num" }, f3(g.pearson)), el("td", { class: "num" }, f3(g.spearman)),
            el("td", { class: "num" }, f3(g.quadratic_kappa)), el("td", { class: "num" }, p1(g.within_one_accuracy)),
            el("td", { class: "num" }, p1(g.exact_accuracy)), el("td", { class: "num" }, f3(g.macro_f1)))));
        return t;
      })()),
      el("p", { class: "eval-help" }, "Differences between groups show where the model is less reliable."),
      el("h4", {}, "Confusion matrix: raters’ level (rows) against the model’s level (columns)"),
      (() => {
        const t = el("table", { class: "cm" });
        const levels = res.levels;
        const head = el("tr", {}, el("th", {}, ""), ...levels.map((l) => el("th", { scope: "col" }, `Model ${l}`)));
        const rows = o.confusion_matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return el("tr", {}, el("th", { scope: "row" }, `Raters ${levels[i]}`),
            ...row.map((v, j) => {
              const a = 0.08 + 0.8 * v / total;
              return el("td", { class: `${i === j ? "diag" : ""}${a > 0.5 ? " strong" : ""}`, style: `--a:${a.toFixed(2)}` }, v);
            }));
        });
        t.append(el("thead", {}, head), el("tbody", {}, ...rows));
        return el("div", { class: "table-scroll cm-wrap" }, t);
      })(),
      el("p", { class: "eval-help" }, "The outlined diagonal is where the model and the raters agree. Darker = more faces."),
    ];
    if (res.rater_agreement) {
      const a = res.rater_agreement;
      parts.push(
        el("h4", {}, `How much the ${a.raters} raters agree with each other`),
        el("div", { class: "eval-tiles" },
          tile(f2(a.icc_2_1), `One rater vs another · ${word(a.icc_2_1)}`, "ICC(2,1): how well one person’s ratings match another’s."),
          tile(f2(a.icc_2_k), `Average of all raters · ${word(a.icc_2_k)}`, "ICC(2,k): how reliable the average rating is. This is what the model learned."),
          tile(f2(a.alpha), "Krippendorff’s alpha", "Agreement on the ordered levels, allowing for chance.")),
        el("p", { class: "eval-lead" }, a.icc_2_1 < 0.75 && a.icc_2_k >= 0.9
          ? "Individual people disagree a lot about attractiveness, but their average is very stable. The model reproduces that average; it can’t match every individual’s taste."
          : "Compare these with the model’s results above."));
    }
    parts.push(el("p", { class: "eval-help" },
      `A face was detected in ${res.faces_detected.toLocaleString()} of ${res.faces_total.toLocaleString()} images; for the rest the whole picture was used.` +
      (res.skipped ? ` ${res.skipped} faces could not be rated.` : "")));
    els.evaluationView.replaceChildren(...parts);
  }

  // ---- downloads ----------------------------------------------------------
  function download(text, type, ext) {
    const stamp = (lastResult.generated_at || "").replace(/[:T]/g, "-").slice(0, 16);
    const a = el("a", { href: URL.createObjectURL(new Blob([text], { type })), download: `dating-game-report-${stamp}.${ext}` });
    document.body.append(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  els.dlHtml.addEventListener("click", () => lastResult && download(lastResult.report_html, "text/html", "html"));
  els.dlMd.addEventListener("click", () => lastResult && download(lastResult.report_markdown, "text/markdown", "md"));

  // ---- start again --------------------------------------------------------
  // "Start again": back to an empty page, as if it had just been opened.
  function startAgain() {
    cancelRun();
    if (location.hash && location.hash !== "#/") location.hash = "#/";
    clearResults();
    els.form.reset();
    clearFiles();
    els.consent.checked = false;
    askedToKeep = false;
    showError("");
    setStatus("");
    window.scrollTo({ top: 0, behavior: "smooth" });
    els.input.focus({ preventScroll: true });
  }
  els.again.addEventListener("click", startAgain);
})();
