/* imagagen UI: controls, thumbnails, WS events, toolbar wiring, and the
   Phase 4 configuration layer (model configs, LoRAs, presets).
   Canvas rendering/input live in canvas.js, tool state in tools.js.
   Generic UI primitives ($, el, makeCombobox, openDialog, ...) live in
   ui-elements.js, which is loaded before this file. */
"use strict";

const state = {
  generating: false,
  job: null,
  thumbs: [], // {job, index, url, seed}
  currentThumb: -1,
  entries: [], // model configurations from /api/models (incl. family)
  samplers: [],
  schedulers: [],
  loras: [], // lora names from /api/loras
  // family -> LoRA names from /api/loras (by_family), null until loaded:
  // tells a foreign-family LoRA (padlock) from one whose file is missing
  // entirely (❌) -- see loraRow's applyFamilyLock
  lorasByFamily: null,
  loraSettings: {}, // name -> settings .json next to the .safetensors ({"preferred weight", ...})
  presets: [], // preset names
  styles: [], // styles from /api/styles ({name, prompt, negative_prompt, optgroup, temporary})
  segModels: [], // segmentation models from /api/segmentation/models
  segModel: null, // last-used model file name (the dialog's dropdown)
  segClasses: [], // last-used person-mask class selection ([] = default)
  segThreshold: 0.25, // confidence cut (0..1) of the segmenter dialog
  segFeather: 0, // mask edge feather radius (canvas px) of that dialog
  // last-used Upscale dialog settings (persisted in ui-state; the dialog
  // reads them on open, a successful upscale writes them back): upscaler
  // id, scale factor, max side length (0 = no limit), the model
  // tile size/overlap (see imagagen/upscalers.py for the semantics) and
  // the sizing mode ("scale" | "size" + its target width/height)
  upscale: { upscaler: "Lanczos", scale: 4, maxSide: 0, tile: 192,
             tileOverlap: 8, mode: "scale", targetW: 0, targetH: 0 },
  // last-used Resize dialog settings (persisted in ui-state; width/height
  // default to the current canvas size on first open)
  resize: { width: 0, height: 0, scaling: "cover", color: "#ffffff",
            autoColor: false, offset: 0 },
  // last-used Adjust dialog settings (persisted in ui-state; the dialog
  // reads them on open, a successful adjust writes them back). Neutral
  // defaults: 1/1/1 and temperature 0 (see imagagen/adjust.py for the
  // semantics of each knob)
  adjust: { brightness: 1, contrast: 1, saturation: 1, temperature: 0 },
  // the preset currently matching the form: {name, keys} where keys are its
  // enabled control keys. While set, the preset stays selected; a user edit of
  // any covered field clears it (clearActivePreset).
  activePreset: null,
  // normalized outpaint source placement in the target ("inpaint not
  // masked" only): 0 = flush left/top, 1 = flush right/bottom, 0.5 =
  // centered. The canvas overlay's drag handles edit it (canvas.js);
  // persisted in ui-state, written to the PNG metadata (non-default),
  // restored on PNG import
  outpaintPlacement: { x: 0.5, y: 0.5 },
  // the thumbnail checked as "reference image" (canvas entity id; exactly
  // one at a time — checking a new one clears the previous). The
  // generation describes that image with the VLM and injects the caption
  // into the prompt; the caption preview rides in the checkbox tooltip.
  referenceImageId: null,
  referenceCaption: null, // preview text for the checked reference (null = fetching/none)
  // enabled caption sections for the checked reference (null = all;
  // see renderPromptTags for the tag row under the negative prompt)
  referenceSections: null,
  // activation-text tags the tag row switched OFF (the comma-separated
  // "optional activation text" of the selected LoRAs, split into tags;
  // everything not listed here is ON, so [] = all tags apply)
  disabledActivationTags: [],
};

// The status line is a fixed overlay in the bottom-right corner of the
// window; it fades out this long after the most recent message (each new
// message restarts the timer, so a running action stays visible).
const STATUS_FADE_MS = 5000;
let statusFadeTimer = null;

function setStatus(text, isError = false) {
  const el = $("status-line");
  // Message style: status texts start with a capital letter and one that
  // reports an action still running ends on an ellipsis ("Loading …"). The
  // ellipsis is up to the sender; the capital is normalised here because
  // plenty of texts arrive from the server (WS status/phase/error events,
  // API error messages) where we cannot fix the wording at the source.
  const t = text ? String(text) : "";
  el.textContent = t ? t[0].toUpperCase() + t.slice(1) : "";
  el.classList.toggle("error", isError);
  // Overlay visibility: show the message immediately, fade it away 5 s after
  // the last one (an empty message hides the overlay right away).
  if (statusFadeTimer) {
    clearTimeout(statusFadeTimer);
    statusFadeTimer = null;
  }
  el.classList.remove("fade");
  if (t) statusFadeTimer = setTimeout(() => el.classList.add("fade"), STATUS_FADE_MS);
}

// POST-only API helper. Every call is a POST; body-less endpoints simply
// ignore the empty {} JSON body that is always sent.
async function api(path, body = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw await apiError(res, path);
  return res.json();
}

// surface the server's error message (e.g. "mask is empty") instead of
// a bare status code when one was sent
async function apiError(res, path) {
  let msg = `${path}: ${res.status}`;
  try {
    const j = await res.json();
    if (j && j.error) msg = j.error;
    else if (j && Array.isArray(j.detail)) {
      // FastAPI validation errors: ["loc", "msg"] pairs
      msg = j.detail.map((d) => `${(d.loc || []).join(".")}: ${d.msg}`).join("; ");
    } else if (j && j.detail) msg = String(j.detail);
  } catch (e) { /* non-JSON error body */ }
  return new Error(msg);
}

// ---------------- prompt token counter ----------------
// Live CLIP token count for the prompt field, shown in the caption row. The
// count comes from the server (same BPE vocabulary the SDXL backend uses), so
// it matches what actually gets encoded. Debounced; responses are sequenced so
// a slow early request can never overwrite a newer one.
let tokenTimer = null;
let tokenSeq = 0;
async function updatePromptTokens() {
  const seq = ++tokenSeq;
  const out = $("prompt-tokens");
  let r;
  try {
    // styles and LoRA activation texts are applied server-side (exactly
    // as generation does), so the count reflects the full prompt the
    // model will actually see
    r = await api("/api/prompt-tokens", {
      prompt: $("prompt").value,
      styles: getStyles(),
      loras: getLoras().filter((x) => x[2]).map(([n, w]) => [n, w]),
      disabled_activation_tags: state.disabledActivationTags,
    });
  } catch (e) {
    return;
  }
  if (seq !== tokenSeq) return; // a newer request superseded this one
  if (r.tokens == null) { out.textContent = ""; out.classList.remove("over"); return; }
  out.textContent = String(r.tokens);
  out.classList.toggle("over", r.windows > 1); // >75 tokens -> split across windows
}
function schedulePromptTokens() {
  clearTimeout(tokenTimer);
  tokenTimer = setTimeout(updatePromptTokens, 200);
  // the prefetch trigger rides along: every change that can alter the
  // final prompt (input, styles, PNG import, ...) re-checks it
  scheduleTextPrefetch();
}
// Prompt-change prefetch (imagagen.ini prefetch-text-encoder): tell the
// server the current form so it can park the warm transformer and warm the
// text encoder already when the (final) prompt would miss its encoding
// cache. Best-effort; the server gates/dispatches everything.
let prefetchTimer = null;
async function postTextPrefetch() {
  try {
    await api("/api/prefetch-text-encoder", {
      model_id: $("model").value || null,
      prompt: $("prompt").value,
      negative_prompt: $("negative").value,
      styles: getStyles(),
      loras: getLoras().filter((x) => x[2]).map(([n, w]) => [n, w]),
      disabled_activation_tags: state.disabledActivationTags,
    });
  } catch (e) { /* prefetch is fire-and-forget */ }
}
function scheduleTextPrefetch() {
  clearTimeout(prefetchTimer);
  prefetchTimer = setTimeout(postTextPrefetch, 400);
}
// selected styles feed the (server-side applied) prompt, so any change to the
// style list must refresh the counter as well as the persisted UI state
function onStylesChanged() {
  scheduleSaveUiState();
  schedulePromptTokens();
}

const opt = (value, text) => {
  const o = el("option", { value }, text);
  return o;
};

// ---------------- 0-3 star ratings ----------------
// Checkpoints (rated in the "Model configuration" dialog, stored per
// checkpoint in user/checkpoint-ratings.json) and LoRAs (rated in the
// "Edit LoRA" dialog, stored in the settings .json next to the
// .safetensors) get a personal rating that is only a display aid: the
// dropdowns show it as stars, it never affects generation or the metadata.
const RATING_OPTIONS = [
  [0, "-"], [1, "Negative (\u2605)"], [2, "Neutral (\u2605\u2605)"],
  [3, "Positive (\u2605\u2605\u2605)"],
];
// the suffix a rated entry carries in dropdown texts ("" when unrated)
const starText = (n) => (n > 0 ? " (" + "\u2605".repeat(n) + ")" : "");
const ratingOf = (sel) => parseInt(sel.value, 10) || 0;
// A native <select> cannot colour a substring, so its whole label carries the
// rating colour; the combobox list colours only its star span (see
// makeCombobox's `stars` option field).
function ratingSelect(cls, value) {
  const r = Math.max(0, Math.min(3, value | 0));
  const s = el("select", { class: `${cls} rating-${r}` });
  RATING_OPTIONS.forEach(([v, t]) => s.append(opt(String(v), t)));
  s.value = String(r);
  s.onchange = () => { s.className = `${cls} rating-${ratingOf(s)}`; };
  return s;
}

// ---------------- LoRA list rows (form + dialogs) ----------------
// withToggle = the main form's on/off button (disabled LoRAs are kept in
// the list but not applied, and round-trip through the PNG metadata and
// ui-state); config/preset dialogs pass false (their LoRAs are always on)
function loraRow(name, weight, onChange, enabled = true, withToggle = true) {
  const root = el("span", { class: "lora-name" });
  // options as a function so the dropdown always shows the *current*
  // family's LoRAs (state.loras changes on model switch); a row's selected
  // name is kept in the list even if it's no longer in state.loras (its text
  // then falls back to the raw value)
  makeCombobox(root, () => pathGroupOptions(
    state.loras.concat(name && !state.loras.includes(name) ? [name] : [])
      .map((n) => ({
        value: n, text: n,
        title: state.loraSettings[n]?.description || undefined,
        // the LoRA's rating as stars (0 = unrated = no suffix at all)
        stars: state.loraSettings[n]?.rating || 0,
      }))
  ), { initial: name || "" });
  const wt = el("input", {
    class: "lora-weight", type: "number", min: "-10", max: "10", step: "0.05",
  });
  wt.value = weight;
  const tog = withToggle ? el("button", {
    type: "button", class: "mini icon lora-toggle", title: "toggle on/off (off = not applied)",
  }, "◐") : null;
  const rm = el("button", { type: "button", class: "mini icon lora-rm", title: "remove" }, "−");
  const row = el("div", { class: "lora-row" }, root, wt, tog, rm);
  const setInput = root.querySelector(".combo-input");
  // Family lock: a main-form row whose LoRA is not in the selected model
  // family's list (state.loras) is force-disabled and its toggle locked
  // (padlock, disabled) -- an SDXL LoRA cannot be enabled while a Flux
  // model is selected and vice versa. The forced disable is remembered
  // (dataset.familyOff) so switching back to a matching model re-enables
  // the row; rows the USER disabled stay disabled (but unlock again).
  // A name that is not in ANY family's list (state.lorasByFamily) is not
  // foreign, it simply cannot be FOUND (imported metadata whose LoRA path
  // no longer exists here): the toggle shows ❌ and the DROPDOWN stays
  // enabled so the user can point the row at an existing file.
  const applyFamilyLock = () => {
    if (!tog) return;
    const notInFamily = !!root.value && !state.loras.includes(root.value);
    const missing = notInFamily && !!state.lorasByFamily &&
      !Object.values(state.lorasByFamily).some((ns) => ns.includes(root.value));
    if (missing) {
      if (!row.classList.contains("off")) {
        row.dataset.familyOff = "1";
        setEnabled(false);
      }
      tog.disabled = true;
      tog.textContent = "\u274c";
      tog.title =
        "this LoRA file could not be found " +
        "(kept in the list, not applied; select a different file in the dropdown, or remove the row)";
      // unlike the family lock, the dropdown stays openable for a fix-up
      setInput.disabled = false;
    } else if (notInFamily) {
      if (!row.classList.contains("off")) {
        row.dataset.familyOff = "1";
        setEnabled(false);
      }
      tog.disabled = true;
      tog.textContent = "\ud83d\udd12";
      tog.title =
        "this LoRA is not available for the selected model " +
        "(kept in the list, not applied; switch back to its model to enable it)";
    } else {
      tog.disabled = false;
      tog.textContent = "\u25d0";
      if (row.dataset.familyOff) {
        delete row.dataset.familyOff;
        setEnabled(true);
      }
      tog.title = row.classList.contains("off")
        ? "enable this LoRA"
        : "disable this LoRA (kept in the list, not applied)";
    }
  };
  row.applyFamilyLock = applyFamilyLock;
  const setEnabled = (on) => {
    row.classList.toggle("off", !on);
    // disabled UI state for the dropdown: dimmed (CSS) and not openable
    setInput.disabled = !on;
    applyFamilyLock(); // keeps the toggle label/state/title consistent
  };
  if (tog)
    tog.onclick = () => {
      setEnabled(row.classList.contains("off"));
      onChange && onChange();
    };
  rm.onclick = () => { row.remove(); onChange && onChange(); };
  root.onchange = () => {
    // selecting a LoRA defaults the weight to its preferred weight
    // (the settings .json stored next to the .safetensors)
    const s = state.loraSettings[root.value];
    if (s && typeof s["preferred weight"] === "number")
      wt.value = s["preferred weight"];
    applyFamilyLock(); // a name from another family locks the row
    onChange && onChange();
  };
  wt.oninput = () => onChange && onChange();
  setEnabled(enabled);
  return row;
}
function loraAddButton(listEl, onChange, withToggle = true) {
  const add = el("button", { type: "button", class: "mini", title: "add a LoRA" }, "+ LoRA");
  add.onclick = () => {
    const row = loraRow("", 0.8, onChange, true, withToggle);
    listEl.append(row);
    row.querySelector(".lora-name").open();
    onChange && onChange();
  };
  return add;
}
// [name, weight, enabled] per row (rows without a toggle are always on)
function readLoraList(listEl) {
  return [...listEl.querySelectorAll(".lora-row")].map((r) => [
    r.querySelector(".lora-name").value,
    parseFloat(r.querySelector(".lora-weight").value) || 0,
    !r.classList.contains("off"),
  ]);
}
// the main form's LoRA list. Edits clear an active preset that covers LoRAs
// (applyPreset sets these rows programmatically, so it doesn't fire this).
function mainLoraChange() {
  onUserFieldChange("loras");
  scheduleSaveUiState();
  // a LoRA's activation text is part of the model prompt
  schedulePromptTokens();
  // ... and its tags are the toggle buttons under the negative prompt
  renderPromptTags();
}
// items: [name, weight] or [name, weight, enabled]
function renderMainLoras(items) {
  const c = $("loras");
  c.innerHTML = "";
  (items || []).forEach(([n, w, en]) =>
    c.append(loraRow(n, w, mainLoraChange, en !== false)));
  // the LoRA set just changed, so the activation-tag universe did too
  renderPromptTags();
}
// [name, weight, enabled] per row
const getLoras = () => readLoraList($("loras")).filter((x) => x[0]);

// ---------------- style list rows (styles.csv) ----------------
// One dropdown per selected style (grouped by optgroup, everything sorted
// alphabetically) + a "-" button, mirroring the LoRA rows. "Session" styles
// are server-side temporaries (imported from image metadata, not in the CSV).
// one {value, text, group?} option per style, grouped/sorted as the old
// <select> was ("" group = top level, first; named optgroups alphabetically).
// `selected` (a style imported from image metadata but not in styles.csv) is
// appended as a temporary entry so it stays selectable.
function styleOptions(selected) {
  const groups = new Map(); // optgroup ("" = top level) -> [names]
  for (const s of state.styles) {
    const g = s.optgroup || "";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(s.name);
  }
  const out = [];
  for (const [g, names] of [...groups.entries()].sort((a, b) =>
    nameOrder(a[0], b[0])
  )) {
    names.sort(nameOrder);
    names.forEach((n) => out.push({ value: n, text: n, group: g || undefined }));
  }
  if (selected && !state.styles.some((s) => s.name === selected)) {
    out.push({ value: selected, text: `${selected} (temporary)` });
  }
  return out;
}

// like loraRow: the main form gets an on/off toggle button (withToggle);
// disabled styles are kept in the list but not applied, and round-trip
// through the PNG metadata (Styles JSON enabled flag) and ui-state
function styleRow(name, onChange, enabled = true, withToggle = true) {
  const root = el("span", { class: "style-name" });
  makeCombobox(root, styleOptions(name), { initial: name || "" });
  const tog = withToggle ? el("button", {
    type: "button", class: "mini icon style-toggle", title: "toggle on/off (off = not applied)",
  }, "◐") : null;
  const rm = el("button", { type: "button", class: "mini icon style-rm", title: "remove" }, "\u2212");
  const row = el("div", { class: "style-row" }, root, tog, rm);
  const setInput = root.querySelector(".combo-input");
  const setEnabled = (on) => {
    row.classList.toggle("off", !on);
    // disabled UI state for the dropdown: dimmed (CSS) and not openable
    setInput.disabled = !on;
    if (tog)
      tog.title = on
        ? "disable this style (kept in the list, not applied)"
        : "enable this style";
  };
  if (tog)
    tog.onclick = () => {
      setEnabled(row.classList.contains("off"));
      onChange && onChange();
    };
  rm.onclick = () => { row.remove(); onChange && onChange(); };
  root.onchange = () => onChange && onChange();
  setEnabled(enabled);
  return row;
}

// items: a style name, or [name, enabled]
function renderMainStyles(items) {
  const c = $("styles");
  c.innerHTML = "";
  (items || []).forEach((x) => c.append(styleRow(
    Array.isArray(x) ? x[0] : x, onStylesChanged,
    !Array.isArray(x) || x[1] !== false)));
}
// enabled style names only (what the server applies)
const getStyles = () => getAllStyles()
  .filter(([n, e]) => e).map(([n]) => n);
// [name, enabled] per row
const getAllStyles = () => [...$("styles").querySelectorAll(".style-row")]
  .map((r) => [r.querySelector(".style-name").value,
               !r.classList.contains("off")])
  .filter(([n]) => n);

async function loadStyles() {
  const r = await (await fetch("/api/styles")).json();
  state.styles = r.styles || [];
  // re-render existing rows against the fresh list, keeping the selection
  // (on/off state included)
  renderMainStyles(getAllStyles());
  schedulePromptTokens(); // a selected style's contents may have changed
}

// clone prefill: "<name> copy" (then "copy 2", "copy 3", ...) so saving the
// clone cannot silently overwrite the source style. Styles are identified by
// name alone (the optgroup only groups them in the UI), so every name counts.
function uniqueStyleName(base) {
  const names = new Set(state.styles.map((s) => s.name.toLowerCase()));
  if (!names.has(base.toLowerCase())) return base;
  for (let i = 2; ; i++) {
    const cand = `${base} ${i}`;
    if (!names.has(cand.toLowerCase())) return cand;
  }
}

// isClone: the fields come from `existing` but the dialog creates a NEW style
// (no old_name, so the source is kept and the name is made unique)
function openStyleDialog(existing, onClose = null, isClone = false) {
  const s = existing || {};
  const nameIn = el("input", { type: "text", maxlength: "120" });
  nameIn.value = isClone ? uniqueStyleName(`${s.name} copy`) : (s.name || "");
  const groupIn = el("input", { type: "text", maxlength: "80" });
  groupIn.value = s.optgroup || "";
  const promptIn = el("textarea", { class: "style-prompt", rows: "4" });
  promptIn.value = s.prompt || "";
  const negIn = el("textarea", { class: "style-prompt", rows: "3" });
  negIn.value = s.negative_prompt || "";
  const box = el("div", { class: "style-dialog" },
    el("label", {}, "Name", nameIn),
    el("label", { title: "optgroup: groups styles in the UI dropdown (\"Session\" is reserved for imported temporary styles)" }, "Group", groupIn),
    el("label", { title: "{prompt} is replaced with the prompt so far at generation time; without it the text is appended to the prompt" }, "Prompt", promptIn),
    el("label", {}, "Negative prompt", negIn));
  openDialog(existing && !isClone ? "Edit style" : "New style", box, async () => {
    const name = nameIn.value.trim();
    if (!name) { dialogError("name is required"); return false; }
    const body = {
      name,
      optgroup: groupIn.value.trim(),
      prompt: promptIn.value,
      negative_prompt: negIn.value,
    };
    // editing an existing style: the server removes the old row when the name
    // changed, so a rename edits the style instead of adding another one
    // (editing a "Session" temporary copies it to styles.csv under its name);
    // a clone omits old_name so the source stays
    if (existing && !isClone) body.old_name = existing.name;
    try {
      await api("/api/styles", body);
      // the sidebar rows still hold the old name: point them at the new one
      // before the list is re-rendered, so the selection survives the rename
      if (existing && !isClone && name !== existing.name) {
        $("styles").querySelectorAll(".style-row .style-name").forEach((c) => {
          if (c.value === existing.name) c.value = name;
        });
      }
      await loadStyles();
      scheduleSaveUiState(0);
    } catch (e) {
      dialogError(e.message);
      return false;
    }
  }, "Save", onClose);
}

// Row order for the management lists (styles, presets): ungrouped items
// first (no header), then one header per group (alphabetical) with the
// items sorted by name inside it - the same convention the style/preset
// dropdowns use. `items` = [{name, group}] (already filtered); returns
// [{header}] and [{item}] entries in display order.
function groupManageRows(items) {
  const byName = (a, b) => nameOrder(a.name, b.name);
  const out = [];
  items.filter((p) => !p.group).sort(byName).forEach((p) => out.push({ item: p }));
  const groups = [...new Set(items.map((p) => p.group).filter(Boolean))]
    .sort(nameOrder);
  for (const g of groups) {
    out.push({ header: g });
    items.filter((p) => p.group === g).sort(byName)
      .forEach((p) => out.push({ item: p }));
  }
  return out;
}

let styleManageFilter = ""; // survives dialog round-trips (edit/new returns here)
function openStyleManage() {
  const list = el("div", { class: "preset-manage" });
  const newBtn = el("button", { class: "mini", type: "button" }, "+ New style");
  let filter = styleManageFilter;
  const render = () => {
    list.querySelectorAll(".preset-manage-row, .preset-manage-group, .muted").forEach((r) => r.remove());
    // the filter matches name OR group, so typing a group keeps its rows
    // (and thus its header) visible
    const shown = state.styles.filter((s) =>
      !filter || (s.name + " " + (s.optgroup || "")).toLowerCase().includes(filter));
    if (!state.styles.length) list.append(el("div", { class: "muted" }, "no styles yet"));
    else if (!shown.length) list.append(el("div", { class: "muted" }, "no matches"));
    for (const row of groupManageRows(
      shown.map((s) => ({ name: s.name, group: s.optgroup || null, s })))) {
      if (row.header) { list.append(el("div", { class: "preset-manage-group" }, row.header)); continue; }
      const s = row.item.s;
      const nameEl = el("span", { class: "preset-manage-name" },
        s.name + (s.temporary ? " (temporary)" : ""));
      const edit = el("button", { class: "mini icon", type: "button", title: s.temporary ? "copy to styles.csv" : "edit" }, "✎");
      const clone = el("button", { class: "mini icon", type: "button", title: "clone" }, "⧉");
      const del = el("button", { class: "mini icon", type: "button", title: s.temporary ? "drop (temporary styles are not in styles.csv)" : "delete" }, "✗");
      // +/- manage the main form's style selection list (adding a style that
      // is already listed, or removing one that is not, has no effect)
      const sep = el("span", { class: "manage-sep" });
      const addSel = el("button", { class: "mini icon", type: "button", title: "add to the style list (main form)" }, "+");
      const rmSel = el("button", { class: "mini icon", type: "button", title: "remove from the style list (main form)" }, "\u2212");
      addSel.onclick = () => {
        if (getAllStyles().some(([n]) => n === s.name)) return;
        $("styles").append(styleRow(s.name, onStylesChanged));
        onStylesChanged();
      };
      rmSel.onclick = () => {
        let removed = false;
        $("styles").querySelectorAll(".style-row").forEach((r) => {
          if (r.querySelector(".style-name").value === s.name) { r.remove(); removed = true; }
        });
        if (removed) onStylesChanged();
      };
      // saving/cancelling returns to this management list
      edit.onclick = () => { closeDialog(); openStyleDialog(s, openStyleManage); };
      // clone: same fields, new (unique) name, source kept
      clone.onclick = () => { closeDialog(); openStyleDialog(s, openStyleManage, true); };
      del.onclick = async () => {
        if (!confirm(`Delete style "${s.name}"?`)) return;
        try {
          if (s.temporary) {
            // temporaries are in-memory only: drop the row, keep everything else
            renderMainStyles(getStyles().filter((n) => n !== s.name));
          } else {
            await api("/api/styles/delete", { name: s.name });
            await loadStyles();
          }
          scheduleSaveUiState(0);
          schedulePromptTokens();
        } catch (e) { setStatus(e.message, true); return; }
        render();
      };
      list.append(el("div", { class: "preset-manage-row" }, nameEl, edit, clone, del, sep, addSel, rmSel));
    }
  };
  render();
  newBtn.onclick = () => { closeDialog(); openStyleDialog(null, openStyleManage); };
  // the new-style button stays below the list (outside the scrollable area)
  openDialog("Style configuration", el("div", { class: "preset-manage-wrap" }, list, newBtn), null, "Close",
    null, (q) => { filter = styleManageFilter = q; render(); }, styleManageFilter);
}

// ---------------- LoRA settings (the .json next to each .safetensors) --------
// Informational per-LoRA settings (Forge-compatible files); the UI uses only
// "preferred weight" so far (the weight default on LoRA selection).
function openLoraDialog(name, onClose = null) {
  const s = state.loraSettings[name] || {};
  const nameIn = el("input", { type: "text" });
  nameIn.value = name;
  nameIn.readOnly = true;
  const descIn = el("textarea", {
    class: "style-prompt", rows: "4",
    placeholder: "Shown in LoRA tooltip",
  });
  descIn.value = s.description || "";
  const wtIn = el("input", { type: "number", min: "-10", max: "10", step: "0.05" });
  wtIn.value = s["preferred weight"] ?? 0.8;
  // the LoRA's 0-3 rating (stored in this settings .json)
  const ratingIn = ratingSelect("lora-rating", s.rating);
  const actIn = el("textarea", {
    class: "style-prompt", rows: "3",
    placeholder: "Will be appended to prompt, or use {prompt} to place prompt in text.",
  });
  actIn.value = s["activation text"] || "";
  const optIn = el("textarea", {
    class: "style-prompt", rows: "3",
    placeholder: "Comma separated: every tag gets its own on/off button under "
      + "the negative prompt. Will be appended to prompt, or use {prompt} to "
      + "place prompt in text.",
  });
  optIn.value = s["optional activation text"] || "";
  const negIn = el("textarea", {
    class: "style-prompt", rows: "3",
    placeholder: "Will be appended to negative prompt, or use {prompt} to place negative prompt in text.",
  });
  negIn.value = s["negative text"] || "";
  const notesIn = el("textarea", { class: "style-prompt", rows: "3" });
  notesIn.value = s.notes || "";
  const box = el("div", { class: "style-dialog" },
    el("label", {}, "Name", nameIn),
    el("label", {}, "Description", descIn),
    el("label", {}, "Preferred weight", wtIn),
    el("label", { title: "your rating of this LoRA: shown as stars in the LoRA dropdowns" },
       "Rating", ratingIn),
    el("label", {}, "Activation text", actIn),
    el("label", { title: "comma-separated tags: each tag gets an on/off button in the row under the negative prompt" },
       "Optional LoRA activation text", optIn),
    el("label", {}, "Negative text", negIn),
    el("label", {}, "Notes", notesIn));
  openDialog("Edit LoRA", box, async () => {
    const body = {
      name,
      description: descIn.value,
      preferred_weight: parseFloat(wtIn.value) || 0,
      activation_text: actIn.value,
      optional_activation_text: optIn.value,
      negative_text: negIn.value,
      notes: notesIn.value,
      rating: ratingOf(ratingIn),
    };
    try {
      const r = await api("/api/loras/settings", body);
      state.loraSettings[name] = r.settings;
      // the stars live in the dropdown list and in the field's tooltip: the
      // list is rebuilt from state.loraSettings when it opens, but the closed
      // field's tooltip has to be re-read for the rows showing this LoRA
      document.querySelectorAll(".lora-name").forEach((c) => {
        if (c.value === name) c.refresh();
      });
      // the optional activation text is what the tag row shows: a new text
      // means new tags (and a different prompt, hence the token counter)
      renderPromptTags();
      schedulePromptTokens();
      scheduleSaveUiState();
    } catch (e) {
      dialogError(e.message);
      return false;
    }
  }, "Save", onClose);
}

let loraManageFilter = ""; // survives dialog round-trips (edit returns here)
function openLoraManage() {
  const list = el("div", { class: "preset-manage" });
  let filter = loraManageFilter;
  const render = () => {
    list.querySelectorAll(".preset-manage-row, .muted").forEach((r) => r.remove());
    const shown = state.loras.filter((n) => !filter || n.toLowerCase().includes(filter));
    if (!state.loras.length) list.append(el("div", { class: "muted" }, "no LoRAs yet"));
    else if (!shown.length) list.append(el("div", { class: "muted" }, "no matches"));
    // order == the LoRA dropdowns' (pathGroupOptions: bare names first, then
    // one directory after another, case-insensitive) -- the raw /api/loras
    // order is a file sort and would read differently
    for (const o of pathGroupOptions(
      shown.map((n) => ({ value: n, text: n }))
    )) {
      const n = o.value;
      const nameEl = el("span", { class: "preset-manage-name" }, n);
      // the LoRA's rating as coloured stars (same classes as the dropdown
      // items, so list and dropdowns read identically)
      const r = state.loraSettings[n]?.rating || 0;
      if (r) nameEl.append(el("span", { class: `combo-stars rating-${r}` }, starText(r)));
      const edit = el("button", { class: "mini icon", type: "button", title: "edit" }, "✎");
      edit.onclick = () => { closeDialog(); openLoraDialog(n, openLoraManage); };
      // +/- manage the main form's LoRA list (adding a LoRA that is already
      // listed, or removing one that is not, has no effect)
      const sep = el("span", { class: "manage-sep" });
      const addSel = el("button", { class: "mini icon", type: "button", title: "add to the LoRA list (main form)" }, "+");
      const rmSel = el("button", { class: "mini icon", type: "button", title: "remove from the LoRA list (main form)" }, "\u2212");
      addSel.onclick = () => {
        if (getLoras().some(([x]) => x === n)) return;
        // selecting a LoRA defaults the weight to its preferred weight
        const w = state.loraSettings[n]?.["preferred weight"] ?? 0.8;
        $("loras").append(loraRow(n, w, mainLoraChange));
        mainLoraChange();
      };
      rmSel.onclick = () => {
        let removed = false;
        $("loras").querySelectorAll(".lora-row").forEach((r) => {
          if (r.querySelector(".lora-name").value === n) { r.remove(); removed = true; }
        });
        if (removed) mainLoraChange();
      };
      list.append(el("div", { class: "preset-manage-row" }, nameEl, edit, sep, addSel, rmSel));
    }
  };
  render();
  openDialog("LoRA configuration", el("div", { class: "preset-manage-wrap" }, list), null, "Close",
    null, (q) => { filter = loraManageFilter = q; render(); }, loraManageFilter);
}

// ---------------- thumbnails ----------------
// The entity currently displayed on the canvas (null = empty canvas), kept
// in sync at every point the displayed entity changes (boot, thumbnail
// select, upload/crop, the canvas_set auto-set). canvas.js's markDirty uses
// it to refresh the matching thumbnail from the local view (the client owns
// the pixels until they are synced).
let currentEntityId = null;

// Re-point the current entity's thumbnail at the local pixels: strokes
// commit client-side, so the server-served thumbnail/preview URLs (never
// reloaded, and memory-cached by the browser once decoded) would keep
// showing the pre-edit image. The hover preview reads t.url too, so it
// inherits the swap. Blob URLs are revoked as soon as they are superseded.
let thumbSnapshotSeq = 0; // toBlob callbacks may race: only the last lands
function refreshCurrentThumbPixels() {
  if (!view.has || !currentEntityId) return;
  const t = state.thumbs.find((x) => x.image_id === currentEntityId);
  if (!t) return;
  const id = currentEntityId;
  const seq = ++thumbSnapshotSeq;
  view.base.toBlob((b) => {
    // a newer edit already queued its snapshot, or the canvas moved on
    if (!b || seq !== thumbSnapshotSeq || currentEntityId !== id) return;
    const prev = t.url;
    const url = URL.createObjectURL(b);
    t.url = url;
    const i = state.thumbs.indexOf(t);
    const img = i >= 0 ? $("thumbs").querySelectorAll(".thumb-item img")[i] : null;
    if (img) img.src = url;
    // the hover preview shows THIS thumbnail: swap its image IN PLACE --
    // never through thumbPreviewShow, which would re-OPEN the overlay: a
    // canvas edit means the mouse is on the canvas, and the opaque overlay
    // would then hide the live stroke preview and the brush-ring cursor
    if (thumbPreviewUrl === prev) {
      $("thumb-preview-img").src = url;
      thumbPreviewUrl = url;
    }
    if (prev.startsWith("blob:")) URL.revokeObjectURL(prev);
  }, "image/png");
}

// put a thumbnail's image onto the canvas. Results come from the job;
// the source image (green border, canvas snapshot at submit time --
// inpaint always, generate when the canvas was non-empty) is not a job
// result, so its PNG is fetched and re-uploaded.
// Both kinds of thumbnail (results and the green-bordered source snapshot)
// are live canvas image entities now, so selecting one is always a select
// by id; the response carries the four undo/redo flags.
// forceSync FIRST: pending local edits must land on the entity we switch
// away from, or they are lost (and its thumbnail would show the stale
// server copy).
async function restoreThumb(t) {
  await forceSync();
  await api("/api/canvas/select", { id: t.image_id });
  currentEntityId = t.image_id;
}

// hover preview: the thumbnail's full image laid over the canvas box. A
// purely visual overlay -- it never touches the view (zoom/pan), the mask,
// or the undo stacks. The container is positioned by JS onto the <canvas>
// element's on-screen rect so it fits it exactly (same border/background),
// and it lays the image out in one of two ways:
//  - scale-to-fit: the whole image scaled into the box with the SAME padding
//    the zoom-to-fit button gives the canvas image (viewFit's 0.98 factor),
//    centred, never cropped. Used while SHIFT is held, and whenever the
//    thumbnail's dimensions differ from the image on the canvas.
//  - match-the-canvas: when the thumbnail has the SAME dimensions as the
//    canvas image and SHIFT is NOT held, the image is placed at the canvas
//    view's exact zoom and pan (the box crops it), so hovering compares the
//    two images in the identical viewport -- same area, same zoom.
let thumbPreviewHideTimer = null;
let thumbPreviewUrl = null; // url currently shown (guards the async probe)
let thumbPreviewSize = null; // [w,h] intrinsic size of that image, null = unknown

// (re-)apply the layout of the visible preview; also called from viewRedraw
// (zoom/pan changes) and on SHIFT key changes, so it tracks the canvas view
function thumbPreviewLayout() {
  const pv = $("thumb-preview");
  if (pv.hidden) return;
  const img = $("thumb-preview-img");
  const match =
    !shiftDown &&
    !!thumbPreviewSize &&
    thumbPreviewSize[0] === view.w &&
    thumbPreviewSize[1] === view.h;
  if (match) {
    // the exact canvas viewport: same zoom, same pan, cropped by the box
    img.classList.add("match");
    img.style.left = `${view.ox}px`;
    img.style.top = `${view.oy}px`;
    img.style.width = `${view.w * view.scale}px`;
    img.style.height = `${view.h * view.scale}px`;
    img.style.imageRendering = view.scale >= 4 ? "pixelated" : "auto";
  } else {
    img.classList.remove("match");
    img.style.left = img.style.top = img.style.width = img.style.height = "";
    img.style.imageRendering = "";
  }
}

function thumbPreviewShow(url) {
  if (!view.has) return; // no canvas to overlay on
  clearTimeout(thumbPreviewHideTimer);
  const pv = $("thumb-preview");
  const img = $("thumb-preview-img");
  img.src = url;
  thumbPreviewUrl = url;
  // the layout depends on the image's intrinsic size (usually cached: the
  // strip thumbnail is the same URL), probe it when it is not
  thumbPreviewSize =
    img.complete && img.naturalWidth ? [img.naturalWidth, img.naturalHeight] : null;
  const holder = $("canvas-holder").getBoundingClientRect();
  const c = cv().getBoundingClientRect();
  pv.style.left = `${c.left - holder.left}px`;
  pv.style.top = `${c.top - holder.top}px`;
  pv.style.width = `${c.width}px`;
  pv.style.height = `${c.height}px`;
  pv.hidden = false;
  thumbPreviewLayout();
  if (!thumbPreviewSize) {
    const probe = new Image();
    probe.onload = () => {
      if (thumbPreviewUrl !== url) return; // preview moved on to another thumb
      thumbPreviewSize = [probe.naturalWidth, probe.naturalHeight];
      thumbPreviewLayout();
    };
    probe.src = url;
  }
  void pv.offsetWidth; // flush styles so the fade-in runs from opacity 0
  pv.classList.add("on");
}
function thumbPreviewHide() {
  const pv = $("thumb-preview");
  pv.classList.remove("on");
  clearTimeout(thumbPreviewHideTimer);
  // let the 0.25s fade-out finish, then drop the element
  thumbPreviewHideTimer = setTimeout(() => (pv.hidden = true), 250);
}

// SHIFT held/unheld switches the preview between match-the-canvas and
// scale-to-fit live, while the mouse stays on the thumbnail
for (const ev of ["keydown", "keyup"])
  document.addEventListener(ev, (e) => {
    if (e.key === "Shift") thumbPreviewLayout();
  });

// the pin checkbox of a thumbnail: checked thumbnails (and, server-side,
// their canvas entities) survive new generations until unchecked.
// Unchecking NEVER removes the thumbnail — unpinned entries are dropped at
// the START of the next generation (generate()), which is also when the
// server evicts their entities
function pinToggle(t) {
  return el("input", {
    type: "checkbox",
    class: "thumb-pin",
    title: "Pin thumbnail",
    "aria-label": "Pin thumbnail",
    onchange: async () => {
      const on = !t.pinned;
      try {
        if (on) {
          await api("/api/canvas/pin", { id: t.image_id, pin: true });
          t.pinned = true;
        } else {
          // the entity pin only goes away when no other thumbnail shows the
          // same image (e.g. a crop that reused an existing thumbnail)
          const stillShown = state.thumbs.some(
            (o) => o !== t && o.image_id === t.image_id);
          if (!stillShown)
            await api("/api/canvas/pin", { id: t.image_id, pin: false });
          t.pinned = false;
          // A reference has to survive until submit time, so an unpinned
          // thumbnail cannot stay the reference image
          if (state.referenceImageId === t.image_id) {
            state.referenceImageId = null;
            state.referenceCaption = null;
            state.referenceSections = null;
            renderPromptTags(); // the tag row goes with the reference
          }
        }
      } catch (e) {
        setStatus(e.message, true);
        renderThumbs(); // re-sync the checkbox with t.pinned
        return;
      }
      renderThumbs();
    },
  });
}

// Mirror of imagagen.reference.parse_caption_sections (keep in sync):
// blank-line paragraphs, "**Title:**" headings, unlabeled leading
// paragraphs -> Overview, trailing ones -> Summary, deduped titles.
function parseCaptionSections(caption) {
  const paras = (caption || "").split(/\n\n+/)
    .map((s) => s.trim()).filter(Boolean);
  const raw = [];
  const BOLD = /^\*\*(.+?):\*\*\s*([\s\S]*)$/;
  // plain-text heading variant (mirror of the Python parser): title-case
  // words (at most three) + colon, so ordinary sentences never match
  const PLAIN = /^(?!\*\*)([A-Z][A-Za-z]*(?: [A-Z][A-Za-z]*){0,2}):\s*([\s\S]*)$/;
  for (const p of paras) {
    const m = p.match(BOLD) || p.match(PLAIN);
    if (m) raw.push({ title: m[1].trim(), paras: m[2].trim() ? [m[2].trim()] : [] });
    else if (raw.length) raw[raw.length - 1].paras.push(p);
    else raw.push({ title: null, paras: [p] });
  }
  // trailing unlabeled paragraphs after the LAST heading are the
  // summary (mirror of the Python parser: the last section keeps its
  // first paragraph, the rest becomes Summary)
  if (raw.length && raw[raw.length - 1].title !== null
      && raw[raw.length - 1].paras.length > 1) {
    const last = raw[raw.length - 1];
    raw.push({ title: null, paras: last.paras.slice(1) });
    last.paras = last.paras.slice(0, 1);
  }
  const out = [];
  const seen = {};
  raw.forEach((sec, i) => {
    let title = sec.title ?? (i === 0 ? "Overview" : "Summary");
    const n = (seen[title] || 0) + 1;
    seen[title] = n;
    if (n > 1) title = `${title} (${n})`;
    const text = sec.paras.join("\n\n").trim();
    if (text) out.push({ title, text });
  });
  return out;
}

// The tag row under the negative prompt: one toggle per section of the
// checked reference's caption preview, then (behind a separator) one per
// "optional activation text" tag of the selected LoRAs. Caption sections are
// enabled by default (state.referenceSections null = all), activation tags
// likewise (state.disabledActivationTags = the switched-off ones). The row
// is hidden when neither group has anything to offer. While the caption
// preview is still pending, an animated "Processing..." placeholder spins
// (the dots cycle every 500 ms).
let refDotsTimer = null;
function renderPromptTags() {
  const root = $("ref-sections");
  root.textContent = "";
  if (refDotsTimer) { clearInterval(refDotsTimer); refDotsTimer = null; }
  let count = 0;
  let pending = false;
  if (state.referenceImageId && state.referenceCaption === null) {
    pending = true;
    const dots = el("span", {}, ".");
    root.appendChild(el("span", { class: "ref-processing" },
                        "Processing", dots));
    refDotsTimer = setInterval(() => {
      dots.textContent = ".".repeat(dots.textContent.length % 3 + 1);
    }, 500);
  } else {
    const secs = state.referenceImageId && state.referenceCaption
      ? parseCaptionSections(state.referenceCaption) : [];
    // fallback: a caption the parser found no sections in gets a single
    // "Reference" tag toggling the whole description (enabled = null =
    // all sections; off = [] = apply nothing)
    const tags = secs.length === 1
      ? [{ title: "Reference", text: secs[0].text }] : secs;
    const enabled = (t) => !Array.isArray(state.referenceSections)
      || state.referenceSections.includes(t);
    for (const s of tags) {
      root.appendChild(el("button", {
        type: "button",
        class: `ref-tag mini${enabled(s.title) ? " active" : ""}`,
        title: `include the "${s.title}" caption section in the prompt`,
        onclick: () => {
          const titles = tags.map((x) => x.title);
          const next = new Set(titles.filter(enabled));
          if (next.has(s.title)) next.delete(s.title);
          else next.add(s.title);
          const everythingOn = titles.every((t) => next.has(t));
          state.referenceSections = everythingOn ? null
            : titles.filter((t) => next.has(t));
          renderPromptTags();
        },
      }, s.title));
      count++;
    }
  }
  // LoRA activation tags: they ride in the same row, split off from the
  // caption tags by a separator, and are green instead of blue.
  const all = getActivationTags();
  if (all.length > 0) {
    if (count > 0) root.appendChild(el("span", { class: "tag-sep" }));
    const on = (t) => !state.disabledActivationTags.includes(t);
    for (const t of all) {
      root.appendChild(el("button", {
        type: "button",
        class: `lora-tag mini${on(t) ? " active" : ""}`,
        title: `include the "${t}" optional activation tag of the selected `
          + "LoRAs in the prompt",
        onclick: () => {
          const off = new Set(state.disabledActivationTags);
          if (off.has(t)) off.delete(t);
          else off.add(t);
          // tags no current LoRA contributes drop out of the disabled list
          // (they would only linger as inert entries, but keeping the list
          // tight also re-enables a re-added LoRA's tags)
          state.disabledActivationTags = all.filter((x) => off.has(x));
          renderPromptTags();
          // the tag is part of the prompt the model sees (token counter,
          // encoding cache prefetch) and of the persisted UI state
          schedulePromptTokens();
          scheduleSaveUiState();
        },
      }, t));
      count++;
    }
  }
  root.classList.toggle("hidden", count === 0 && !pending);
}

// Mirror of imagagen.lora_settings.split_tags (keep in sync): a LoRA's
// comma-separated "optional activation text" -> its individual tags.
function splitTags(text) {
  return (text || "").split(",").map((s) => s.trim()).filter(Boolean);
}

// The tag universe of the current form: every "optional activation text"
// tag of the ENABLED sidebar LoRA rows, in row order, deduped. A row
// toggled off (or family-locked) contributes nothing, exactly like its tags
// are not applied. A LoRA's plain "activation text" is NOT part of the row:
// it always goes into the prompt. (The selected model CONFIGURATION's LoRAs
// are not shown as rows either, so their tags always apply.)
function getActivationTags() {
  const out = [];
  for (const [name, , enabled] of getLoras()) {
    if (!enabled) continue;
    for (const t of splitTags(
      state.loraSettings[name]?.["optional activation text"]))
      if (!out.includes(t)) out.push(t);
  }
  return out;
}

// Fetch the caption preview for the checked reference (shared by the
// checkbox handler and the ui-state restore path).
async function fetchReferencePreview() {
  const id = state.referenceImageId;
  if (!id) return;
  try {
    const r = await api("/api/reference/caption", { image_id: id });
    if (state.referenceImageId === id) {
      state.referenceCaption = r.caption;
      renderThumbs();
      renderPromptTags();
    }
  } catch (e) {
    if (state.referenceImageId === id) {
      // empty (not null) marks the preview as finished-failed so the
      // tag row stops spinning instead of showing the placeholder
      state.referenceCaption = "";
      renderPromptTags();
      setStatus(`Reference caption preview failed: ${e.message}`, true);
    }
  }
}

function renderThumbs() {
  const strip = $("thumbs");
  // an empty strip stays visible as a dropzone (see wireThumbsDrop), styled
  // by the .empty class; `hidden` would display:none it away from drops
  strip.hidden = false;
  strip.classList.toggle("empty", state.thumbs.length === 0);
  strip.innerHTML = "";
  state.thumbs.forEach((t, i) => {
    const item = el("div", { class: "thumb-item" });
    const image = document.createElement("img");
    // The title names the image's dimensions too, but those are only known
    // once the file has been decoded, so it is (re)built on load.
    const setTitle = () => {
      const dims = image.naturalWidth
        ? ` ${image.naturalWidth}\u00d7${image.naturalHeight}` : "";
      image.title = t.source
        ? `source image${dims}${typeof t.seed === "number" ? ` (seed ${t.seed})` : ""} (click to restore)`
        : t.crop
          ? `crop${dims} (click to restore)`
          : t.upscale
            ? `upscaled image${dims} (click to restore)`
            : t.adjust
              ? `adjusted image${dims} (click to restore)`
              : t.upload
                ? `uploaded image${dims} (click to restore)`
                : `#${i} seed ${t.seed}${dims}`;
    };
    image.onload = setTitle;
    setTitle(); // dimensions unknown yet: seed-only title until the decode lands
    image.src = t.url;
    if (t.source) image.classList.add("source");
    if (i === state.currentThumb) image.classList.add("selected");
    image.onmouseenter = () => thumbPreviewShow(t.url);
    image.onmouseleave = () => thumbPreviewHide();
    image.onclick = async () => {
      try {
        await restoreThumb(t);
      } catch (e) {
        setStatus(e.message, true);
        return;
      }
      state.currentThumb = i;
      renderThumbs();
      viewRefresh();
    };
    const pin = pinToggle(t);
    pin.checked = !!t.pinned;
    // the checkbox overlaps the image's corner: keep the hover preview
    // stable across it
    pin.onmouseenter = () => thumbPreviewShow(t.url);
    pin.onmouseleave = () => thumbPreviewHide();
    // "reference image": describe this thumbnail into the prompt of the
    // next generation. Single reference: checking one clears the others
    // (the re-render below resets every sibling checkbox).
    const ref = el("input", {
      type: "checkbox",
      class: "thumb-ref",
      "aria-label": "Reference image",
      onchange: async () => {
        if (!ref.checked) {
          state.referenceImageId = null;
          state.referenceCaption = null;
          state.referenceSections = null;
          renderPromptTags();
          renderThumbs();
          return;
        }
        state.referenceImageId = t.image_id;
        state.referenceCaption = null;
        state.referenceSections = null; // new reference: all sections on
        renderPromptTags();
        if (!t.pinned) {
          // unpinned thumbnails are dropped at submit: a reference must
          // survive, so auto-pin it (same API as the pin checkbox)
          try {
            await api("/api/canvas/pin", { id: t.image_id, pin: true });
            t.pinned = true;
          } catch (e) {
            setStatus(e.message, true);
            state.referenceImageId = null;
            renderThumbs(); // re-sync both checkboxes with the server state
            return;
          }
        }
        renderThumbs();
        // caption preview: show what the generation will inject
        await fetchReferencePreview();
      },
    });
    ref.checked = state.referenceImageId === t.image_id;
    ref.title = ref.checked && state.referenceCaption
      ? `Reference image — will inject: “${state.referenceCaption}”`
      : "Reference image: describe this image into the prompt of the next generation";
    ref.onmouseenter = () => thumbPreviewShow(t.url);
    ref.onmouseleave = () => thumbPreviewHide();
    item.append(image, pin, ref);
    strip.appendChild(item);
  });
}

// page load: rebuild the strip from the server's jobs. The strip normally
// accumulates from WS 'source_image'/'image' events, which are lost across
// a reload. The server only retains in-flight jobs plus the last finished
// one (older jobs are dropped on submit), so only those are restorable.
function restoreQueueThumbs(q) {
  const pinned = new Set(q && q.pinned);  // user pins outlive their jobs
  for (const j of [...((q && q.jobs) || [])].reverse()) {  // newest job first
    if (j.source) state.thumbs.push({ source: true, url: j.source.url,
                                      image_id: j.source.image_id,
                                      seed: j.source.seed, // null: no seed in its metadata
                                      pinned: pinned.has(j.source.image_id) });
    for (const r of j.results) {
      state.thumbs.push({ job: j.id, index: r.index, url: r.url, seed: r.seed,
                          image_id: r.image_id,
                          pinned: pinned.has(r.image_id) });
    }
  }
  // pinned images whose job was dropped before the reload: still live canvas
  // entities, shown at the end of the strip (oldest material last)
  const shown = new Set(state.thumbs.map((t) => t.image_id));
  for (const id of pinned) {
    if (shown.has(id)) continue;
    state.thumbs.push({ image_id: id,
                        url: `/api/canvas/image.png?id=${encodeURIComponent(id)}`,
                        pinned: true });
  }
  // highlight the entity currently on the canvas, if it is a thumbnail
  if (q && q.current) {
    currentEntityId = q.current;
    const i = state.thumbs.findIndex((t) => t.image_id === q.current);
    if (i >= 0) state.currentThumb = i;
  }
  if (state.thumbs.length) renderThumbs();
}

// ---------------- crop tool (drag a rectangle) ----------------
// A crop turns the displayed image into a NEW canvas entity: the pre-crop
// image stays (pinned server-side) as a restorable thumbnail and the crop
// becomes a new, immediately selected thumbnail — unlike image generation,
// which only auto-selects on an empty canvas. The rect sent is already the
// clamped image/selection intersection (canvas.js clamps it to the bounds);
// the server re-clamps defensively.
function addCropThumbs(r) {
  // the not-yet-cropped image becomes a thumbnail, unless it already is one
  // (e.g. a generation result currently on the canvas)
  if (!state.thumbs.some((t) => t.image_id === r.prev_image_id)) {
    state.thumbs.push({ image_id: r.prev_image_id, url: r.prev_url, crop: true });
  }
  // the crop is a new thumbnail and, unlike generation, immediately selected
  state.thumbs.push({ image_id: r.crop_image_id, url: r.crop_url, crop: true });
  state.currentThumb = state.thumbs.length - 1;
  currentEntityId = r.crop_image_id;
  renderThumbs();
}

async function doCrop(x, y, w, h) {
  try {
    await forceSync(); // the server reads the canvas (pre-crop entity)
    const r = await api("/api/canvas/crop", { x, y, width: w, height: h });
    addCropThumbs(r);
    await viewRefresh();
  } catch (e) {
    setStatus(`Crop failed: ${e.message}`, true);
    viewRedraw();
  }
}

// ---------------- upscale (toolbar dialog, forge Extras semantics) ----------------
// The current canvas image is upscaled into a NEW entity server-side
// (POST /api/upscale runs synchronously, WS phase/progress events drive
// the bar); the pre-upscale image stays as a restorable thumbnail and the
// result is selected immediately -- exactly the crop flow.
function addUpscaleThumbs(r) {
  // the not-yet-upscaled image becomes a thumbnail, unless it already is
  // one (e.g. a generation result currently on the canvas)
  if (!state.thumbs.some((t) => t.image_id === r.prev_image_id)) {
    state.thumbs.push({ image_id: r.prev_image_id, url: r.prev_url,
                        upscale: true });
  }
  state.thumbs.push({ image_id: r.upscale_image_id, url: r.upscale_url,
                      upscale: true });
  state.currentThumb = state.thumbs.length - 1;
  currentEntityId = r.upscale_image_id;
  renderThumbs();
}

// mirrors imagagen/upscalers.py dest_size (forge's rule): optional
// max-side clamp (limit_size_by_one_dimention on w*scale, h*scale) then
// int(w*scale)//8*8 -- so the dialog shows the size the server will make
function upscalePreviewDims(w, h, scale, maxSide) {
  if (maxSide > 0 && Math.max(w, h) * scale > maxSide) {
    const fw = w * scale, fh = h * scale;
    let tw, th;
    if (fh > fw && fh > maxSide) {
      tw = Math.floor((maxSide * fw) / fh); th = maxSide;
    } else if (fw > maxSide) {
      th = Math.floor((maxSide * fh) / fw); tw = maxSide;
    }
    scale = Math.max(tw / w, th / h);
  }
  return [Math.floor((w * scale) / 8) * 8, Math.floor((h * scale) / 8) * 8];
}

async function openUpscaleDialog() {
  let upscalers;
  try {
    const res = await fetch("/api/upscalers");
    if (!res.ok) throw new Error(String(res.status));
    upscalers = (await res.json()).upscalers;
  } catch (e) {
    setStatus(`Upscaler list failed: ${e.message}`, true);
    return;
  }
  const u = state.upscale;
  // a model that vanished (or the first open) falls back to the first built-in
  if (!upscalers.some((x) => x.id === u.upscaler)) u.upscaler = upscalers[0].id;

  const comboRoot = el("span", { class: "ups-upscaler" });
  makeCombobox(comboRoot, pathGroupOptions(
    upscalers.map((x) => ({ value: x.id, text: x.name }))),
    { initial: u.upscaler });
  const scale = el("input", { class: "ups-scale", type: "range",
    min: "1", max: "8", step: "0.25",
    title: "upscaling factor: the model runs until the image reaches that size (max 3 passes), a final Lanczos fit adjusts it exactly -- a 4x model at scale 2 overshoots and shrinks back" });
  scale.value = String(u.scale);
  const scaleVal = el("b", {}, String(u.scale));
  const maxSide = el("input", { class: "ups-maxside", type: "number",
    min: "0", max: "16384", step: "8",
    title: "if an output side would end up larger than this, the output is shrunk to fit (0 = no limit)" });
  maxSide.value = String(u.maxSide);
  const dimsOut = el("b", { class: "ups-dims" }, "");
  // target-size mode: the image is scaled to COVER this box (touch
  // outside) and the overhang is cropped from the center, so the result is
  // exactly Width x Height (see upscalers.cover_size)
  const tgtW = el("input", { class: "ups-tw", type: "number",
    min: "8", max: "16384", step: "1",
    title: "target width: the image is scaled up to cover the target box, the overhang is cropped from the center" });
  const tgtH = el("input", { class: "ups-th", type: "number",
    min: "8", max: "16384", step: "1",
    title: "target height: the image is scaled up to cover the target box, the overhang is cropped from the center" });
  const sizeDimsOut = el("b", { class: "ups-size-dims" }, "");
  const tile = el("input", { class: "ups-tile", type: "number",
    min: "0", max: "512", step: "16",
    title: "model tile size in source-image px (0 = untiled; lower it if the GPU runs out of memory)" });
  tile.value = String(u.tile);
  const overlap = el("input", { class: "ups-overlap", type: "number",
    min: "0", max: "48", step: "1",
    title: "tile overlap in px, feathered to hide seams (low values = visible seams)" });
  overlap.value = String(u.tileOverlap);

  const updateDims = () => {
    if (!view.has) { dimsOut.textContent = ""; return; }
    const s = parseFloat(scale.value);
    const ms = parseInt(maxSide.value || "0", 10);
    const [dw, dh] = upscalePreviewDims(view.w, view.h,
      Number.isFinite(s) ? s : 1, Number.isFinite(ms) && ms > 0 ? ms : 0);
    dimsOut.textContent = `${dw}\u00d7${dh}`;
  };
  comboRoot.addEventListener("change", () => {
    // forge's set_scale_by_when_changing_upscaler: "4x"/"x4"/"2X" in the
    // upscaler name pre-sets the scale factor
    const m = /(\d)[xX]|[xX](\d)/.exec(comboRoot.value || "");
    if (m) {
      scale.value = m[1] || m[2];
      scaleVal.textContent = scale.value;
    }
    updateDims();
  });
  scale.addEventListener("input", () => {
    scaleVal.textContent = scale.value;
    updateDims();
  });
  maxSide.addEventListener("input", updateDims);
  updateDims();

  // a target that was never filled in (first open) starts at the scale
  // mode's current output size, so switching modes keeps the size
  if (!u.targetW || !u.targetH) {
    const [dw, dh] = view.has
      ? upscalePreviewDims(view.w, view.h, u.scale, u.maxSide) : [0, 0];
    u.targetW = dw; u.targetH = dh;
  }
  tgtW.value = String(u.targetW);
  tgtH.value = String(u.targetH);

  const updateSizeDims = () => {
    if (!view.has) { sizeDimsOut.textContent = ""; return; }
    const tw = parseInt(tgtW.value || "0", 10);
    const th = parseInt(tgtH.value || "0", 10);
    if (!(tw > 0) || !(th > 0)) { sizeDimsOut.textContent = ""; return; }
    // mirrors upscalers.cover_size: cover the box, then crop the overhang
    const s = Math.max(tw / view.w, th / view.h);
    const cw = Math.max(tw, Math.ceil(view.w * s));
    const ch = Math.max(th, Math.ceil(view.h * s));
    const crop = cw > tw || ch > th
      ? ` \u00b7 crops ${cw - tw}\u00d7${ch - th}` : "";
    sizeDimsOut.textContent = `${tw}\u00d7${th} \u00b7 `
      + `${s < 1 ? "shrink" : "cover"} ${s.toFixed(2)}\u00d7${crop}`;
  };
  tgtW.addEventListener("input", updateSizeDims);
  tgtH.addEventListener("input", updateSizeDims);
  updateSizeDims();

  // the mode radios double as the fieldset legends (a <label> inside the
  // <legend> makes the whole caption clickable); the inactive fieldset is
  // disabled, which greys it out AND blocks its inputs
  const modeScale = el("input", { class: "ups-mode-scale-radio", type: "radio",
    name: "ups-mode", value: "scale" });
  const modeSize = el("input", { class: "ups-mode-size-radio", type: "radio",
    name: "ups-mode", value: "size" });
  modeSize.checked = u.mode === "size";
  modeScale.checked = !modeSize.checked;
  const fsScale = el("fieldset", { class: "ups-mode ups-mode-scale" },
    el("legend", {}, el("label", {}, modeScale, "Scaling factor")),
    el("div", { class: "soft-opt" },
      el("div", { class: "soft-opt-head" }, el("span", {}, "Scale by"), scaleVal),
      scale),
    el("div", { class: "ups-row" },
      el("label", {}, "Max side length", maxSide),
      el("label", {}, "Output size", dimsOut)));
  const fsSize = el("fieldset", { class: "ups-mode ups-mode-size" },
    el("legend", {}, el("label", {}, modeSize, "Target size")),
    el("div", { class: "ups-row" },
      el("label", {}, "Width", tgtW),
      el("label", {}, "Height", tgtH)),
    el("div", { class: "ups-row" },
      el("label", {}, "Output size", sizeDimsOut)));
  const applyMode = () => {
    const size = modeSize.checked;
    fsScale.disabled = size;
    fsSize.disabled = !size;
    updateDims();
    updateSizeDims();
  };
  modeScale.addEventListener("change", applyMode);
  modeSize.addEventListener("change", applyMode);

  const body = el("div", { class: "ups-dialog" },
    el("label", {}, "Upscaler", comboRoot),
    fsScale,
    fsSize,
    el("div", { class: "ups-row" },
      el("label", {}, "Tile size (px)", tile),
      el("label", {}, "Overlap (px)", overlap)),
  );
  applyMode();

  let upsRunning = false;   // an /api/upscale request is in flight
  let upsAborting = false;  // cancel was pressed, waiting for the settle
  openDialog("Upscale", body, async () => {
    if (upsRunning) return false;
    const upscaler = comboRoot.value;
    const sizeMode = modeSize.checked;
    const s = parseFloat(scale.value);
    const ms = parseInt(maxSide.value || "0", 10);
    const tw = parseInt(tgtW.value || "0", 10);
    const th = parseInt(tgtH.value || "0", 10);
    const tl = parseInt(tile.value || "0", 10);
    const ov = parseInt(overlap.value || "0", 10);
    if (!upscaler) { dialogError("pick an upscaler"); return false; }
    if (sizeMode) {
      if (!Number.isFinite(tw) || tw < 8 || tw > 16384 ||
          !Number.isFinite(th) || th < 8 || th > 16384) {
        dialogError("target width/height must be between 8 and 16384");
        return false;
      }
    } else {
      if (!Number.isFinite(s) || s < 1 || s > 8) {
        dialogError("scale must be between 1 and 8"); return false;
      }
      if (!Number.isFinite(ms) || ms < 0) {
        dialogError("max side length must be 0 or more"); return false;
      }
    }
    if (!Number.isFinite(tl) || tl < 0 || tl > 512) {
      dialogError("tile size must be between 0 and 512"); return false;
    }
    if (!Number.isFinite(ov) || ov < 0 || ov > 48) {
      dialogError("tile overlap must be between 0 and 48"); return false;
    }
    const okBtn = $("dialog-ok");
    okBtn.disabled = true; // one upscale at a time (the server 409s anyway)
    upsRunning = true;
    try {
      await forceSync(); // the server upscales ITS copy of the canvas
      const r = await api("/api/upscale", {
        upscaler, mode: sizeMode ? "size" : "scale", scale: s,
        max_side_length: ms, tile: tl, tile_overlap: ov,
        target_width: tw, target_height: th,
      });
      u.upscaler = upscaler; u.scale = s; u.maxSide = ms;
      u.tile = tl; u.tileOverlap = ov;
      u.mode = sizeMode ? "size" : "scale"; u.targetW = tw; u.targetH = th;
      scheduleSaveUiState(0);
      addUpscaleThumbs(r);
      await viewRefresh();
      setStatus(`Upscaled to ${r.width}\u00d7${r.height} (${upscaler})`);
      return true;
    } catch (e) {
      if (e.message === "aborted") {
        // the user cancelled mid-run: the dialog STAYS open (only a
        // Cancel while nothing is running closes it) so the upscale can
        // be retried or the dialog closed deliberately
        setStatus("Upscale aborted");
        return false;
      }
      dialogError(`upscale failed: ${e.message}`);
      return false; // keep the dialog open (fix tile size on OOM and retry)
    } finally {
      upsRunning = false;
      upsAborting = false;
      okBtn.disabled = false;
      // the WS-driven progress bar belongs to the upscale while the
      // request is in flight; clear it once the response settles
      $("progress-fill").style.width = "0%";
      $("progress-label").textContent = "";
    }
  }, "Upscale", null, null, "", () => {
    // Cancel/Escape/backdrop while an upscale runs: ABORT it instead of
    // closing (the in-flight request settles with "upscale aborted" but
    // the dialog stays open); without a run this is the plain close
    if (!upsRunning) { closeDialog(); return; }
    if (upsAborting) return; // abort already requested; wait for the settle
    upsAborting = true;
    api("/api/upscale/abort", {}).catch(() => { /* raced: run finished */ });
  });
}

function addResizeThumbs(r) {
  if (!state.thumbs.some((t) => t.image_id === r.prev_image_id)) {
    state.thumbs.push({ image_id: r.prev_image_id, url: r.prev_url,
                        resize: true });
  }
  state.thumbs.push({ image_id: r.resize_image_id, url: r.resize_url,
                      resize: true });
  state.currentThumb = state.thumbs.length - 1;
  currentEntityId = r.resize_image_id;
  renderThumbs();
}

async function openResizeDialog() {
  const r = state.resize;
  if (r.width <= 0 || r.height <= 0) {
    if (view.has) {
      r.width = view.w;
      r.height = view.h;
    } else {
      r.width = 1024; r.height = 1024;
    }
  }

  const widthIn = el("input", { class: "res-width", type: "number",
    min: "8", max: "16384", step: "1", value: String(r.width) });
  const heightIn = el("input", { class: "res-height", type: "number",
    min: "8", max: "16384", step: "1", value: String(r.height) });

  const scaling = el("select", { class: "res-scaling" },
    el("option", { value: "cover" }, "Touch outside"),
    el("option", { value: "fit" }, "Touch inside"));
  scaling.value = r.scaling;

  const color = el("input", { class: "res-color", type: "color",
    value: r.color });
  const autoColor = el("input", { class: "res-auto", type: "radio",
    name: "res-fill", value: "auto" });
  const colorRadio = el("input", { class: "res-color-radio", type: "radio",
    name: "res-fill", value: "color", checked: !r.autoColor });
  autoColor.checked = r.autoColor;

  const offset = el("input", { class: "res-offset", type: "range",
    min: "-100", max: "100", step: "1", value: String(r.offset) });
  const offsetVal = el("b", {}, String(r.offset));

  const preview = el("b", { class: "res-preview" }, "");

  const updatePreview = () => {
    if (!view.has) { preview.textContent = ""; return; }
    const W = parseInt(widthIn.value || "0", 10);
    const H = parseInt(heightIn.value || "0", 10);
    if (!(W > 0) || !(H > 0)) { preview.textContent = ""; return; }
    const fit = scaling.value === "fit";
    const srcW = view.w, srcH = view.h;
    if (fit) {
      const s = Math.min(W / srcW, H / srcH);
      const sw = Math.max(1, Math.round(srcW * s));
      const sh = Math.max(1, Math.round(srcH * s));
      const off = parseInt(offset.value || "0", 10);
      const slack = W - sw;
      const x = Math.round(slack * (0.5 + off / 200));
      const fill = autoColor.checked ? "auto" : color.value;
      preview.textContent = `${srcW}\u00d7${srcH} \u2192 ${W}\u00d7${H} \u00b7 fit ${sw}\u00d7${sh} @ ${x},${(H - sh) / 2 | 0} \u00b7 fill ${fill}`;
    } else {
      const s = Math.max(W / srcW, H / srcH);
      const sw = Math.max(W, Math.round(srcW * s));
      const sh = Math.max(H, Math.round(srcH * s));
      preview.textContent = `${srcW}\u00d7${srcH} \u2192 ${W}\u00d7${H} \u00b7 cover ${sw}\u00d7${sh} \u00b7 center-crop`;
    }
  };

  const applyScaling = () => {
    const fit = scaling.value === "fit";
    color.disabled = !fit || autoColor.checked;
    autoColor.disabled = !fit;
    colorRadio.disabled = !fit;
    offset.disabled = !fit;
    updatePreview();
  };

  widthIn.addEventListener("input", updatePreview);
  heightIn.addEventListener("input", updatePreview);
  scaling.addEventListener("change", applyScaling);
  color.addEventListener("input", () => {
    colorRadio.checked = true;
    updatePreview();
  });
  autoColor.addEventListener("change", () => {
    color.disabled = autoColor.checked;
    updatePreview();
  });
  colorRadio.addEventListener("change", () => {
    color.disabled = false;
    updatePreview();
  });
  offset.addEventListener("input", () => {
    offsetVal.textContent = offset.value;
    updatePreview();
  });

  const fitBlock = el("fieldset", { class: "res-fit-block" },
    el("legend", {}, "Fill (touch inside only)"),
    el("div", { class: "res-row" },
      el("label", {}, colorRadio, "Colour", color),
      el("label", {}, autoColor, "Auto")),
    el("div", { class: "res-row" },
      el("label", {}, "Offset", offset),
      el("b", {}, offsetVal)));

  const body = el("div", { class: "resize-dialog" },
    el("div", { class: "res-row" },
      el("label", {}, "Width", widthIn),
      el("label", {}, "Height", heightIn)),
    el("label", {}, "Scaling", scaling),
    fitBlock,
    el("div", { class: "res-row" },
      el("label", {}, "Result", preview)));

  applyScaling();
  updatePreview();

  openDialog("Resize", body, async () => {
    const W = parseInt(widthIn.value || "0", 10);
    const H = parseInt(heightIn.value || "0", 10);
    if (!Number.isFinite(W) || W < 8 || W > 16384 ||
        !Number.isFinite(H) || H < 8 || H > 16384) {
      dialogError("width and height must be between 8 and 16384");
      return false;
    }
    try {
      await forceSync();
      const resp = await api("/api/resize", {
        width: W, height: H, scaling: scaling.value,
        color: color.value, auto_color: autoColor.checked,
        offset: parseInt(offset.value || "0", 10),
      });
      r.width = W; r.height = H; r.scaling = scaling.value;
      r.color = color.value; r.autoColor = autoColor.checked;
      r.offset = parseInt(offset.value || "0", 10);
      scheduleSaveUiState(0);
      addResizeThumbs(resp);
      await viewRefresh();
      setStatus(`Resized to ${resp.width}\u00d7${resp.height}`);
      return true;
    } catch (e) {
      dialogError(`resize failed: ${e.message}`);
      return false;
    }
  }, "Resize");
}

// ---------------- adjust (toolbar dialog, live preview) ----------------
// The current canvas image is colour-adjusted into a NEW entity server-side
// (POST /api/adjust, pure numpy/PIL). While the dialog is open the effect is
// previewed ON the canvas (canvas.js setAdjustPreview, same math as
// imagagen/adjust.py) with the dialog docked to the right and the backdrop
// undimmed, so the image stays visible at full brightness. Confirming is the
// crop flow: the pre-adjust image stays a restorable thumbnail.

// what the dialog's Reset button restores -- NOT the values it opened with
// (those are the persisted last-used ones)
const ADJUST_NEUTRAL = { brightness: 1, contrast: 1, saturation: 1,
                         temperature: 0 };

function addAdjustThumbs(r) {
  if (!state.thumbs.some((t) => t.image_id === r.prev_image_id)) {
    state.thumbs.push({ image_id: r.prev_image_id, url: r.prev_url,
                        adjust: true });
  }
  state.thumbs.push({ image_id: r.adjust_image_id, url: r.adjust_url,
                      adjust: true });
  state.currentThumb = state.thumbs.length - 1;
  currentEntityId = r.adjust_image_id;
  renderThumbs();
}

async function openAdjustDialog() {
  if (!view.has) { setStatus("Nothing to adjust yet", true); return; }
  const a = state.adjust;
  const rows = []; // [key, slider, value label]
  // 1.00-style for the float sliders, a plain integer for temperature
  const fmt = (key, v) =>
    key === "temperature" ? String(Math.round(+v)) : (+v).toFixed(2);
  const row = (label, key, min, max, step, title) => {
    const inp = el("input", { class: `adj-${key}`, type: "range",
      min: String(min), max: String(max), step: String(step),
      value: String(a[key]), title });
    const out = el("b", {}, fmt(key, inp.value));
    inp.addEventListener("input", () => {
      out.textContent = fmt(key, inp.value);
      schedulePreview();
    });
    rows.push([key, inp, out]);
    return el("label", {}, label, inp, out);
  };

  const body = el("div", { class: "adjust-dialog" },
    row("Brightness", "brightness", 0.5, 2, 0.01,
        "multiplies every channel (1 = unchanged)"),
    row("Contrast", "contrast", 0.5, 2, 0.01,
        "spreads or compresses the values around mid-grey (1 = unchanged)"),
    row("Saturation", "saturation", 0, 2, 0.01,
        "0 = greyscale, 1 = unchanged, above 1 = more colourful"),
    row("Temperature", "temperature", -100, 100, 1,
        "colour temperature: + warmer, - cooler"),
    el("div", { class: "adj-foot" },
      el("button", { class: "mini adj-reset", type: "button",
        title: "Reset all sliders to neutral" }, "Reset")));

  const params = () => Object.fromEntries(
    rows.map(([key, inp]) => [key, parseFloat(inp.value)]));
  // rAF-throttled: a slider drag fires faster than a canvas-wide pass can run
  let raf = 0;
  const schedulePreview = () => {
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      setAdjustPreview(params());
    });
  };
  body.querySelector(".adj-reset").onclick = () => {
    for (const [key, inp, out] of rows) {
      inp.value = String(ADJUST_NEUTRAL[key]);
      out.textContent = fmt(key, inp.value);
    }
    schedulePreview();
  };
  schedulePreview(); // opens with the persisted values already applied

  openDialog("Adjust", body, async () => {
    const p = params();
    try {
      await forceSync(); // the server adjusts OUR current image
      const resp = await api("/api/adjust", p);
      state.adjust = p;
      scheduleSaveUiState(0);
      addAdjustThumbs(resp);
      await viewRefresh(); // (re)loads the result, clearing the preview
      setStatus(`Adjusted ${resp.width}\u00d7${resp.height}`);
      return true;
    } catch (e) {
      dialogError(`adjust failed: ${e.message}`);
      return false;
    }
  }, "Adjust", () => {
    // every close path (Cancel button, Escape, backdrop click) drops the
    // preview and the transparent-backdrop class
    setAdjustPreview(null);
    $("dialog").classList.remove("live");
  });
  // no dimming backdrop (the preview on the canvas must stay visible), box
  // docked to the right -- see #dialog.live in style.css
  $("dialog").classList.add("live");
}

function setGenerating(on) {
  state.generating = on;
  const btn = $("btn-generate");
  btn.textContent = on ? "Interrupt" : "Generate";
  btn.classList.toggle("danger", on);
  if (!on) {
    $("progress-fill").style.width = "0%";
    $("progress-label").textContent = "";
  }
  syncGenerateEnabled();
}

// the /api/generate payload built from the current controls. Shared with
// /api/save-params (the JSON button next to the negative prompt), so the
// settings snapshot can never drift from what a real generate sends.
function buildGenerateBody() {
  return {
    prompt: $("prompt").value,
    negative_prompt: $("negative").value,
    width: parseInt($("width").value, 10),
    height: parseInt($("height").value, 10),
    rotation: parseInt($("rotation").value, 10),
    steps: parseInt($("steps").value, 10),
    cfg: parseFloat($("cfg").value), // -1 = "use model default"
    seed: parseInt($("seed").value, 10),
    batch_size: parseInt($("batch").value, 10),
    sampler: $("sampler").value || null, // null = "use model default"
    scheduler: $("scheduler").value || null,
    // disabled LoRAs are not applied but travel so the image metadata can
    // record them (restored disabled on import)
    loras: getLoras().filter((x) => x[2]).map(([n, w]) => [n, w]),
    disabled_loras: getLoras().filter((x) => !x[2]).map(([n, w]) => [n, w]),
    // activation-text tags switched off in the tag row: the remaining tags
    // of those LoRAs still go into the prompt (see /api/generate)
    disabled_activation_tags: state.disabledActivationTags,
    // disabled styles are not applied but travel so the image metadata can
    // record them (restored disabled on import)
    styles: getStyles(),
    disabled_styles: getAllStyles().filter((x) => !x[1]).map((x) => x[0]),
    model_id: $("model").value || null,
    mode: $("mode").value,
    reference_image_id: state.referenceImageId || null,
    reference_sections: Array.isArray(state.referenceSections)
      ? state.referenceSections : null,
    denoise: parseFloat($("denoise").value),
    mask_padding: parseInt($("mask-padding").value, 10) || 0,
    oversample: parseFloat($("oversample").value) || 1,
    // outpaint source placement (normalized [0,1], canvas overlay)
    placement: [state.outpaintPlacement.x, state.outpaintPlacement.y],
  };
}

async function generate() {
  if (state.generating) {
    await api("/api/interrupt", { job: state.job });
    setGenerating(false);
    return;
  }
  statusIsError = false;
  const body = buildGenerateBody();
  // THIS is where thumbnails are removed: unpinning alone never deletes
  // one, the generation drops every unpinned entry now (the server evicts
  // their entities at the same moment). Pinned thumbnails are retained (the
  // images stay pinned server-side): their jobs get dropped, so source
  // snapshots switch to the entity's PNG (result thumbnails keep their URLs
  // — the server falls back to the pinned entity for dropped jobs)
  state.thumbs = state.thumbs.filter((t) => {
    if (!t.pinned) return false;
    if (t.source && t.image_id)
      t.url = `/api/canvas/image.png?id=${encodeURIComponent(t.image_id)}`;
    return true;
  });
  state.currentThumb = -1;
  renderThumbs();
  setStatus("Queued…");
  saveUiState(); // persist the settings actually about to be used
  try {
    await forceSync(); // the server snapshots the canvas (source, inpaint)
    const r = await api("/api/generate", body);
    state.job = r.job_id;
    // A different server_id means the server restarted since our last
    // generate: job ids restart at 1, so the terminal events recorded
    // above belong to a dead server and must not veto this job.
    if (lastServerId !== r.server_id) {
      finishedJobs.clear();
      lastServerId = r.server_id;
    }
    if (r.done || finishedJobs.has(r.job_id)) {
      // The job already settled (fast error, interrupt, ...) before this
      // POST response arrived: the WS handler processed done/interrupt
      // first, so re-arming the button would stick it on "Interrupt".
      setGenerating(false);
    } else {
      setGenerating(true);
    }
  } catch (e) {
    setStatus(`Generate failed: ${e.message}`, true);
  }
}

// ---------------- model configurations (Phase 4) ----------------
function currentEntry() {
  return state.entries.find((e) => e.id === $("model").value) || null;
}

async function selectModel(id) {
  setStatus(`Loading ${id}…`);
  try {
    await api("/api/models/select", { id });
    setStatus("");
    // the encoding cache is per model: the prompt must be re-checked
    // against the newly selected model's cache (no-op while the queue
    // runs or when the feature is off)
    scheduleTextPrefetch();
  } catch (e) {
    setStatus(`Model select failed: ${e.message}`, true);
  }
}

// Refetch the sampler/scheduler lists for the selected model's family and
// rebuild the main dropdowns. A Flux model offers only its Euler sampler
// (no schedulers); an SDXL model offers the full SDXL sets. The selection is
// kept only when it is still valid for the new family, else it resets to
// "Model default".
async function refreshSamplers() {
  const sel = $("model");
  const entry = state.entries.find((x) => x.id === sel.value) || state.entries[0];
  if (!entry) return;
  let s;
  try {
    s = await (await fetch(
      `/api/samplers?model_id=${encodeURIComponent(entry.model_id)}`
    )).json();
  } catch (e) {
    console.error("samplers:", e);
    return;
  }
  state.samplers = s.samplers;
  state.schedulers = s.schedulers;
  for (const id of ["sampler", "scheduler"]) {
    const s2 = $(id);
    const cur = s2.value;
    const list = id === "sampler" ? state.samplers : state.schedulers;
    s2.innerHTML = "";
    s2.append(opt("", "Model default"));
    list.forEach((n) => s2.append(opt(n, n)));
    s2.value = list.includes(cur) ? cur : "";
  }
}

// Family-specific main-form controls: Z-Image is a single-pass model (no
// CFG/guidance, no negative prompt). Self attention guidance (SAG) has no
// main-form controls: its enable flag and options live in the model
// configuration (per-direction checkboxes + options dialog, SDXL entries
// only). The family comes from /api/models (state.entries), not a samplers
// fetch (which would race the model load).
function applyFamilyControls() {
  const sel = $("model");
  const entry = state.entries.find((x) => x.id === sel.value) || state.entries[0];
  if (!entry) return;
  const zimage = entry.family === "zimage";
  const cfgIn = $("cfg");
  const negIn = $("negative");
  cfgIn.disabled = zimage;
  negIn.disabled = zimage;
  cfgIn.title = zimage
    ? "Z-Image is single-pass: CFG has no effect (always 1.0)"
    : "-1 = use the model configuration's CFG";
}

// Refetch the LoRA list for the selected model's family and force-disable
// (padlock) any main-form row whose LoRA is not in that family's list (e.g.
// an SDXL LoRA selected before switching to a Flux model) instead of
// dropping it: the row comes back when the user switches back. Mirrors
// refreshSamplers().
function modelOptions(models) {
  // one option per configuration; default entries' names are model paths and
  // get path-grouped (file configurations have free-form names and stay
  // ungrouped unless the user put a slash in the name). `rating` (0-3) comes
  // from /api/models and is keyed by the checkpoint, so every configuration
  // of one checkpoint shows the same stars.
  return pathGroupOptions(models.map((x) => ({
    value: x.id,
    text: x.is_default ? `${x.name} (default)` : x.name,
    stars: x.rating || 0,
  })));
}

async function refreshLoras() {
  const sel = $("model");
  const entry = state.entries.find((x) => x.id === sel.value) || state.entries[0];
  if (!entry) return;
  let r;
  try {
    r = await (await fetch(
      `/api/loras?family=${encodeURIComponent(entry.family)}`
    )).json();
  } catch (e) {
    console.error("loras:", e);
    return;
  }
  state.loras = r.loras;
  if (r.by_family) state.lorasByFamily = r.by_family;
  if (r.settings) state.loraSettings = r.settings;
  const list = $("loras");
  // rows for LoRAs the new family does not offer are KEPT but forced off
  // (locked toggle, see applyFamilyLock): never applied, but they travel as
  // disabled_loras so the PNG metadata and ui-state round-trip (e.g. the
  // "Disabled LoRAs" of an imported PNG, whose file may not exist here)
  [...list.querySelectorAll(".lora-row")].forEach((row) =>
    row.applyFamilyLock && row.applyFamilyLock());
  renderPromptTags(); // the family switch changed which tags apply
}

async function refreshModels(keepSelection = true) {
  const m = await (await fetch("/api/models")).json();
  if (m.error) throw new Error(m.error);
  const sel = $("model");
  const cur = keepSelection ? sel.value : null;
  state.entries = m.models;
  sel.setOptions(modelOptions(m.models));
  if (cur && m.models.some((x) => x.id === cur)) sel.value = cur;
  else if (m.current) sel.value = m.current;
  // the ratings may have changed (a config dialog save can rate a
  // checkpoint): the closed field shows plain text, but its tooltip carries
  // the stars, so re-read it
  sel.refresh();
}

function modeFieldset(title, section, showSag, openSagOptions, openSoftOptions, showSoft) {
  // section: {sampler, scheduler, cfg, sag, sag_scale, sag_blur_sigma,
  //           sag_threshold, soft, soft_mask_blend_power, ... (six soft
  //           options), loras: [{name, weight}]}
  const fs = el("fieldset", { class: "cfg-mode" }, el("legend", {}, title));
  const s = el("select", { class: "cfg-sampler" });
  s.append(opt("", "Model default"));
  state.samplers.forEach((n) => s.append(opt(n, n)));
  s.value = section.sampler || "";
  const sc = el("select", { class: "cfg-scheduler" });
  sc.append(opt("", "Model default"));
  state.schedulers.forEach((n) => sc.append(opt(n, n)));
  sc.value = section.scheduler || "";
  const steps = el("input", {
    class: "cfg-steps", type: "number", min: "1", step: "1",
    title: "empty = use the built-in default",
  });
  steps.value = section.steps === null ? "" : section.steps;
  const cfg = el("input", {
    class: "cfg-cfg", type: "number", min: "0", step: "0.1",
    title: "empty = use the model's built-in default",
  });
  cfg.value = section.cfg === null ? "" : section.cfg;
  const loraList = el("div", { class: "lora-list" });
  (section.loras || []).forEach((l) =>
    loraList.append(loraRow(l.name, l.weight, undefined, true, false)));
  const rows = [
    el("div", { class: "row" },
      el("label", {}, "Sampler", s),
      el("label", {}, "Scheduler", sc)),
    el("div", { class: "row" },
      el("label", { title: "steps override; empty = built-in default" }, "Steps", steps),
      el("label", { title: "CFG override; empty = model default" }, "CFG", cfg)),
  ];
  // soft inpainting (Forge builtin extension): enable checkbox + options
  // gear, offered for EVERY family (all four implement it, unlike SAG) but
  // ONLY in the i2i section (showSoft) — soft inpainting needs an init
  // mask, so the t2i section has no soft controls (the section's soft keys
  // are inert there). The row sits directly under steps/CFG, aligned with
  // the SAG row below it (same label+gear structure). Enabled by default: a
  // section without the key (old config files, in-memory defaults) shows it
  // checked. The six option values live in hidden inputs: the options
  // dialog edits them and readCfgSection picks them up (cf. the SAG inputs)
  const softInputs = [];
  if (showSoft) {
    const soft = el("input", { class: "cfg-soft", type: "checkbox" });
    soft.checked = section.soft !== false;
    const softGear = el("button", { type: "button", class: "mini icon cfg-soft-cfg",
      title: "soft inpainting options" }, "⚙");
    softGear.onclick = () => openSoftOptions(fs);
    rows.push(el("div", { class: "row" },
      el("label", { class: "cfg-soft-row", title: "soft inpainting (Forge builtin extension): the protected content is blended with the inpainted content according to the mask opacity instead of being locked exactly; a high mask blur is recommended" },
        soft, "Soft inpainting"),
      softGear));
    for (const [cls, key, dflt] of [
      ["cfg-soft-mask-blend-power", "soft_mask_blend_power", 1],
      ["cfg-soft-mask-blend-scale", "soft_mask_blend_scale", 0.5],
      ["cfg-soft-detail-preservation", "soft_inpaint_detail_preservation", 4],
      ["cfg-soft-mask-influence", "soft_composite_mask_influence", 0],
      ["cfg-soft-diff-threshold", "soft_composite_difference_threshold", 0.5],
      ["cfg-soft-diff-contrast", "soft_composite_difference_contrast", 2],
    ]) {
      const i = el("input", { class: cls, type: "number", hidden: "" });
      i.value = section[key] ?? dflt;
      softInputs.push(i);
    }
  }
  // SAG is implemented for the SDXL UNet only; the checkbox row is omitted
  // (not shown disabled) for the other families. The option values live in
  // hidden inputs: the options dialog edits them and readCfgSection picks
  // them up (the dialog replaces this one, so they cannot stay in sliders)
  const sagInputs = [];
  if (showSag) {
    const sag = el("input", { class: "cfg-sag", type: "checkbox" });
    sag.checked = !!section.sag;
    const gear = el("button", { type: "button", class: "mini icon cfg-sag-cfg",
      title: "self attention guidance options" }, "⚙");
    gear.onclick = () => openSagOptions(fs);
    rows.push(el("div", { class: "row" },
      el("label", { class: "cfg-sag-row", title: "self attention guidance (Forge builtin extension): sharpens high-detail regions (faces, eyes, fine structures) by feeding the model's own self-attention back through an extra unconditional denoise (this direction, needs CFG > 1)" },
        sag, "Self attention guidance"),
      gear));
    for (const [cls, key, dflt] of [
      ["cfg-sag-scale", "sag_scale", 0.5],
      ["cfg-sag-blur-sigma", "sag_blur_sigma", 2],
      ["cfg-sag-threshold", "sag_threshold", 1],
    ]) {
      const i = el("input", { class: cls, type: "number", hidden: "" });
      i.value = section[key] ?? dflt;
      sagInputs.push(i);
    }
  }
  fs.append(...rows, ...sagInputs, ...softInputs,
    el("div", { class: "loras" }, loraList, loraAddButton(loraList, null, false)),
  );
  return fs;
}

function readCfgSection(fs) {
  // the .cfg-sag* inputs only exist for SDXL entries; undefined (dropped
  // by JSON.stringify) leaves the server-side defaults (false / Forge
  // option values). The .cfg-soft* inputs exist for every family.
  const num = (cls) => {
    const i = fs.querySelector(cls);
    return i ? parseFloat(i.value) : undefined;
  };
  const sag = fs.querySelector(".cfg-sag");
  const soft = fs.querySelector(".cfg-soft");
  return {
    sampler: fs.querySelector(".cfg-sampler").value || null,
    scheduler: fs.querySelector(".cfg-scheduler").value || null,
    steps: fs.querySelector(".cfg-steps").value === "" ? null : parseInt(fs.querySelector(".cfg-steps").value, 10),
    cfg: fs.querySelector(".cfg-cfg").value === "" ? null : parseFloat(fs.querySelector(".cfg-cfg").value),
    sag: sag ? sag.checked : undefined,
    sag_scale: num(".cfg-sag-scale"),
    sag_blur_sigma: num(".cfg-sag-blur-sigma"),
    sag_threshold: num(".cfg-sag-threshold"),
    // the soft controls exist in the i2i fieldset only; undefined (dropped
    // by JSON.stringify) in t2i leaves the server-side defaults (inert)
    soft: soft ? soft.checked : undefined,
    soft_mask_blend_power: num(".cfg-soft-mask-blend-power"),
    soft_mask_blend_scale: num(".cfg-soft-mask-blend-scale"),
    soft_inpaint_detail_preservation: num(".cfg-soft-detail-preservation"),
    soft_composite_mask_influence: num(".cfg-soft-mask-influence"),
    soft_composite_difference_threshold: num(".cfg-soft-diff-threshold"),
    soft_composite_difference_contrast: num(".cfg-soft-diff-contrast"),
    loras: readLoraList(fs.querySelector(".lora-list")).map(([name, weight]) => ({ name, weight })),
  };
}

function openConfigDialog(entry, prefill = null) {
  // prefill: unsaved dialog state ({name, distilled, t2i, i2i}) captured
  // before a nested dialog (the SAG options) replaced this one, so the
  // detour back to this dialog keeps every edit
  const nameIn = el("input", { class: "cfg-name", type: "text", maxlength: "120" });
  nameIn.value = prefill ? prefill.name : entry.name;
  const modelIn = el("input", { class: "cfg-model", type: "text", readonly: "" });
  modelIn.value = entry.model_id;
  // distilled model: Flux-only flag (the CFG value becomes the embedded
  // guidance); hidden for SDXL configurations, where it is inert.
  // entry.family comes from /api/models, so it is correct even if the
  // user opens the dialog before the model finished loading.
  const isFlux = entry.family === "flux";
  const isKrea2 = entry.family === "krea2";
  const distilledIn = el("input", { class: "cfg-distilled", type: "checkbox" });
  distilledIn.checked = prefill ? !!prefill.distilled : entry.distilled !== false;
  // turbo model: Krea 2-only flag (the turbo checkpoint class: 8 steps,
  // no CFG, pinned mu); hidden for every other family, where it is inert
  const turboIn = el("input", { class: "cfg-turbo", type: "checkbox" });
  turboIn.checked = prefill ? !!prefill.turbo : !!entry.turbo;
  // the checkpoint's 0-3 rating (entry.rating from /api/models, keyed by the
  // checkpoint, so all configurations of one model share it)
  const ratingIn = ratingSelect("cfg-rating",
                                prefill ? prefill.rating : entry.rating);
  // SAG is implemented for the SDXL UNet only: the per-direction checkbox
  // + options gear are offered for SDXL entries only. Soft inpainting has
  // no family gate (all four families implement it) but lives in the i2i
  // fieldset only (it needs an init mask; the inpaint modes read the i2i
  // section) — see modeFieldset's showSoft.
  const showSag = entry.family === "sdxl";
  // the SAG options dialog replaces this one (single #dialog element), so
  // the click handler snapshots the whole dialog and reopens it
  const snapCfg = () => ({
    name: nameIn.value,
    distilled: distilledIn.checked,
    turbo: turboIn.checked,
    rating: ratingOf(ratingIn),
    t2i: readCfgSection(f1),
    i2i: readCfgSection(f2),
  });
  const openSagOptions = (fs) => {
    const key = fs === f1 ? "t2i" : "i2i";
    const cur = readCfgSection(fs);
    const snap = snapCfg();
    // on save AND on cancel the config dialog reopens with the captured
    // state, so unsaved edits survive the detour
    const reopen = () => openConfigDialog(entry, snap);
    openSagDialog({
      scale: cur.sag_scale, blur: cur.sag_blur_sigma, threshold: cur.sag_threshold,
    }, (v) => {
      snap[key] = {
        ...snap[key],
        sag_scale: v.scale, sag_blur_sigma: v.blur, sag_threshold: v.threshold,
      };
      reopen();
    }, reopen);
  };
  // the soft inpainting options dialog: same detour pattern as the SAG one
  const openSoftOptions = (fs) => {
    const key = fs === f1 ? "t2i" : "i2i";
    const cur = readCfgSection(fs);
    const snap = snapCfg();
    const reopen = () => openConfigDialog(entry, snap);
    openSoftDialog({
      power: cur.soft_mask_blend_power, scale: cur.soft_mask_blend_scale,
      detail: cur.soft_inpaint_detail_preservation,
      maskInf: cur.soft_composite_mask_influence,
      threshold: cur.soft_composite_difference_threshold,
      contrast: cur.soft_composite_difference_contrast,
    }, (v) => {
      snap[key] = {
        ...snap[key],
        soft_mask_blend_power: v.power, soft_mask_blend_scale: v.scale,
        soft_inpaint_detail_preservation: v.detail,
        soft_composite_mask_influence: v.maskInf,
        soft_composite_difference_threshold: v.threshold,
        soft_composite_difference_contrast: v.contrast,
      };
      reopen();
    }, reopen);
  };
  const f1 = modeFieldset("text to image", prefill?.t2i ?? entry.t2i, showSag,
                          openSagOptions, openSoftOptions, false);
  const f2 = modeFieldset("image to image / inpaint", prefill?.i2i ?? entry.i2i,
                          showSag, openSagOptions, openSoftOptions, true);
  const box = el("div", { class: "cfg-dialog" },
    el("label", {}, "Name", nameIn),
    el("label", { class: "muted" }, "Model", modelIn),
    el("label", { title: "your rating of this checkpoint (shared by all of its " +
        "model configurations): shown as stars in the model dropdown" },
       "Rating", ratingIn),
    ...(isFlux ? [el("label", { class: "cfg-distilled-row", title: "checked " +
        "(default): the CFG values below are the embedded guidance " +
        "(distilled CFG; one pass per step, the negative prompt is ignored). " +
        "unchecked: classic CFG with the negative prompt (two passes per " +
        "step, about 2x the time)." }, distilledIn, "Distilled model")] : []),
    ...(isKrea2 ? [el("label", { class: "cfg-distilled-row", title: "checked " +
        "(default): the raw checkpoint class (12 steps, standard CFG 1.5, " +
        "resolution-derived noise schedule; the negative prompt is used). " +
        "unchecked: the turbo class (8 steps, no CFG, pinned noise schedule; " +
        "faster, tuned for 8-step sampling)." }, turboIn, "Turbo model")] : []),
    f1, f2);
  openDialog("Model configuration", box, async () => {
    const name = nameIn.value.trim();
    if (!name) { dialogError("name is required"); return false; }
    try {
      // pass the entry's id: saving the in-memory *default* of a model
      // materializes it into a file configuration (it gets a new id based
      // on the name, so follow it below)
      const r = await api("/api/model-configs", {
        id: entry.id,
        name,
        model: entry.model_id,
        distilled: isFlux ? distilledIn.checked : entry.distilled,
        turbo: isKrea2 ? turboIn.checked : entry.turbo,
        rating: ratingOf(ratingIn),
        t2i: readCfgSection(f1),
        i2i: readCfgSection(f2),
      });
      $("model").value = r.id;
    } catch (e) {
      dialogError(e.message);
      return false;
    }
    try {
      await refreshModels(true);
    } catch (e) {
      setStatus(e.message, true);
    }
    scheduleSaveUiState(0);
  });
}

function createConfig() {
  const cur = currentEntry() || state.entries[0];
  if (!cur) return;
  const nameIn = el("input", { type: "text", maxlength: "120", class: "cfg-name" });
  nameIn.value = `${cur.name} (variant)`;
  openDialog("New model configuration", el("div", {},
    el("div", { class: "muted" }, "starts as a copy of the selected configuration"),
    el("label", {}, "Name", nameIn)),
    async () => {
      const name = nameIn.value.trim();
      if (!name) { dialogError("name is required"); return false; }
      try {
        const entry = await api("/api/model-configs/create", { name, based_on: cur.id });
        $("model").value = entry.id;
        await refreshModels(true);
        scheduleSaveUiState(0);
        // go straight to the new configuration's edit dialog so the copy can
        // be tuned without opening it manually. Deferred: this dialog is
        // closed right after onOk returns, which would close the new one too.
        const created = state.entries.find((e) => e.id === entry.id);
        if (created) setTimeout(() => openConfigDialog(created), 0);
        return true;
      } catch (e) {
        dialogError(e.message);
        return false;
      }
    },
    "Create");
}

async function deleteConfig() {
  const cur = currentEntry();
  if (!cur) return;
  if (cur.is_default) {
    setStatus("In-memory default configurations cannot be deleted");
    return;
  }
  if (!confirm(`Delete model configuration "${cur.name}"?`)) return;
  try {
    await api("/api/model-configs/delete", { id: cur.id });
    await refreshModels(false);
    scheduleSaveUiState(0);
  } catch (e) {
    setStatus(`Delete config failed: ${e.message}`, true);
  }
}

// ---------------- presets (Phase 4) ----------------
const PRESET_KEYS = ["model_config_name", "width", "height", "rotation", "steps", "cfg",
  "seed", "batch", "sampler", "scheduler", "mode", "denoise", "mask_padding",
  "oversample", "placement_x", "placement_y", "loras"];
// enable/disable of the sidebar checkboxes (soft inpainting and SAG are not
// preset fields: their flags live in the model configuration)

// A preset's model_config_name stores the configuration NAME (like the PNG
// metadata's "model_config" key); resolve it to a selector entry by name
// (case-insensitive), falling back to the entry id.
function findEntryByConfigName(name) {
  const want = String(name).trim().toLowerCase();
  return state.entries.find((e) => e.name.toLowerCase() === want)
    || state.entries.find((e) => e.id === want) || null;
}

// The preset box keeps its selection while the form still matches the applied
// preset. Programmatic changes (applyPreset itself, PNG import) don't fire
// input/change events, so they never clear it by accident; the user-change
// handlers below call onUserFieldChange for each field they touch.
function clearActivePreset() {
  state.activePreset = null;
  $("preset").value = "";
}
function onUserFieldChange(id) {
  if (!state.activePreset) return;
  const key = id.replace(/-/g, "_"); // mask-padding -> mask_padding, etc.
  if (state.activePreset.keys.includes(key)) clearActivePreset();
}

// state.presets: [{name, group|null}] (name-sorted, from /api/presets)
// The dropdown's option value: names may repeat across groups, so the group
// is part of the key (the option text stays the bare name).
const presetKey = (p) => (p.group ? `${p.group}/${p.name}` : p.name);

async function applyPreset(key) {
  if (!key) return false;
  // the dropdown's value is the preset's key (see presetKey): resolve it
  // back to the (name, group) pair the API addresses the preset with
  const entry = state.presets.find((p) => presetKey(p) === key);
  const name = entry ? entry.name : key;
  const group = entry ? entry.group : null;
  let p;
  try {
    const res = await fetch(
      `/api/presets/${encodeURIComponent(name)}?group=${encodeURIComponent(group || "")}`);
    if (!res.ok) throw new Error(`preset: ${res.status}`);
    p = (await res.json()).preset;
  } catch (e) {
    setStatus(e.message, true);
    $("preset").value = ""; // apply failed: don't leave a stale selection
    return false;
  }
  const controls = p.controls || {};
  try {
    // The model configuration first, and awaited: switching the entry
    // changes the sampler/scheduler lists, the LoRA family and the
    // family-specific controls, so the fields below land in the NEW
    // family's form. A programmatic .value write fires no change event, so
    // this repeats the model dropdown's onchange work.
    if (controls.model_config_name && p.model_config_name) {
      const cfgEntry = findEntryByConfigName(p.model_config_name);
      if (!cfgEntry)
        throw new Error(`model configuration "${p.model_config_name}" not found`);
      $("model").value = cfgEntry.id;
      await selectModel(cfgEntry.id);
      await refreshSamplers();
      applyFamilyControls();
      await refreshLoras();
    }
    for (const field of PRESET_KEYS) {
      if (!controls[field] || p[field] === null || p[field] === undefined) continue;
      if (field === "model_config_name") continue; // handled above (async)
      // "" resets sampler/scheduler to "Model default" (the main UI's
      // empty option); mode has no empty state
      if (p[field] === "" && field !== "sampler" && field !== "scheduler") continue;
      if (field === "loras") renderMainLoras(p[field]);
      else if (field === "mode") {
        $("mode").value = p[field];
        syncMode();
      }
      // outpaint placement lives in JS state (no form input of its own)
      else if (field === "placement_x") state.outpaintPlacement.x = p[field];
      else if (field === "placement_y") state.outpaintPlacement.y = p[field];
      // sidebar ids are hyphenated but preset keys use underscores
      // (e.g. mask_padding -> #mask-padding); the rest map 1:1
      else $(field.replace(/_/g, "-")).value = p[field];
    }
  } catch (e) {
    setStatus(`Preset "${name}": ${e.message}`, true);
    $("preset").value = ""; // apply failed: don't leave a stale selection
    return false;
  }
  // remember what we applied so later user edits of these fields clear the box
  state.activePreset = { name, keys: Object.keys(controls).filter((k) => controls[k]) };
  $("preset").value = key; // keep the selection: the form now matches it
  viewRedraw(); // a placement-controlled preset moves the overlay box
  scheduleSaveUiState(0);
  setStatus(`Preset "${name}" applied`);
  return true;
}

// state.presets: [{name, group|null}] (name-sorted, from /api/presets)
function fillPresetSelect(sel) {
  // ungrouped presets first as plain options, then one group section per
  // group: groups alphabetical, names alphabetical within a group (same
  // convention as the style dropdowns). The empty ("—") state is the
  // combobox's placeholder, not a real option.
  const opts = [];
  state.presets.filter((p) => !p.group)
    .sort((a, b) => nameOrder(a.name, b.name))
    .forEach((p) => opts.push({ value: presetKey(p), text: p.name }));
  const groups = [...new Set(state.presets.map((p) => p.group).filter(Boolean))]
    .sort(nameOrder);
  for (const g of groups) {
    state.presets.filter((p) => p.group === g)
      .sort((a, b) => nameOrder(a.name, b.name))
      .forEach((p) => opts.push({ value: presetKey(p), text: p.name, group: g }));
  }
  sel.setOptions(opts);
}

async function loadPresets() {
  const r = await (await fetch("/api/presets")).json();
  state.presets = r.presets || [];
  const sel = $("preset");
  const cur = sel.value;
  fillPresetSelect(sel);
  if (state.presets.some((p) => presetKey(p) === cur)) sel.value = cur;
}

function presetValueInput(kind, value, emptyLabel = null) {
  if (kind === "loras") {
    const list = el("div", { class: "lora-list preset-loras" });
    if (value) value.forEach((x) =>
      list.append(loraRow(x[0], x[1], undefined, true, false)));
    // same structure as the sidebar/config dialog: rows first, the "+ LoRA"
    // button after the list (added rows append to the list, above the button)
    return el("div", { class: "loras" }, list, loraAddButton(list, null, false));
  }
  if (kind === "select") {
    const input = el("select", { class: "preset-val" });
    // Only sampler/scheduler have a "no value" state: "" resets the form to
    // "Model default" (the same option as the main UI). Mode, rotation and
    // the model configuration always carry a concrete value - the enable
    // checkbox is their "don't apply" switch, so no blank option.
    if (emptyLabel) input.append(opt("", emptyLabel));
    return input;
  }
  const input = el("input", { class: "preset-val", type: "number" });
  if (value !== null && value !== undefined) input.value = value;
  return input;
}

// clone prefill: "<name> copy" (then "copy 2", "copy 3", ...) so saving the
// clone cannot silently overwrite the source preset. Only the presets of the
// source's group matter: the same name may exist in another group.
function uniquePresetName(base, group) {
  const g = (group || "").toLowerCase();
  const names = new Set(state.presets
    .filter((p) => (p.group || "").toLowerCase() === g)
    .map((p) => p.name.toLowerCase()));
  if (!names.has(base.toLowerCase())) return base;
  for (let i = 2; ; i++) {
    const cand = `${base} ${i}`;
    if (!names.has(cand.toLowerCase())) return cand;
  }
}

// "New preset" starts from the current main UI: every field is prefilled
// with what the form holds right now, so the user only has to tick the
// checkboxes of the settings the preset should carry. The checkboxes stay
// unchecked (an empty `controls`), so nothing is applied unless enabled.
function currentUiPreset() {
  const int = (id) => {
    const n = parseInt($(id).value, 10);
    return Number.isFinite(n) ? n : null;
  };
  const flt = (id) => {
    const n = parseFloat($(id).value);
    return Number.isFinite(n) ? n : null;
  };
  const entry = state.entries.find((e) => e.id === $("model").value) || null;
  return {
    model_config_name: entry ? entry.name : null,
    width: int("width"),
    height: int("height"),
    rotation: int("rotation"),
    steps: int("steps"),
    cfg: flt("cfg"),
    seed: int("seed"),
    batch: int("batch"),
    // "" is the main dropdowns' real "Model default" value
    sampler: $("sampler").value || "",
    scheduler: $("scheduler").value || "",
    mode: $("mode").value || "generate",
    denoise: flt("denoise"),
    mask_padding: int("mask-padding"),
    oversample: flt("oversample"),
    placement_x: state.outpaintPlacement.x,
    placement_y: state.outpaintPlacement.y,
    // preset LoRA rows have no enable toggle, so only the active ones
    loras: getLoras().filter((x) => x[2]).map(([n, w]) => [n, w]),
  };
}

// isClone: the fields come from `existing` but the dialog creates a NEW
// preset (no old_name, so the source is kept and the name is made unique)
function openPresetDialog(existing, onClose = null, isClone = false) {
  const p = existing || currentUiPreset();
  const controls = p.controls || {};
  const nameIn = el("input", { type: "text", maxlength: "120" });
  nameIn.value = isClone ? uniquePresetName(`${p.name} copy`, p.group) : (p.name || "");
  const groupIn = el("input", { type: "text", maxlength: "120",
    placeholder: "optional — presets in the same group are listed together" });
  groupIn.value = p.group || "";
  const defs = [
    ["model_config_name", "Model configuration", "select", p.model_config_name],
    ["width", "Width", "number", p.width],
    ["height", "Height", "number", p.height],
    ["rotation", "Rotation", "select", p.rotation],
    ["steps", "Steps", "number", p.steps],
    ["cfg", "CFG", "number", p.cfg],
    ["seed", "Seed", "number", p.seed],
    ["batch", "Batch size", "number", p.batch],
    ["sampler", "Sampler", "select", p.sampler],
    ["scheduler", "Scheduler", "select", p.scheduler],
    ["mode", "Mode", "select", p.mode],
    ["denoise", "Denoise strength", "number", p.denoise],
    ["mask_padding", "Mask padding", "number", p.mask_padding],
    ["oversample", "Scale", "number", p.oversample],
    ["placement_x", "Placement X", "number", p.placement_x],
    ["placement_y", "Placement Y", "number", p.placement_y],
    ["loras", "LORAs", "loras", p.loras],
  ];
  const rows = el("div", { class: "preset-rows" });
  for (const [key, label, kind, value] of defs) {
    const cb = el("input", { type: "checkbox", class: "preset-cb", id: `preset-cb-${key}` });
    cb.checked = !!controls[key];
    let input;
    if (kind === "number" || kind === "loras") {
      input = presetValueInput(kind, value);
    } else {
      // sampler/scheduler: "" means "Model default" (applied on select). The
      // other dropdowns have no blank option: an unset value shows the main
      // UI's default (0° / Generate / the first configuration) and the
      // checkbox decides whether it is applied
      const blank = key === "sampler" || key === "scheduler";
      input = presetValueInput(kind, value, blank ? "Model default" : null);
      if (key === "sampler") state.samplers.forEach((n) => input.append(opt(n, n)));
      if (key === "scheduler") state.schedulers.forEach((n) => input.append(opt(n, n)));
      if (key === "model_config_name") {
        // one option per configuration, like the main model dropdown
        // (default entries marked the same way). A configuration that was
        // deleted stays visible as "(missing)" instead of silently
        // vanishing from the field. The checkpoint's rating is appended as
        // plain stars: a native <option> cannot colour a substring.
        state.entries.forEach((e) => input.append(opt(
          e.name,
          (e.is_default ? `${e.name} (default)` : e.name) + starText(e.rating))));
        const known = state.entries.some((e) =>
          e.name.toLowerCase() === String(value || "").toLowerCase());
        if (value && !known) input.append(opt(value, `${value} (missing)`));
      }
      if (key === "mode") [
        ["generate", "Generate"],
        ["inpaint_masked", "Inpaint"],
        ["inpaint_not_masked", "Outpaint"],
      ].forEach(([v, t]) => input.append(opt(v, t)));
      if (key === "rotation") [-180, -135, -90, -45, 0, 45, 90, 135, 180].forEach((d) =>
        // same labels as the main Rotate dropdown ("+" on the positive ones)
        input.append(opt(d, (d > 0 ? "+" : "") + d + "°")));
      const unset = value === null || value === undefined || value === "";
      const fallback = key === "rotation" ? "0"
        : key === "mode" ? "generate"
        : state.entries.length ? state.entries[0].name : "";
      input.value = unset ? (blank ? "" : fallback) : String(value);
    }
    input.dataset.presetKey = key;
    input.dataset.presetKind = kind;
    if (key === "placement_x" || key === "placement_y") {
      // normalized outpaint placement: 0..1 in coarse steps
      input.min = "0"; input.max = "1"; input.step = "0.05";
    }
    rows.append(el("div", { class: "preset-row" }, cb, el("label", { class: "preset-label", for: `preset-cb-${key}` }, label), input));
  }
  const box = el("div", { class: "preset-dialog" },
    el("label", {}, "Name", nameIn),
    el("label", {}, "Group", groupIn),
    el("div", { class: "muted" }, "checked settings are applied when the preset is selected"),
    rows);
  openDialog(existing && !isClone ? "Edit preset" : "New preset", box, async () => {
    const name = nameIn.value.trim();
    if (!name) { dialogError("name is required"); return false; }
    const body = { name, group: groupIn.value.trim() || null, controls: {} };
    // editing an existing preset: the server renames it (deletes the old
    // file) when its name or group changed; creating one omits old_name
    if (existing && !isClone) {
      body.old_name = existing.name;
      body.old_group = existing.group || null;
    }
    for (const row of rows.children) {
      const input = row.querySelector("[data-preset-key]");
      const key = input.dataset.presetKey;
      body.controls[key] = row.querySelector(".preset-cb").checked;
      if (input.dataset.presetKind === "loras")
        body[key] = readLoraList(input).map(([n, w]) => [n, w]);
      else if (input.dataset.presetKind === "bool") body[key] = input.checked;
      else if (key === "rotation")
        body[key] = input.value === "" ? null : parseInt(input.value, 10);
      else if (input.dataset.presetKind === "select") {
        // only sampler/scheduler HAVE a "" option (the real value "Model
        // default"); the other selects never hold "" unless their list is
        // empty (no configurations at all), which stores null
        body[key] = input.value === ""
          ? (key === "sampler" || key === "scheduler" ? "" : null)
          : input.value;
      }
      else body[key] = input.value === "" ? null : parseFloat(input.value);
    }
    try {
      await api("/api/presets", body);
    } catch (e) {
      dialogError(e.message);
      return false;
    }
    await loadPresets();
    scheduleSaveUiState(0);
  }, "Save", onClose);
}

let presetManageFilter = ""; // survives dialog round-trips (edit/new returns here)
function openPresetManage() {
  const list = el("div", { class: "preset-manage" });
  const newBtn = el("button", { class: "mini", type: "button" }, "+ New preset");
  let filter = presetManageFilter;
  const render = () => {
    list.querySelectorAll(".preset-manage-row, .preset-manage-group, .muted").forEach((r) => r.remove());
    // the filter matches name OR group, so typing a group keeps its rows
    const shown = state.presets.filter((p) =>
      !filter || (p.name + " " + (p.group || "")).toLowerCase().includes(filter));
    if (!state.presets.length) list.append(el("div", { class: "muted" }, "no presets yet"));
    else if (!shown.length) list.append(el("div", { class: "muted" }, "no matches"));
    for (const row of groupManageRows(shown)) {
      if (row.header) { list.append(el("div", { class: "preset-manage-group" }, row.header)); continue; }
      const p = row.item;
      const name = p.name;
      const nameEl = el("span", { class: "preset-manage-name" }, name);
      const edit = el("button", { class: "mini icon", type: "button", title: "edit" }, "✎");
      const clone = el("button", { class: "mini icon", type: "button", title: "clone" }, "⧉");
      const del = el("button", { class: "mini icon", type: "button", title: "delete" }, "✗");
      // both edit and clone fetch the full preset, then reopen the dialog
      // (saving/cancelling returns to this management list)
      const openEditor = async (isClone) => {
        closeDialog();
        let preset;
        try {
          preset = (await (await fetch(
            // the group ("" = ungrouped) disambiguates duplicate names
            `/api/presets/${encodeURIComponent(name)}?group=${encodeURIComponent(p.group || "")}`
          )).json()).preset;
        } catch (e) { setStatus(e.message, true); return; }
        openPresetDialog(preset, openPresetManage, isClone);
      };
      edit.onclick = () => openEditor(false);
      clone.onclick = () => openEditor(true);
      del.onclick = async () => {
        if (!confirm(`Delete preset "${name}"?`)) return;
        try {
          // "" = the ungrouped preset (an absent group would search all)
          await api("/api/presets/delete", { name, group: p.group || "" });
        } catch (e) { setStatus(e.message, true); return; }
        await loadPresets();
        render();
      };
      list.append(el("div", { class: "preset-manage-row" }, nameEl, edit, clone, del));
    }
  };
  render();
  newBtn.onclick = () => { closeDialog(); openPresetDialog(null, openPresetManage); };
  // the new-preset button stays below the list (outside the scrollable area)
  openDialog("Setting presets", el("div", { class: "preset-manage-wrap" }, list, newBtn), null, "Close",
    null, (q) => { filter = presetManageFilter = q; render(); }, presetManageFilter);
}

// ---------------- toolbar: tools, brushes, mask ops, zoom ----------------
let brushNames = ["circle"];

async function loadBrushes() {
  try {
    brushNames = (await (await fetch("/api/brushes")).json()).brushes;
  } catch (e) {
    return;
  }
  const sel = $("brush");
  const cur = sel.value;
  sel.innerHTML = "";
  brushNames.forEach((n) => {
    const o = document.createElement("option");
    o.value = n;
    o.textContent = n === "circle" ? "circle (default)" : n;
    sel.appendChild(o);
  });
  if (brushNames.includes(cur)) sel.value = cur;
  // fetch each brush's pixel data once so the stroke preview can stamp
  // the exact shape (falls back to a disc if this is still in flight)
  brushNames.forEach((n) => loadBrushImage(n));
  syncToolbar();
}

// Brush size bounds; keep in sync with ToolSettings.size in uistate.py
const BRUSH_SIZE_MIN = 10;
const BRUSH_SIZE_MAX = 500;
// log-scale size: slider 0..1 maps to BRUSH_SIZE_MIN..BRUSH_SIZE_MAX px
const sizeFromSlider = (v) => BRUSH_SIZE_MIN * Math.pow(BRUSH_SIZE_MAX / BRUSH_SIZE_MIN, v);
const sliderFromSize = (s) => Math.log(Math.max(s, BRUSH_SIZE_MIN) / BRUSH_SIZE_MIN) / Math.log(BRUSH_SIZE_MAX / BRUSH_SIZE_MIN);

function syncToolbar() {
  const st = Tools.get();
  $("tool-brush").classList.toggle("active", Tools.current === "brush");
  $("tool-mask").classList.toggle("active", Tools.current === "mask");
  $("tool-clone").classList.toggle("active", Tools.current === "clone");
  $("tool-smudge").classList.toggle("active", Tools.current === "smudge");
  $("tool-crop").classList.toggle("active", Tools.current === "crop");
  $("tool-copy").classList.toggle("active", Tools.current === "copy");
  $("tool-paste").classList.toggle("active", Tools.current === "paste");
  const cropMode = ["crop", "copy", "paste"].includes(Tools.current);
  // The colour swatch always edits the brush tool's remembered colour
  // (mask strokes ignore colour), so it stays live in mask mode too;
  // the clone and smudge tools have no colour at all, so disable it there.
  // Crop, copy and paste use no brush at all and disable all four controls.
  $("brush-color").disabled = ["clone", "smudge", "mask", "crop", "copy", "paste"].includes(Tools.current);
  $("brush-size").disabled = cropMode;
  $("brush-screen").disabled = cropMode;
  $("brush-opacity").disabled = cropMode;
  $("brush-color").value = Tools.state.brush.color || "#ffffff";
  if (brushNames.includes(st.brush)) $("brush").value = st.brush;
  $("brush-size").value = sliderFromSize(st.size);
  $("brush-size-val").textContent = Math.round(st.size);
  $("brush-screen").checked = !!st.screen;
  $("brush-opacity").value = st.opacity;
  $("brush-opacity-val").textContent = st.opacity.toFixed(2);
}

// CTRL+wheel (size) / SHIFT+wheel (opacity) adjustments, called from the
// canvas wheel handler (canvas.js): multiplicative, same 1.0015^delta
// curve as wheel zoom, clamped to the slider ranges
function wheelBrushSize(factor) {
  const st = Tools.get();
  const s = Math.min(BRUSH_SIZE_MAX, Math.max(BRUSH_SIZE_MIN,
                 Math.round(st.size * factor)));
  if (s === st.size) return;
  st.size = s;
  scheduleSaveUiState();
  syncToolbar();
  viewRedraw(); // cursor outline changes footprint
}
function wheelBrushOpacity(factor) {
  const st = Tools.get();
  // round to the slider's 0.01 step
  const o = Math.round(Math.min(1, Math.max(0.05, st.opacity * factor)) * 100) / 100;
  if (o === st.opacity) return;
  st.opacity = o;
  scheduleSaveUiState();
  syncToolbar();
}

function switchTool(t) {
  // switching to a DIFFERENT tool abandons an in-progress crop/copy rectangle
  // (re-arming the same tool itself, e.g. tapping P mid-drag, does not). A
  // floating selection SURVIVES a tool switch: the tools act on it
  if (view.crop && Tools.current !== t) abortCrop();
  Tools.switch(t);
  scheduleSaveUiState();
  syncToolbar();
  syncUndoButtons();
  viewRedraw(); // the cursor preview depends on the active tool
}

// ---------------- undo / redo (per-image draw + per-image mask) ---------
// One toolbar undo/redo pair follows the active tool: "mask" drives the
// client's mask stack, any other tool drives the draw stack (the client
// owns the stacks now; see canvas.js). While a FLOATING SELECTION is open
// the pair targets its per-selection history instead (its own edits only,
// until Apply merges them into one draw step or Cancel drops them all).
function syncUndoButtons() {
  const mask = Tools.current === "mask";
  const sel = !mask && view.sel;
  const t = sel ? "selection" : mask ? "mask" : "draw";
  $("btn-undo").textContent = `↩ Undo ${t}`;
  $("btn-redo").textContent = `↪ Redo ${t}`;
  $("btn-undo").disabled = sel
    ? view.sel.hist.undo.length === 0
    : (mask ? undoMask : undoDraw).length === 0;
  $("btn-redo").disabled = sel
    ? view.sel.hist.redo.length === 0
    : (mask ? redoMask : redoDraw).length === 0;
}

async function maskOp(op) {
  try {
    // client-side now (canvas.js): worker morphology / local clear
    if (op === "clear") await maskClear();
    else await maskMorph(op === "dilate");
  } catch (e) {
    setStatus(`Mask ${op} failed: ${e.message}`, true);
  }
}

// ---------------- person mask generation (Phase 5 segmentation) ----------------
// models/segmentation/*.tflite -> /api/segmentation/models. The dialog picks
// the model, the classes (from the model's own labels, background excluded),
// the confidence threshold and the edge feather; the result is unioned into
// the mask buffer (one undo step).
function openSegDialog() {
  if (!state.segModels.length) {
    openDialog(
      "Generate person mask",
      el(
        "div",
        { class: "muted" },
        "no segmentation models found — put a .tflite (e.g. " +
          "selfie_multiclass_256x256.tflite) into models/segmentation/ and reload"
      ),
      null,
      "Close"
    );
    return;
  }

  const modelSel = el("select", { class: "seg-model" });
  state.segModels.forEach((m) => modelSel.append(opt(m.id, m.name)));
  modelSel.value = state.segModels.some((m) => m.id === state.segModel)
    ? state.segModel
    : state.segModels[0].id;

  // The class checkboxes follow the selected model's labels, so they are
  // rebuilt whenever the model changes.
  const classWrap = el("div", { class: "seg-classes" });
  let rows = [];
  const renderClasses = () => {
    const model = state.segModels.find((m) => m.id === modelSel.value);
    const labels = model.labels.filter((l) => l !== "background");
    const prev = state.segClasses.length ? state.segClasses : labels;
    classWrap.innerHTML = "";
    rows = labels.map((label) => {
      const cb = el("input", { type: "checkbox" });
      cb.checked = prev.includes(label);
      const row = el("label", { class: "seg-class" }, cb, label);
      classWrap.append(row);
      return row;
    });
  };
  modelSel.onchange = renderClasses;
  renderClasses();

  const threshold = el("input", {
    class: "seg-threshold", type: "number", min: "0", max: "1", step: "0.05",
    title: "segmenter confidence cut (0–1): at or below it a pixel stays unmasked, above it the mask is fully opaque",
  });
  threshold.value = state.segThreshold;
  const feather = el("input", {
    class: "seg-feather", type: "number", min: "0", max: "64", step: "1",
    title: "feather the mask edge by this many pixels (0 = hard edge; the opaque core stays opaque)",
  });
  feather.value = state.segFeather;

  const body = el("div", { class: "seg-dialog" },
    el("label", {}, "Model", modelSel),
    el("div", { class: "muted" },
      `classes to add to the mask (union with the current mask, undoable — clear it first to replace):`),
    classWrap,
    el("div", { class: "row" },
      el("label", {}, "Threshold", threshold),
      el("label", {}, "Feather (px)", feather)),
  );
  // ENTER submits the dialog (it has no free-text fields, so Enter never
  // conflicts with typing) -- the dialog is fully keyboard-driven after T:
  // pick model / classes / values, Enter generates
  const enterSubmits = (e) => {
    if (e.key === "Enter" && !$("dialog").hidden) $("dialog-ok").click();
  };
  document.addEventListener("keydown", enterSubmits);
  openDialog("Generate person mask", body, async () => {
    const classes = rows.filter((r) => r.querySelector("input").checked)
      .map((r) => r.textContent.trim());
    if (!classes.length) return false; // keep the dialog open
    const thr = parseFloat(threshold.value);
    const fea = parseFloat(feather.value);
    if (!Number.isFinite(thr) || thr < 0 || thr > 1) {
      dialogError("threshold must be between 0 and 1");
      return false;
    }
    if (!Number.isFinite(fea) || fea < 0 || fea > 64) {
      dialogError("feather must be between 0 and 64 pixels");
      return false;
    }
    try {
      await forceSync(); // the server unions with ITS copy of the mask
      const snap = view.maskValues ? await snapCanvas(view.maskValues) : null;
      const r = await api("/api/segmentation/mask", {
        model: modelSel.value, classes, threshold: thr, feather: fea,
      });
      if (r.changed && snap) stashMaskUndo(snap); // undoable across the refresh
      state.segModel = modelSel.value;
      state.segClasses = classes;
      state.segThreshold = thr;
      state.segFeather = fea;
      scheduleSaveUiState(0);
      setStatus(`Mask generated: ${r.pixels.toLocaleString()} px (undo to revert)`);
      await viewRefresh();
      // The mask overlay is only rendered in mask mode (canvas.js
      // maskVisible()), so arm the mask tool: the generated mask would
      // otherwise be invisible. Skipped when the mask ended up empty (the
      // segmenter found nothing), where switching would just surprise.
      if (r.pixels > 0) switchTool("mask");
    } catch (e) {
      statusIsError = true;
      setStatus(`Segmentation failed: ${e.message}`, true);
      return false; // keep the dialog open so the class set can be fixed
    }
  }, "Generate", () => document.removeEventListener("keydown", enterSubmits));
}

function zoomCenter(f) {
  const r = cv().getBoundingClientRect();
  viewZoomAt(f, r.width / 2, r.height / 2);
}

// denoising strength only applies to the inpaint modes (concept.md: "disabled
// when not inpainting"); mask padding only to "inpaint masked". Soft
// inpainting has no main-form control: its enable flag and options live in
// the model configuration (i2i section, all families).
function syncMode() {
  const gen = $("mode").value === "generate";
  $("denoise").disabled = gen;
  $("mask-padding").disabled = $("mode").value !== "inpaint_masked";
  $("oversample").disabled = gen;
  syncGenerateEnabled();
  viewRedraw(); // the outpaint placement overlay appears/disappears
}

// Inpaint with an empty mask is a server-side no-op (rejected with
// "mask is empty"), so keep the button off until a mask exists. view.maskBbox
// is null exactly when the mask is empty; it is recomputed by canvas.js in
// buildMaskOverlay() on every mask change, which calls back here.
function syncGenerateEnabled() {
  $("btn-generate").disabled =
    !state.generating &&
    $("mode").value === "inpaint_masked" &&
    !view.maskBbox;
}

// ---------------- soft inpainting (Forge builtin extension) ----------------

// The six Forge sliders: [state key, label, min, max, step, help]. The
// first group is the per-step latent blend, the second the pixel composite.
const SOFT_LATENT_OPTS = [
  ["power", "Schedule bias", 0, 8, 0.1,
   "Controls when the original image is preserved during generation. 1 is balanced; below 1 it is preserved more at the end, above 1 more at the start."],
  ["scale", "Preservation strength", 0, 8, 0.05,
   "Biases partially masked areas toward the original image or the new content. Low favours the new content, high the original. 0 ignores the mask entirely."],
  ["detail", "Transition contrast boost", 1, 32, 0.5,
   "Controls the contrast where original and new content meet. Low blends softly and can look flat; high keeps contrast but can over-sharpen the transition."],
];
const SOFT_PIXEL_OPTS = [
  ["maskInf", "Mask influence", 0, 1, 0.05,
   "How much the mask guides where original pixels are kept. 0 lets the image content decide alone, 1 follows the mask closely."],
  ["threshold", "Difference threshold", 0, 8, 0.25,
   "How far the new content may deviate from the original. Low: original pixels survive only when the content is nearly identical. High: they survive even clear differences."],
  ["contrast", "Difference contrast", 0, 8, 0.25,
   "Sharpness of the blend between original and new content. Low fades gradually (can ghost); high switches abruptly (no ghosting, but seams can show)."],
];

// The soft inpainting options dialog (from the model configuration's
// per-direction gear). ``vals`` = {power, scale, detail, maskInf, threshold,
// contrast} to initialize the sliders; onApply receives the edited values;
// onClose (cancel/escape/backdrop) fires so the caller can restore the
// dialog it replaced (cf. openSagDialog).
function openSoftDialog(vals, onApply, onClose = null) {
  const fields = [];
  const make = ([key, label, min, max, step, help]) => {
    const input = el("input", { type: "range", min, max, step });
    input.value = vals[key];
    const val = el("b", {}, String(vals[key]));
    input.oninput = () => { val.textContent = input.value; };
    fields.push({ key, input });
    return el("label", { class: "soft-opt" },
      el("div", { class: "soft-opt-head" }, el("span", {}, label), val),
      input,
      el("div", { class: "soft-opt-help" }, help),
    );
  };
  openDialog("Soft inpainting options", el("div", {},
    el("div", { class: "soft-lead" },
      "Soft inpainting blends the original image with the inpainted area according to the mask opacity instead of locking the masked region exactly. A high mask blur is recommended."),
    ...SOFT_LATENT_OPTS.map(make),
    el("div", { class: "soft-section" }, "Pixel composite settings"),
    ...SOFT_PIXEL_OPTS.map(make),
  ), () => {
    const v = {};
    fields.forEach(({ key, input }) => { v[key] = parseFloat(input.value); });
    onApply(v);
    // the caller replaces this dialog (reopening the config dialog): skip
    // the closeDialog() this handler would run after onApply returned
    return false;
  }, "Save", onClose);
}

// The generate body carries no soft inpainting fields: the enabled flag AND
// the option values are model-configuration settings (i2i section only —
// soft inpainting needs an init mask — every family, enabled by default),
// resolved server-side from the selected
// configuration's section. The server builds the request object from the
// configuration, so the inpaint PNG metadata carries Forge's "Soft
// inpainting ..." lines unconditionally (like the extension).

// ---------------- self attention guidance (Forge builtin extension) ----------------

// The three Forge sliders: [state key, label, min, max, step, help].
const SAG_OPTS = [
  ["scale", "Scale", -2, 5, 0.01,
   "How strongly the guidance is applied: the difference between the degraded image and its re-denoised version is multiplied by this and added to the CFG result. 0 disables the effect; negative values work in reverse."],
  ["blur", "Blur Sigma", 0, 10, 0.01,
   "The Gaussian blur strength used to degrade the regions the model's self-attention focuses on. 0 leaves the image unchanged."],
  ["threshold", "Blur mask threshold", 0, 4, 0.01,
   "How concentrated the attention has to be for a region to be degraded. 0 blurs everything, higher values target only the most focused regions."],
];

// The SAG options dialog (from the model configuration's per-direction
// gear). ``vals`` = {scale, blur, threshold} to initialize the sliders;
// onApply receives the edited values; onClose (cancel/escape/backdrop)
// fires so the caller can restore the dialog it replaced.
function openSagDialog(vals, onApply, onClose = null) {
  const fields = [];
  const make = ([key, label, min, max, step, help]) => {
    const input = el("input", { type: "range", min, max, step });
    input.value = vals[key];
    const val = el("b", {}, String(vals[key]));
    input.oninput = () => { val.textContent = input.value; };
    fields.push({ key, input });
    return el("label", { class: "soft-opt" },
      el("div", { class: "soft-opt-head" }, el("span", {}, label), val),
      input,
      el("div", { class: "soft-opt-help" }, help),
    );
  };
  openDialog("Self attention guidance options", el("div", {},
    el("div", { class: "soft-lead" },
      "Self attention guidance (Forge builtin extension) sharpens high-detail regions (faces, eyes, fine structures): the unconditional x0 is degraded where the model's own self-attention is concentrated, the degraded copy is re-denoised with an extra unconditional UNet pass, and the difference is fed back into the result. Needs CFG > 1 and adds one extra UNet pass per step (~50% more model time)."),
    ...SAG_OPTS.map(make),
  ), () => {
    const v = {};
    fields.forEach(({ key, input }) => { v[key] = parseFloat(input.value); });
    onApply(v);
    // the caller replaces this dialog (reopening the config dialog): skip
    // the closeDialog() this handler would run after onApply returned
    return false;
  }, "Save", onClose);
}

// The generate body carries no SAG fields: the enabled flag AND the option
// values are model-configuration settings (per direction, SDXL only),
// resolved server-side. The server builds the request object from the
// selected configuration, so the PNG metadata carries the Forge sag_* keys
// unconditionally (like the extension).

function wireToolbar() {
  $("tool-brush").onclick = () => switchTool("brush");
  $("tool-mask").onclick = () => switchTool("mask");
  $("tool-clone").onclick = () => switchTool("clone");
  $("tool-smudge").onclick = () => switchTool("smudge");
  $("tool-crop").onclick = () => switchTool("crop");
  $("tool-copy").onclick = () => switchTool("copy");
  // The button stays clickable without a copy so it can say why nothing
  // happens (the E hotkey still arms the tool unconditionally).
  $("tool-paste").onclick = () => {
    if (!view.clip) {
      setStatus("Copy a region first");
      return;
    }
    switchTool("paste");
  };
  $("sel-ok").onclick = () => commitSelection();
  $("sel-cancel").onclick = () => cancelSelection();
  $("sel-flip-h").onclick = () => flipSel(true);
  $("sel-flip-v").onclick = () => flipSel(false);
  $("brush").onchange = (e) => {
    Tools.get().brush = e.target.value;
    scheduleSaveUiState();
    viewRedraw(); // cursor outline changes shape
  };
  $("brush-color").oninput = (e) => {
    Tools.state.brush.color = e.target.value;
    scheduleSaveUiState();
  };
  $("brush-size").oninput = (e) => {
    // round to whole px: size is an absolute pixel size
    Tools.get().size = Math.round(sizeFromSlider(parseFloat(e.target.value)));
    scheduleSaveUiState();
    syncToolbar();
    viewRedraw(); // cursor outline changes footprint
  };
  $("brush-screen").onchange = (e) => {
    Tools.get().screen = e.target.checked;
    scheduleSaveUiState();
    if (view.has) viewRedraw(); // cursor outline changes footprint
  };
  $("brush-opacity").oninput = (e) => {
    Tools.get().opacity = parseFloat(e.target.value);
    scheduleSaveUiState();
    syncToolbar();
  };
  $("mode").onchange = () => { onUserFieldChange("mode"); syncMode(); }; // mode is not persisted
  $("mask-dilate").onclick = () => maskOp("dilate");
  $("mask-erode").onclick = () => maskOp("erode");
  $("mask-clear").onclick = () => maskOp("clear");
  $("seg-run").onclick = () => openSegDialog();
  $("btn-upscale").onclick = () => openUpscaleDialog();
  $("btn-resize").onclick = () => openResizeDialog();
  $("btn-adjust").onclick = () => openAdjustDialog();
  $("rotation").onchange = () => { onUserFieldChange("rotation"); scheduleSaveUiState(0); };
  $("zoom-in").onclick = () => zoomCenter(1.25);
  $("zoom-out").onclick = () => zoomCenter(0.8);
  $("zoom-fit").onclick = () => viewFit();
}

// Phase 4 wiring: model configs, LoRAs, presets
function wireConfig() {
  $("cfg-create").onclick = createConfig;
  $("cfg-edit").onclick = () => {
    const cur = currentEntry();
    if (cur) openConfigDialog(cur);
  };
  $("cfg-delete").onclick = deleteConfig;
  $("lora-add").onclick = () => {
    const row = loraRow("", 0.8, mainLoraChange);
    $("loras").append(row);
    row.querySelector(".lora-name").open();
  };
  $("lora-manage").onclick = openLoraManage;
  $("preset-manage").onclick = openPresetManage;
  $("style-add").onclick = () => {
    const row = styleRow("", onStylesChanged);
    $("styles").append(row);
    row.querySelector(".style-name").open();
    onStylesChanged();
  };
  $("style-manage").onclick = openStyleManage;
  // applying a preset keeps it selected (applyPreset); it clears on its own
  // once the user edits one of the fields the preset covers
  $("preset").onchange = (e) => applyPreset(e.target.value);
}

// ---------------- PNG drag&drop import (prompt / negative prompt) ----------------
// Shared upload path for BOTH drop targets (the canvas and the prompt
// fields): the PNG becomes a canvas entity AND a thumbnail. The upload is
// what the canvas shows, so it gets a thumbnail (selected, like the crop
// is): restorable via the strip after a generation puts a result on the
// canvas, and pinnable like any other thumbnail. The entity is pinned
// server-side (like a crop), so it survives thumbnail switches until the
// next generation releases it along with the client's unpinned upload
// thumbnail. The upload thumbnail is REPLACED only when it is the entity
// the canvas shows (a strip-dropped pinned upload sitting last in the strip
// keeps its thumbnail and gets a new entry appended instead); ?replace=
// retires the superseded server entity (transferring its user pin). Any
// other canvas content (a result, a crop, a source snapshot) keeps its
// thumbnail and gets a new one appended. Returns the new entity id.
async function uploadPngToCanvas(file) {
  const last = state.thumbs[state.thumbs.length - 1];
  const replace = last?.upload && last.image_id === currentEntityId
    ? last.image_id : null;
  const up = await fetch(
    "/api/canvas/upload" +
    (replace ? `?replace=${encodeURIComponent(replace)}` : ""),
    { method: "POST", body: await file.arrayBuffer() });
  if (!up.ok) throw new Error(`canvas upload: ${up.status}`);
  const { image_id } = await up.json();
  const url = `/api/canvas/image.png?id=${encodeURIComponent(image_id)}`;
  if (replace) {
    last.image_id = image_id; // re-point it at the new entity
    last.url = url; // last.pinned carries over (transferred server-side)
  } else {
    state.thumbs.push({ image_id, upload: true, url });
  }
  state.currentThumb = state.thumbs.length - 1; // the canvas shows it
  currentEntityId = image_id;
  renderThumbs();
  return image_id;
}

// Dropping a PNG onto the prompt or negative-prompt field sets the image on
// the canvas (thumbnail included, exactly like dropping on the canvas) and
// applies its embedded metadata to the controls. Without metadata, only the
// width/height come from the image dimensions.
async function importPng(file) {
  try {
    const metaRes = await fetch("/api/png-meta", { method: "POST", body: await file.arrayBuffer() });
    if (!metaRes.ok) {
      const j = await metaRes.json().catch(() => null);
      throw new Error(j?.error || `png-meta: ${metaRes.status}`);
    }
    const { meta, width, height } = await metaRes.json();
    await uploadPngToCanvas(file); // the upload becomes the displayed entity
    const note = await applyPngMeta(meta, width, height);
    viewRefresh();
    // a note (checkpoint not found: kept the selection or replaced it by
    // family) is the more important message, shown as an error
    if (note) setStatus(note, true);
    else
      setStatus(meta ? `Imported ${file.name} (metadata applied)` : `Loaded ${file.name} onto the canvas (no metadata)`);
  } catch (e) {
    setStatus(`PNG import failed: ${e.message}`, true);
  }
}

async function applyPngMeta(meta, width, height) {
  // importing replaces the form with the image's settings, so any active
  // preset no longer describes it
  clearActivePreset();
  if (!meta) {
    $("width").value = width;
    $("height").value = height;
    scheduleSaveUiState();
    return;
  }
  // Importing a fresh image replaces the current LoRA/style selection: clear
  // whatever was previously chosen first, so a prompt that resolves to no
  // LoRAs/styles doesn't silently keep the user's old picks in the UI.
  renderMainLoras([]);
  renderMainStyles([]);
  if (meta.prompt !== undefined && meta.prompt !== null) $("prompt").value = meta.prompt;
  if (meta.negative_prompt !== undefined && meta.negative_prompt !== null) $("negative").value = meta.negative_prompt;
  updatePromptTokens(); // imported metadata may have set the prompt
  for (const id of ["steps", "cfg", "seed", "width", "height", "denoise"]) {
    if (meta[id] !== undefined && meta[id] !== null) $(id).value = meta[id];
  }
  // the source rotation round-trips through the PNG (absent = leave as-is)
  if (meta.rotation !== undefined && meta.rotation !== null)
    $("rotation").value = String(meta.rotation);
  // the outpaint source placement (written only for a non-centered outpaint
  // job): restore the source position in the target overlay
  if (Array.isArray(meta.outpaint_placement) &&
      meta.outpaint_placement.length === 2) {
    const [px, py] = meta.outpaint_placement.map(Number);
    if (Number.isFinite(px) && Number.isFinite(py)) {
      state.outpaintPlacement = { x: px, y: py };
      viewRedraw();
      scheduleSaveUiState();
    }
  }
  for (const id of ["sampler", "scheduler"]) {
    const sel = $(id);
    if (meta[id] && [...sel.options].some((o) => o.value === meta[id])) sel.value = meta[id];
  }
  // The configuration the import ends up selecting: the server resolves it
  // into meta.config_id (imagagen PNGs record the configuration NAME; for
  // A1111/Forge PNGs it scores the configurations of the image's checkpoint
  // by LoRA match, so "checkpoint + DMD2@0.7" wins over a bare-checkpoint
  // one). Without a config_id (no model in the metadata, server-side match
  // failed), fall back to a plain model name/id match, else keep the current
  // configuration. That configuration's LoRAs were baked into the image at
  // generation time (always prepended to the UI selection), so they are
  // dropped from the metadata list before the remaining LoRAs are applied --
  // otherwise they would load twice (once via the config, once via the UI).
  let matchedEntry = meta.config_id
    ? state.entries.find((e) => e.id === meta.config_id) || null
    : meta.model
      ? state.entries.find((e) => e.name === meta.model || e.id === meta.model) ||
        null
      : null;
  // meta.model_missing (set by /api/png-meta): the recorded checkpoint is
  // not selectable here -- its file is gone or in another folder layout
  // (an import from another install). Fall back on the image's family:
  // keep the current configuration when its family matches the image's
  // (meta.model_family, written by imagagen PNGs and derived server-side
  // from the model path for older imagagen PNGs), else select the first
  // configuration of the image's family. Without any family info (foreign
  // images), assume the current model's family, i.e. keep it selected.
  // A plain name/id match (matchedEntry above) found the configuration
  // already, so no note applies then.
  let importNote = null;
  if (!matchedEntry && meta.model_missing) {
    const current = currentEntry();
    const fam = meta.model_family || (current ? current.family : null);
    const alt = current && current.family === fam
      ? current
      : state.entries.find((e) => e.family === fam) || null;
    if (alt && alt !== current) {
      matchedEntry = alt;
      importNote = `Checkpoint not found, selected "${alt.name}" (family ${fam})`;
    } else {
      importNote = "Checkpoint not found, retaining selected checkpoint";
    }
  }
  const targetEntry = matchedEntry || currentEntry();
  if (meta.loras?.length || meta.disabled_loras?.length) {
    let loras = parseMetaLoras(meta.loras || []);
    // the Disabled LoRAs metadata line: restored as disabled rows
    let off = parseMetaLoras(meta.disabled_loras || [])
      .map(([n, w]) => [n, w, false]);
    if (targetEntry) {
      // match on name AND weight (a user may have added a config LoRA at
      // another weight in the UI; only the config-provided copy is removed)
      const configLoras = new Set(
        [...(targetEntry.t2i?.loras || []), ...(targetEntry.i2i?.loras || [])]
          .map((l) => `${l.name}@${l.weight}`)
      );
      loras = loras.filter(([name, weight]) => !configLoras.has(`${name}@${weight}`));
      off = off.filter(([name, weight]) => !configLoras.has(`${name}@${weight}`));
    }
    renderMainLoras([...loras, ...off]);
  }
  // styles travel as name + actual contents; the server registers missing
  // ones as in-memory "Session" temporaries (not written to styles.csv)
  if (meta.styles?.length) {
    // the enabled flag (default: enabled) restores each row's on/off state
    renderMainStyles(meta.styles.map((s) => [s.name, s.enabled !== false]));
    try {
      const r = await api("/api/styles/temp", {
        styles: meta.styles.map((s) => ({
          name: s.name,
          prompt: s.prompt || "",
          negative_prompt: s.negative_prompt || "",
        })),
      });
      state.styles = r.styles;
      renderMainStyles(getAllStyles()); // options now include the temporaries
    } catch (e) {
      console.error("styles/temp:", e);
    }
  }
  // soft inpainting (Forge extra parameters) round-trips through the PNG,
  // but is NOT imported: the enabled flag and the option values are
  // model-configuration settings (i2i section, every family), not
  // importable UI fields (cf. the SAG block below)
  // self attention guidance (Forge SAG extra parameters) round-trips
  // through the PNG under the extension's raw snake_case keys, but is NOT
  // imported: the enabled flag and the option values are model-configuration
  // settings (per direction, SDXL only), not importable UI fields
  // switch to the image's model (see matchedEntry above); awaited so the
  // "loading ..." status is finished before the caller sets the import
  // status (an un-awaited selectModel would clear it afterwards)
  if (matchedEntry) {
    $("model").value = matchedEntry.id;
    await selectModel(matchedEntry.id);
    // same follow-up work as the model dropdown's onchange: the sampler
    // lists, family-specific controls and the LoRA list all follow the
    // model's family (an import can land on another family's model)
    refreshSamplers();
    applyFamilyControls();
    refreshLoras();
  }
  scheduleSaveUiState();
  return importNote;
}

// meta LoRAs travel as "name@weight" strings (A1111/Forge format)
function parseMetaLoras(items) {
  return (items || []).map((s) => {
    const m = String(s).match(/^(.*)@(-?\d+(?:\.\d+)?)$/);
    return m ? [m[1], parseFloat(m[2])] : [String(s), 1];
  });
}

// Dropping a PNG directly on the canvas just sets the image there --
// applying metadata is what dropping on the prompt fields is for (both go
// through uploadPngToCanvas, so both register the thumbnail).
function wireCanvasDrop() {
  const holder = $("canvas-holder");
  holder.addEventListener("dragover", (e) => {
    if (!(e.dataTransfer?.types || []).includes("Files")) return;
    e.preventDefault();
    holder.classList.add("drop");
  });
  holder.addEventListener("dragleave", () => holder.classList.remove("drop"));
  holder.addEventListener("drop", async (e) => {
    e.preventDefault();
    holder.classList.remove("drop");
    const files = [...(e.dataTransfer?.files || [])];
    const file = files.find((f) => f.type === "image/png" || /\.png$/i.test(f.name));
    if (!file) {
      setStatus("Drop a PNG file");
      return;
    }
    try {
      await uploadPngToCanvas(file);
      viewRefresh();
      setStatus(`Loaded ${file.name} onto the canvas`);
    } catch (err) {
      setStatus(`Canvas drop failed: ${err.message}`, true);
    }
  });
}

// The thumbnail strip is a dropzone too: dropping a PNG there registers it as
// a PINNED canvas entity (a permanent thumbnail) without touching the canvas
// — the strip's own "Pin thumbnail" checkbox semantics, applied at import
// time. The strip stays a drop target while empty (no `hidden`, just a thin
// dashed placeholder), so the first thumbnail can be dropped in too.
function wireThumbsDrop() {
  const strip = $("thumbs");
  strip.addEventListener("dragover", (e) => {
    if (!(e.dataTransfer?.types || []).includes("Files")) return;
    e.preventDefault();
    strip.classList.add("drop");
  });
  strip.addEventListener("dragleave", () => strip.classList.remove("drop"));
  strip.addEventListener("drop", async (e) => {
    e.preventDefault();
    strip.classList.remove("drop");
    const files = [...(e.dataTransfer?.files || [])];
    const file = files.find((f) => f.type === "image/png" || /\.png$/i.test(f.name));
    if (!file) {
      setStatus("Drop a PNG file");
      return;
    }
    try {
      const r = await fetch("/api/canvas/import-pin", { method: "POST", body: await file.arrayBuffer() });
      if (!r.ok) throw new Error(`import-pin: ${r.status}`);
      const { image_id } = await r.json();
      // pinned from the start; NOT selected — the canvas still shows its own
      // image, so the current thumbnail highlight is cleared
      state.thumbs.push({ image_id, upload: true, pinned: true,
                          url: `/api/canvas/image.png?id=${encodeURIComponent(image_id)}` });
      state.currentThumb = -1;
      renderThumbs();
      setStatus(`Added ${file.name} as a pinned thumbnail`);
    } catch (err) {
      setStatus(`Thumbnail drop failed: ${err.message}`, true);
    }
  });
}

// Dropping a .json parameters file (the CTRL+click save output) onto the
// prompt fields applies its settings exactly like a PNG metadata import,
// but leaves the canvas untouched (no image to upload).
async function importJson(file) {
  try {
    const text = await file.text();
    const metaRes = await fetch("/api/png-meta", { method: "POST", body: text });
    if (!metaRes.ok) {
      const j = await metaRes.json().catch(() => null);
      throw new Error(j?.error || `png-meta: ${metaRes.status}`);
    }
    const { meta, width, height } = await metaRes.json();
    const note = await applyPngMeta(meta, width, height);
    viewRefresh();
    if (note) setStatus(note, true);
    else setStatus(`Imported parameters from ${file.name}`);
  } catch (e) {
    setStatus(`Parameters import failed: ${e.message}`, true);
  }
}

function wirePromptDrop() {
  for (const id of ["prompt", "negative"]) {
    const t = $(id);
    t.addEventListener("dragover", (e) => {
      if (!(e.dataTransfer?.types || []).includes("Files")) return;
      e.preventDefault(); // needed to allow the drop
      t.classList.add("drop");
    });
    t.addEventListener("dragleave", () => t.classList.remove("drop"));
    t.addEventListener("drop", (e) => {
      e.preventDefault();
      t.classList.remove("drop");
      const files = [...(e.dataTransfer?.files || [])];
      const png = files.find((f) => f.type === "image/png" || /\.png$/i.test(f.name));
      if (png) {
        importPng(png);
        return;
      }
      const json = files.find((f) => f.type === "application/json" || /\.json$/i.test(f.name));
      if (json) {
        importJson(json);
        return;
      }
      setStatus("Drop a PNG or JSON file");
    });
  }
}

// ---------------- UI state persistence (ui-state.json) ----------------
function readUiState() {
  return {
    model: $("model").value || null,
    prompt: $("prompt").value,
    negative_prompt: $("negative").value,
    width: parseInt($("width").value, 10),
    height: parseInt($("height").value, 10),
    rotation: parseInt($("rotation").value, 10),
    steps: parseInt($("steps").value, 10),
    cfg: parseFloat($("cfg").value),
    seed: parseInt($("seed").value, 10),
    batch: parseInt($("batch").value, 10),
    sampler: $("sampler").value || null,
    scheduler: $("scheduler").value || null,
    // mode is intentionally not persisted: the UI always opens in
    // "generate" mode since there is nothing to inpaint yet
    denoise: parseFloat($("denoise").value),
    mask_padding: parseInt($("mask-padding").value, 10) || 0,
    oversample: parseFloat($("oversample").value) || 1,
    placement: [state.outpaintPlacement.x, state.outpaintPlacement.y],
    // soft inpainting (enable flag + options) and self attention guidance
    // are model configuration settings, not persisted here
    loras: getLoras().filter((x) => x[2]).map(([n, w]) => [n, w]),
    disabled_loras: getLoras().filter((x) => !x[2]).map(([n, w]) => [n, w]),
    // the activation tags the tag row switched off (the LoRAs' remaining
    // tags still apply); a tag of a LoRA that is gone is simply inert
    disabled_activation_tags: state.disabledActivationTags,
    styles: getStyles(),
    disabled_styles: getAllStyles().filter((x) => !x[1]).map((x) => x[0]),
    // preset is not persisted either: the dropdown always starts at "—"
    seg_model: state.segModel,
    seg_classes: state.segClasses,
    seg_threshold: state.segThreshold,
    seg_feather: state.segFeather,
    // the checked reference thumbnail (the server drops it when the
    // entity no longer exists)
    reference_image_id: state.referenceImageId || null,
    reference_sections: Array.isArray(state.referenceSections)
      ? state.referenceSections : null,
    // canvas tools: current tool + per-tool remembered settings
    tools: { current: Tools.current, ...Tools.state },
    // last-used Upscale dialog settings (snake_case keys match the
    // server's UpscaleSettings model / the /api/upscale body)
    upscale: {
      upscaler: state.upscale.upscaler, mode: state.upscale.mode,
      scale: state.upscale.scale, max_side_length: state.upscale.maxSide,
      tile: state.upscale.tile, tile_overlap: state.upscale.tileOverlap,
      target_width: state.upscale.targetW,
      target_height: state.upscale.targetH,
    },
    // last-used Resize dialog settings (snake_case keys match the
    // server's ResizeSettings model / the /api/resize body)
    resize: {
      width: state.resize.width, height: state.resize.height,
      scaling: state.resize.scaling, color: state.resize.color,
      auto_color: state.resize.autoColor, offset: state.resize.offset,
    },
    // last-used Adjust dialog settings (keys match the server's
    // AdjustSettings model / the /api/adjust body)
    adjust: {
      brightness: state.adjust.brightness, contrast: state.adjust.contrast,
      saturation: state.adjust.saturation,
      temperature: state.adjust.temperature,
    },
    // sidebar (control panel) width set by dragging its right border
    sidebar_width: Math.round($("controls").getBoundingClientRect().width),
  };
}

function applyUiState(st) {
  if (!st) return;
  const fields = [
    ["prompt", "prompt"],
    ["negative", "negative_prompt"],
    ["width", "width"],
    ["height", "height"],
    ["steps", "steps"],
    ["cfg", "cfg"],
    ["seed", "seed"],
    ["batch", "batch"],
    ["rotation", "rotation"],
    ["sampler", "sampler"],
    ["scheduler", "scheduler"],
    ["denoise", "denoise"],
    ["mask-padding", "mask_padding"],
    ["oversample", "oversample"],
  ];
  for (const [elm, key] of fields) {
    if (st[key] !== undefined && st[key] !== null) $(elm).value = st[key];
  }
  renderMainLoras([
    ...(st.loras || []).map((x) => [x[0], x[1], true]),
    ...(st.disabled_loras || []).map((x) => [x[0], x[1], false]),
  ]);
  renderMainStyles([
    ...(st.styles || []).map((n) => [n, true]),
    ...(st.disabled_styles || []).map((n) => [n, false]),
  ]);
  // display-only restore: the model itself is NOT preloaded (it loads
  // lazily on the next generation, matching the registry design)
  if (st.model) $("model").value = st.model;
  // person mask generation: model, class selection, threshold and feather
  // all live in JS state (the dialog reads them, the save writes them back)
  if (Array.isArray(st.seg_classes)) state.segClasses = st.seg_classes;
  if (typeof st.seg_model === "string") state.segModel = st.seg_model;
  if (Number.isFinite(st.seg_threshold)) state.segThreshold = st.seg_threshold;
  if (Number.isFinite(st.seg_feather)) state.segFeather = st.seg_feather;
  // reference image: the checked thumbnail id (restoreQueueThumbs renders
  // the strip afterwards; renderThumbs re-checks the matching thumb)
  if (st.reference_image_id) state.referenceImageId = st.reference_image_id;
  if (Array.isArray(st.reference_sections))
    state.referenceSections = st.reference_sections;
  if (Array.isArray(st.disabled_activation_tags))
    state.disabledActivationTags = st.disabled_activation_tags;
  if (state.referenceImageId) fetchReferencePreview(); // renders the tag row
  // outpaint source placement: [px, py] normalized (null-guarded like the
  // tool settings); the canvas overlay re-renders on the next viewRedraw
  if (Array.isArray(st.placement) && st.placement.length === 2 &&
      Number.isFinite(st.placement[0]) && Number.isFinite(st.placement[1])) {
    state.outpaintPlacement = { x: st.placement[0], y: st.placement[1] };
    viewRedraw();
  }
  // soft inpainting and self attention guidance (enable flags + options)
  // are model configuration settings, not persisted in the ui-state
  // sidebar width set by dragging its right border
  if (typeof st.sidebar_width === "number") $("controls").style.width = `${st.sidebar_width}px`;
  // canvas tools: current tool + per-tool remembered settings. Nulls are
  // skipped like the sidebar fields above: the server's ToolSettings model
  // serves color:null until a colour was ever POSTed, and a null would
  // clobber the JS default (#ffffff) -- strokes would then paint with the
  // canvas default fill (black) while the swatch shows white
  if (st.tools) {
    for (const [t, saved] of Object.entries(st.tools)) {
      if (Tools.state[t] && saved && typeof saved === "object") {
        for (const [k, v] of Object.entries(saved))
          if (v !== null && v !== undefined && k in Tools.state[t])
            Tools.state[t][k] = v;
      }
    }
    if (TOOLS.includes(st.tools.current)) Tools.current = st.tools.current;
    syncToolbar();
  }
  // Upscale dialog: the server already validated the values (limits match
  // the dialog's own checks); the upscaler id is re-checked against
  // /api/upscalers when the dialog opens, like the state default
  if (st.upscale && typeof st.upscale === "object") {
    const su = state.upscale, us = st.upscale;
    if (typeof us.upscaler === "string") su.upscaler = us.upscaler;
    if (us.mode === "scale" || us.mode === "size") su.mode = us.mode;
    if (Number.isFinite(us.scale)) su.scale = us.scale;
    if (Number.isInteger(us.max_side_length)) su.maxSide = us.max_side_length;
    if (Number.isInteger(us.tile)) su.tile = us.tile;
    if (Number.isInteger(us.tile_overlap)) su.tileOverlap = us.tile_overlap;
    if (Number.isInteger(us.target_width)) su.targetW = us.target_width;
    if (Number.isInteger(us.target_height)) su.targetH = us.target_height;
  }
  // Resize dialog: same pattern, width/height 0 means "use canvas size"
  if (st.resize && typeof st.resize === "object") {
    const sr = state.resize, rs = st.resize;
    if (Number.isInteger(rs.width)) sr.width = rs.width;
    if (Number.isInteger(rs.height)) sr.height = rs.height;
    if (rs.scaling === "cover" || rs.scaling === "fit") sr.scaling = rs.scaling;
    if (typeof rs.color === "string") sr.color = rs.color;
    if (typeof rs.auto_color === "boolean") sr.autoColor = rs.auto_color;
    if (Number.isInteger(rs.offset)) sr.offset = rs.offset;
  }
  // Adjust dialog: four plain numbers, same pattern as the knobs above
  // (the server's AdjustSettings model re-checks the ranges)
  if (st.adjust && typeof st.adjust === "object") {
    const sa = state.adjust, adj = st.adjust;
    if (Number.isFinite(adj.brightness)) sa.brightness = adj.brightness;
    if (Number.isFinite(adj.contrast)) sa.contrast = adj.contrast;
    if (Number.isFinite(adj.saturation)) sa.saturation = adj.saturation;
    if (Number.isFinite(adj.temperature)) sa.temperature = adj.temperature;
  }
}

let saveTimer = null;
function saveUiState() {
  return api("/api/ui-state", readUiState()).catch(() => {});
}
function scheduleSaveUiState(delay = 500) {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveUiState, delay);
}

// populate the form from the server, then apply the persisted state
async function init() {
  let m = { models: [], current: null };
  let s = { samplers: [], schedulers: [] };
  let u = null;
  let pr = { presets: [] };
  let lr = { loras: [] };
  let sy = { styles: [] };
  let sm = { models: [] };
  let q = { jobs: [] };
  try {
    [m, s, u, pr, lr, sy, sm, q] = await Promise.all([
      fetch("/api/models").then((r) => r.json()),
      fetch("/api/samplers").then((r) => r.json()),
      fetch("/api/ui-state").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/presets").then((r) => r.json()),
      fetch("/api/loras").then((r) => r.json()),
      fetch("/api/styles").then((r) => (r.ok ? r.json() : { styles: [] })),
      fetch("/api/segmentation/models").then((r) => (r.ok ? r.json() : { models: [] })),
      fetch("/api/queue").then((r) => (r.ok ? r.json() : null)),
    ]);
  } catch (e) {
    console.error("init:", e);
    return;
  }
  state.segModels = sm.models;
  state.entries = m.models;
  state.samplers = s.samplers;
  state.schedulers = s.schedulers;
  state.presets = pr.presets;
  state.loras = lr.loras;  // lora names (str) from /api/loras
  state.lorasByFamily = lr.by_family || null;  // family -> names (/api/loras)
  state.loraSettings = lr.settings || {};  // name -> settings (file .jsons)
  state.styles = sy.styles;
  // the preset and model fields are searchable comboboxes (makeCombobox):
  // build them first so the .value / setOptions below work, then feed options
  const sel = makeCombobox($("model"), [], {});
  makeCombobox($("preset"), [], { placeholder: "—" });
  sel.setOptions(modelOptions(m.models));
  if (m.current && m.models.some((x) => x.id === m.current)) sel.value = m.current;
  for (const id of ["sampler", "scheduler"]) {
    const s2 = $(id);
    s2.innerHTML = "";
    s2.append(opt("", "Model default"));
    (id === "sampler" ? s.samplers : s.schedulers).forEach((n) => s2.append(opt(n, n)));
  }
  fillPresetSelect($("preset"));
  applyUiState(u && u.state);
  restoreQueueThumbs(q); // thumbnails are not persisted; pull the server's jobs
  syncMode();
  await refreshSamplers(); // family-correct sampler lists for the selected model
  applyFamilyControls(); // family-specific main-form controls
  await refreshLoras(); // family-correct LoRA list for the selected model
  updatePromptTokens(); // the restored prompt may be non-empty
}

// ---------------- WebSocket ----------------
// Job ids whose terminal event (done / job_interrupted) already arrived.
// A job can settle before the /api/generate POST response reaches us
// (fast failures), so generate() checks this before flipping the button.
const finishedJobs = new Set();
// the server_id reported by the last /api/generate response (null until
// the first generate); every server restart changes it
let lastServerId = null;
// true while the status line shows an error: "done" must not wipe it
let statusIsError = false;
let ws = null;
// escalating delay between reconnect attempts; reset on a successful open
let wsRetryDelay = 1000;
function connectWS() {
  ws = new WebSocket(`ws://${location.host}/api/ws`);
  ws.onopen = () => { wsRetryDelay = 1000; };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    switch (msg.type) {
      case "status":
        setStatus(msg.message);
        break;
      case "progress":
        $("progress-fill").style.width = `${Math.round(msg.fraction * 100)}%`;
        $("progress-label").textContent = msg.message;
        break;
      case "phase":
        // "Encoding prompt…" / "Inpainting @ 1024x1280…" goes to the STATUS
        // line: the progress label belongs to the step counter. An error
        // that surfaced mid-batch keeps the line (a later phase event from
        // another task of the same batch must not hide it).
        if (!statusIsError) setStatus(msg.message);
        break;
      case "source_image":
        // canvas snapshot at submit time (inpaint, or generate on a
        // non-empty canvas), shown before any result arrives; the id lets
        // it be restored as a live canvas entity -- and names the entity
        // the canvas keeps displaying (re-adopt it: the client may not
        // have seen this id, e.g. a canvas set outside its own flows)
        if (msg.image_id) currentEntityId = msg.image_id;
        state.thumbs.unshift({ source: true, url: msg.url, image_id: msg.image_id,
                            seed: msg.seed }); // null: no seed in its metadata
        renderThumbs();
        break;
      case "image":
        state.thumbs.push({ job: msg.job, index: msg.index, url: msg.url, seed: msg.seed,
                            image_id: msg.image_id });
        if (state.currentThumb === -1) {
          // highlight whatever is currently on the canvas: a source
          // thumbnail exists exactly when the canvas keeps its image (no
          // auto-set), otherwise the empty canvas got the first result
          // auto-set
          state.currentThumb = state.thumbs[0].source
            ? 0
            : state.thumbs.length - 1;
        }
        renderThumbs();
        break;
      case "canvas_set":
        // the canvas auto-set to a fresh result entity: viewRefresh resets
        // the local history stacks with the new state
        currentEntityId = `job:${msg.job}:${msg.index}`;
        viewRefresh();
        break;
      case "done":
        finishedJobs.add(msg.job);
        setGenerating(false);
        // the batch summary ("Completed 4 images in 32.4s") replaces the
        // cleared status line; an error that ended the batch stays shown
        if (!statusIsError) setStatus(msg.message || "");
        break;
      case "job_interrupted":
        finishedJobs.add(msg.job);
        setGenerating(false);
        setStatus("Interrupted (partial images discarded)");
        break;
      case "error":
        statusIsError = true;
        setStatus(`Error: ${msg.message}`, true);
        break;
    }
  };
  ws.onclose = () => {
    // Back off (1s -> 2s -> ... -> 10s cap) while the server is down: a
    // steady 1/s retry loop piles up half-dead connection attempts that
    // the browser queues behind its per-origin connection limit, which
    // can delay the next successful connect by tens of seconds.
    setTimeout(connectWS, wsRetryDelay);
    wsRetryDelay = Math.min(wsRetryDelay * 2, 10000);
  };
}

// ---------------- events ----------------
$("btn-generate").onclick = generate;
$("btn-save").onclick = async (e) => {
  // SHIFT+click saves the generation parameters as a .json sidecar
  // instead of the PNG (the hotkeys pass the flag explicitly: CTRL+S
  // saves the image, CTRL+SHIFT+S the parameters).
  const saveJson = Boolean(e && e.shiftKey);
  try {
    await forceSync(); // the server saves ITS copy
    const r = await api("/api/save", { prompt: $("prompt").value, save_json: saveJson });
    setStatus(`Saved ${r.path}`);
  } catch (e) {
    setStatus(`Save failed: ${e.message}`, true);
  }
};
// the JSON button right of the negative prompt: snapshot the CURRENT UI
// settings (not the selected thumbnail's PNG metadata) as a .json
// parameters file, same format as the SHIFT+click save sidecar
$("btn-save-params").onclick = async () => {
  try {
    const r = await api("/api/save-params", buildGenerateBody());
    setStatus(`Saved ${r.path}`);
  } catch (e) {
    setStatus(`Save failed: ${e.message}`, true);
  }
};
// the server is best-effort caught up before the tab goes: the 2 s idle
// sync is the real safety net (the browser often kills large requests on
// exit, and keepalive POSTs are size-limited)
window.addEventListener("beforeunload", () => {
  if (!canvasDirty || !view.has) return;
  Promise.all([blobP(view.base), blobP(view.maskValues)])
    .then(([img, mask]) => {
      const fd = new FormData();
      fd.append("image", img, "canvas.png");
      fd.append("mask", mask, "mask.png");
      fetch("/api/canvas/sync", { method: "POST", body: fd, keepalive: true });
    });
});
function currentUndoTarget() {
  if (Tools.current === "mask") return "mask";
  // a floating selection owns the draw stack's target: its edits live on
  // its own history (canvas.js), the canvas underneath stays untouched
  return view.sel ? "sel" : "draw";
}
$("btn-undo").onclick = async () => {
  const t = currentUndoTarget();
  try {
    await undoStep(t); // canvas.js: local stack, no round trip
  } catch (e) {
    setStatus(`Undo failed: ${e.message}`, true);
  }
};
$("btn-redo").onclick = async () => {
  const t = currentUndoTarget();
  try {
    await redoStep(t); // canvas.js: local stack, no round trip
  } catch (e) {
    setStatus(`Redo failed: ${e.message}`, true);
  }
};
$("model").onchange = (e) => {
  onUserFieldChange("model_config_name"); // a preset that pins the config is no longer active
  selectModel(e.target.value);
  refreshSamplers(); // sampler lists follow the model's family
  applyFamilyControls(); // family-specific main-form controls
  refreshLoras(); // LoRA list follows the model's family
  scheduleSaveUiState(0);
};

// left/right keys switch between thumbnail variants (when not typing)
document.addEventListener("keydown", (e) => {
  const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "");
  if (typing || state.thumbs.length === 0) return;
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  e.preventDefault();
  const d = e.key === "ArrowRight" ? 1 : -1;
  const next = (state.currentThumb + d + state.thumbs.length) % state.thumbs.length;
  const t = state.thumbs[next];
  restoreThumb(t).then(() => {
    state.currentThumb = next;
    renderThumbs();
    viewRefresh();
  });
});

// ---------------- ESC clears the field focus ----------------
// The canvas hotkeys are live only while no form field has focus (the
// handlers below check activeElement), so ESC on a main-form field (prompt,
// seed, combobox, slider, ...) clears that focus and the canvas is live
// again without having to click it. Runs in the CAPTURE phase, i.e. before
// the field's own keydown handlers: a combobox whose list is OPEN swallows
// the FIRST ESC (it only closes the list), the next one blurs. Fields inside
// a dialog are left to the dialog's own ESC handling (ESC closes it).
// escBlurFlag marks the event whose focus the blur cleared, so the hotkey
// handlers below -- which after the blur see "not typing" -- do not also
// abort an in-flight crop rectangle or discard the floating selection.
let escBlurFlag = false;
document.addEventListener("keydown", (e) => {
  escBlurFlag = false;
  if (e.key !== "Escape") return;
  const el = document.activeElement;
  if (!el || !/INPUT|TEXTAREA|SELECT/.test(el.tagName)) return;
  if (el.closest("#dialog")) return;
  const box = el.closest(".combobox");
  if (box && box.querySelector(".combo-list.open")) return;
  el.blur();
  escBlurFlag = true;
}, true);

// D / S / C / M / P / Y / E switch tools (draw, smudge, clone, mask, crop,
// copy, paste), N / K / R act on the mask, T opens the segment dialog, U
// opens the upscale dialog, F
// fits the image, CTRL+S saves the image, CTRL+SHIFT+S saves the
// generation parameters as .json, CTRL+G generates and CTRL+Z / CTRL+Y
// undo / redo; ENTER applies a floating
// selection and ESC aborts an in-flight rectangle or discards the selection
// (all when not typing in a field; ESC on a focused field only clears that
// focus -- see the ESC handler above);
// SHIFT (clone tool, a source set) makes the source follow the cursor
// until it is released
document.addEventListener("keydown", (e) => {
  const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "");
  if (typing) return;
  if (e.key === "Escape" && escBlurFlag) return; // ESC only cleared a focus
  if (e.ctrlKey && (e.key === "z" || e.key === "Z")) {
    e.preventDefault();
    $("btn-undo").onclick();
    return;
  }
  if (e.ctrlKey && (e.key === "y" || e.key === "Y")) {
    e.preventDefault();
    $("btn-redo").onclick();
    return;
  }
  if (e.ctrlKey && !e.shiftKey && (e.key === "s" || e.key === "S")) {
    e.preventDefault(); // keep the browser's save dialog from popping up
    $("btn-save").onclick();
    return;
  }
  if (e.ctrlKey && e.shiftKey && (e.key === "s" || e.key === "S")) {
    e.preventDefault(); // Chrome: "Save all as" dialog
    $("btn-save").onclick({ shiftKey: true });
    return;
  }
  if (e.ctrlKey && !e.shiftKey && (e.key === "g" || e.key === "G")) {
    e.preventDefault();
    $("btn-generate").onclick();
    return;
  }
  // the plain-letter hotkeys are unmodified: anything else with CTRL / META /
  // ALT belongs to the browser (CTRL+Z/Y/S/G were handled above)
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "d" || e.key === "D") switchTool("brush");
  else if (e.key === "m" || e.key === "M") switchTool("mask");
  else if (e.key === "c" || e.key === "C") switchTool("clone");
  else if (e.key === "s" || e.key === "S") switchTool("smudge");
  else if (e.key === "p" || e.key === "P") switchTool("crop");
  else if (e.key === "y" || e.key === "Y") switchTool("copy");
  else if (e.key === "e" || e.key === "E") switchTool("paste");
  else if (e.key === "n" || e.key === "N") $("mask-dilate").onclick();
  else if (e.key === "k" || e.key === "K") $("mask-erode").onclick();
  else if (e.key === "r" || e.key === "R") $("mask-clear").onclick();
  else if ((e.key === "t" || e.key === "T") && $("dialog").hidden) $("seg-run").onclick(); // guarded: while a dialog is open T must not re-open / reset it
  else if ((e.key === "u" || e.key === "U") && $("dialog").hidden) $("btn-upscale").onclick(); // guarded: same for the Upscale dialog
  else if ((e.key === "i" || e.key === "I") && $("dialog").hidden) $("btn-resize").onclick(); // guarded: same for the Resize dialog
  else if ((e.key === "a" || e.key === "A") && $("dialog").hidden) $("btn-adjust").onclick(); // guarded: same for the Adjust dialog
  else if (e.key === "f" || e.key === "F") viewFit();
  // Esc aborts an in-flight rectangle first, else discards the floating
  // selection; Enter applies it (both only while no dialog is open)
  else if (e.key === "Escape" && view.crop) abortCrop();
  else if (e.key === "Escape" && view.sel && $("dialog").hidden) cancelSelection();
  else if (e.key === "Enter" && view.sel && $("dialog").hidden) commitSelection();
  else if (e.key === "Shift") cloneGestureStart();
});
document.addEventListener("keyup", (e) => {
  if (e.key === "Shift") cloneGestureEnd();
});

// Highlight the canvas border with the focus color while the tool hotkeys
// are live — i.e. no input/select/textarea has focus (the exact condition
// the hotkey handlers above check). The hover preview overlay mimics the
// canvas border, so it gets the same class.
const syncHotkeyBorder = () => {
  const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "");
  for (const id of ["canvas", "thumb-preview"])
    $(id).classList.toggle("hotkeys", !typing);
};
// focusout fires before activeElement moves to the next field, so re-check
// after the focus machinery settled; debounce 100ms so combo-box selections
// (which blur/refocus the input mid-pick) don't flash the border
let hotkeyBorderTimer = 0;
const applyHotkeyBorder = () => {
  const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "");
  for (const id of ["canvas", "thumb-preview"])
    $(id).classList.toggle("hotkeys", !typing);
};
for (const ev of ["focusin", "focusout"])
  document.addEventListener(ev, () => {
    clearTimeout(hotkeyBorderTimer);
    hotkeyBorderTimer = setTimeout(applyHotkeyBorder, 100);
  });
applyHotkeyBorder();

// -------- sidebar resize: drag the border between the sidebar and stage --------
const SIDEBAR_MIN_W = 280;
const SIDEBAR_MAX_W = 800;
$("sidebar-resizer").addEventListener("mousedown", (e) => {
  e.preventDefault();
  const start = { x: e.clientX, w: $("controls").getBoundingClientRect().width };
  const move = (ev) => {
    const w = Math.round(
      Math.min(SIDEBAR_MAX_W, Math.max(SIDEBAR_MIN_W, start.w + ev.clientX - start.x))
    );
    $("controls").style.width = `${w}px`;
  };
  const up = () => {
    window.removeEventListener("mousemove", move);
    window.removeEventListener("mouseup", up);
    document.body.classList.remove("resizing-sidebar");
    scheduleSaveUiState();
  };
  document.body.classList.add("resizing-sidebar");
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", up);
});

// ---------------- boot ----------------
syncToolbar();
syncUndoButtons();
wireToolbar();
wireConfig();
wirePromptDrop();
wireCanvasDrop();
wireThumbsDrop();
renderThumbs(); // shows the empty strip as a dropzone (boot: index.html has it hidden)
// the loading overlay covers the UI until it is settled: every request
// whose response rewrites the form (init), plus the brush list and the
// canvas. The websocket is deliberately NOT part of this gate: its
// upgrade can lag the HTTP requests well behind (the browser throttles
// queued reconnect attempts after the server was offline), and it is not
// needed for the state load — job events simply arrive whenever the
// connection comes up. While it is up, pointer input hits the overlay and
// the keydown guard below blocks the keyboard, so nothing the user does
// can be clobbered by the state load. Fail open: hide it if any of these
// rejects instead of leaving a permanent overlay.
const pInit = init();
const pBrushes = loadBrushes();
viewResize();
const pCanvas = viewRefresh();
setupCanvasInput();
window.addEventListener("resize", viewResize);
connectWS();
Promise.all([pInit, pBrushes, pCanvas])
  .then(() => { $("loading-overlay").hidden = true; })
  .catch((e) => { console.error("boot:", e); $("loading-overlay").hidden = true; });

// while the overlay is up, block keyboard input into the fields behind it
// (the overlay already eats pointer events; Tab can still focus them)
document.addEventListener(
  "keydown",
  (e) => {
    if ($("loading-overlay").hidden) return;
    const t = document.activeElement;
    if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) e.preventDefault();
  },
  true
);

["prompt", "negative", "width", "height", "steps", "cfg", "seed", "batch", "denoise", "mask-padding", "oversample"].forEach((id) => {
  $(id).addEventListener("input", () => { onUserFieldChange(id); scheduleSaveUiState(); });
});
$("prompt").addEventListener("input", schedulePromptTokens);
// the negative prompt is not counted by the token counter but is part of
// the prefetch decision (SDXL caches the (prompt, negative) pair)
$("negative").addEventListener("input", scheduleTextPrefetch);
// the mask bbox outline is grown by this field: redraw as it changes
$("mask-padding").addEventListener("input", viewRedraw);
// the outpaint placement overlay sizes its box by these fields
["width", "height", "oversample"].forEach((id) =>
  $(id).addEventListener("input", viewRedraw));
$("seed-reset").onclick = () => {
  // -1 = the form's "new random seed for every image" state
  $("seed").value = "-1";
  onUserFieldChange("seed");
  scheduleSaveUiState();
};
$("seed-from-image").onclick = () => {
  const t = state.thumbs[state.currentThumb];
  // no image selected, or the selected image has no known seed
  // (e.g. a plain upload without parameters metadata)
  if (!t || typeof t.seed !== "number") return;
  $("seed").value = String(t.seed);
  onUserFieldChange("seed");
  scheduleSaveUiState();
};
$("swap-dims").onclick = () => {
  const w = $("width").value;
  $("width").value = $("height").value;
  $("height").value = w;
  onUserFieldChange("width");
  onUserFieldChange("height");
  scheduleSaveUiState();
};
["sampler", "scheduler"].forEach((id) => {
  $(id).onchange = () => { onUserFieldChange(id); scheduleSaveUiState(0); };
});
// last-ditch save on tab close (sendBeacon is fire-and-forget, always
// delivered; the endpoint ignores content-type to accept its text/plain)
window.addEventListener("beforeunload", () => {
  // the load is still in flight: the server's persisted state is about to
  // fill the form, so don't clobber it with the not-yet-applied defaults
  if (!$("loading-overlay").hidden) return;
  try {
    navigator.sendBeacon(
      "/api/ui-state",
      new Blob([JSON.stringify(readUiState())], { type: "text/plain" })
    );
  } catch (e) {}
});
