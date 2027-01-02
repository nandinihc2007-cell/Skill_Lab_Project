const samples = {
  fried: {
    name: "spicy-fried-dish.jpg",
    image: "https://images.pexels.com/photos/28559530/pexels-photo-28559530.jpeg",
    alt: "Delicious golden fried tofu served with zesty dipping sauce on wooden tray."
  },
  curry: {
    name: "creamy-curry.jpg",
    image: "https://images.pexels.com/photos/11115801/pexels-photo-11115801.jpeg",
    alt: "Top view of creamy Indian paneer curry with spices."
  },
  grilled: {
    name: "grilled-platter.jpg",
    image: "https://images.pexels.com/photos/33451420/pexels-photo-33451420.jpeg",
    alt: "Grilled barbecue platter with charred tomatoes, green peppers, and assorted meats."
  }
};

const $ = id => document.getElementById(id);
const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, ch => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[ch]));

let current = "fried";
let uploadedFile = null;
let uploadedName = "";
let sampleLoadPromise = null;
let objectUrl = null;
let backendRecords = [];
let latestCuisine = [];
let latestFlavour = [];
let analyzed = false;
let rejectedResult = false;

function thresholdPct() {
  return Number($("threshold").value);
}

function setStatus(text, type = "") {
  $("prediction-status").textContent = text;
  $("prediction-status").className = "notice " + type;
}

function renderAttributes() {
  if (!analyzed || current === "nonfood" || rejectedResult) return;
  const t = thresholdPct();
  $("threshold-value").textContent = "Threshold: " + (t / 100).toFixed(2);
  $("result-mode").textContent = "MODEL SCORES";

  const items = [
    ...latestCuisine.map(x => ({ group: "Cuisine", label: x.label, score: Number(x.score) })),
    ...latestFlavour.map(x => ({ group: "Flavour", label: x.label, score: Number(x.score) }))
  ];

  $("attribute-results").innerHTML = items.map(item => {
    const active = item.score >= t;
    return `<div class="attribute ${active ? "" : "below"}"><div class="attribute-top"><span class="attribute-name">${escapeHtml(item.group)}: ${escapeHtml(item.label)}</span><span class="attribute-score"><span class="detected ${active ? "" : "off"}">${active ? "Detected" : "Below threshold"}</span>${item.score.toFixed(1)}%</span></div><div class="track" role="meter" aria-label="${escapeHtml(item.label)} confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${item.score}"><div class="fill" style="width:${Math.min(100, Math.max(0, item.score))}%"></div></div></div>`;
  }).join("");
}

function showResult() {
  const isNonFood = current === "nonfood" || rejectedResult;
  $("results-empty").hidden = analyzed;
  $("results-alert").hidden = !analyzed || !isNonFood;
  $("results-valid").hidden = !analyzed || isNonFood;
  if (analyzed && !isNonFood) renderAttributes();
}

function resetResult() {
  analyzed = false;
  rejectedResult = false;
  latestCuisine = [];
  latestFlavour = [];
  showResult();
}
function selectSample(key) {
  current = key;
  const item = samples[key];

  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }

  $("food-preview").hidden = key === "nonfood";
  $("nonfood-preview").hidden = key !== "nonfood";

  if (item) {
    $("food-preview").src = item.image;
    $("food-preview").alt = item.alt;
    loadSampleFile(key, item);
  } else {
    uploadedFile = null;
    uploadedName = "";
  }

  $("image-name").textContent = item ? item.name : "non-food-test-image.jpg";
  $("preview-tag").textContent = key === "nonfood" ? "NON-FOOD TEST" : "SAMPLE IMAGE";
  document.querySelectorAll(".sample-btn").forEach(btn => {
    const active = btn.dataset.sample === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  resetResult();
  setStatus(key === "nonfood" ? "Non-food test selected." : "Loading sample image…");
}

function loadSampleFile(key, item) {
  uploadedFile = null;
  uploadedName = item.name;
  setStatus("Loading sample image…");

  const task = (async () => {
    try {
      const res = await fetch(item.image, { mode: "cors", cache: "no-store" });
      if (!res.ok) throw new Error("Sample fetch failed");
      const blob = await res.blob();
      if (current !== key) return;
      const mime = blob.type && blob.type.startsWith("image/") ? blob.type : "image/jpeg";
      uploadedFile = new File([blob], item.name, { type: mime });
      setStatus("Sample ready. Click Analyze Food Attributes.");
    } catch {
      try {
        const res = await fetch("/static/icon.jpg", { cache: "no-store" });
        if (!res.ok) throw new Error("Fallback fetch failed");
        const blob = await res.blob();
        if (current !== key) return;
        const mime = blob.type && blob.type.startsWith("image/") ? blob.type : "image/jpeg";
        uploadedFile = new File([blob], item.name, { type: mime });
        setStatus("Using fallback sample image. Ready to analyze.");
      } catch {
        if (current !== key) return;
        uploadedFile = null;
        setStatus("Could not load sample image; upload a local JPG, PNG, or WebP to run /predict.", "error");
      }
    }
  })();

  sampleLoadPromise = task;
  return task;
}

function handleFile(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10 * 1024 * 1024) {
    setStatus("Choose a JPG, PNG, or WebP image under 10 MB.", "error");
    return;
  }
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  sampleLoadPromise = null;
  current = "upload";
  uploadedFile = file;
  uploadedName = file.name;
  $("food-preview").src = objectUrl;
  $("food-preview").alt = "Uploaded image preview: " + file.name;
  $("food-preview").hidden = false;
  $("nonfood-preview").hidden = true;
  $("image-name").textContent = file.name;
  $("preview-tag").textContent = "UPLOADED IMAGE";
  document.querySelectorAll(".sample-btn").forEach(btn => {
    btn.classList.remove("active");
    btn.setAttribute("aria-pressed", "false");
  });
  resetResult();
  setStatus("Ready to analyze " + file.name + ".");
}

function renderHistory() {
  const q = $("history-search").value.trim().toLowerCase();
  const filter = $("history-filter").value;
  const filtered = backendRecords.filter(r => {
    const status = String(r.status || "food").toLowerCase();
    const rejected = status === "rejected";
    return (filter === "all" || (filter === "rejected" && rejected) || (filter === "food" && !rejected)) &&
      [r.prediction_id, r.image_name, r.detected_attributes].some(v => String(v || "").toLowerCase().includes(q));
  });

  $("record-count").textContent = `${backendRecords.length} saved prediction${backendRecords.length === 1 ? "" : "s"}`;
  if (!filtered.length) {
    $("history-body").innerHTML = '<tr><td colspan="5" class="empty">No matching predictions yet. Upload and analyze an image.</td></tr>';
    return;
  }
  $("history-body").innerHTML = filtered.map(r => {
    const rejected = String(r.status || "").toLowerCase() === "rejected";
    const time = r.timestamp ? new Date(r.timestamp) : null;
    return `<tr><td>${escapeHtml(r.prediction_id)}</td><td>${escapeHtml(r.image_name)}</td><td><span class="status-pill ${rejected ? "rejected" : ""}">${rejected ? "Rejected" : "Food"}</span></td><td>${escapeHtml(r.detected_attributes || "None above threshold")}</td><td>${escapeHtml(time && !isNaN(time) ? time.toLocaleString() : "—")}</td></tr>`;
  }).join("");
}
selectSample("fried");
async function loadHistory() {
  try {
    const res = await fetch("/history");
    if (!res.ok) throw new Error("History request failed");
    const data = await res.json();
    backendRecords = Array.isArray(data.records) ? data.records : [];
    renderHistory();
  } catch (e) {
    $("history-body").innerHTML = '<tr><td colspan="5" class="empty">Could not load database history.</td></tr>';
  }
}

async function predict(event) {
  if (current === "nonfood") {
    rejectedResult = true;
    analyzed = true;
    showResult();
    setStatus("Non-food sample selected (not sent to /predict).", "error");
    return;
  }
  if (!uploadedFile && sampleLoadPromise) {
    await sampleLoadPromise;
  }
  if (!uploadedFile) {
    setStatus("Upload a local JPG, PNG, or WebP image first so it can be sent to POST /predict.", "error");
    return;
  }

  const button = event.currentTarget;
  button.disabled = true;
  button.innerHTML = '<i data-lucide="loader-circle"></i>Analyzing…';
  lucide.createIcons();

  try {
    const form = new FormData();
    form.append("file", uploadedFile, uploadedName);
    form.append("threshold", String(thresholdPct() / 100));

    const res = await fetch("/predict", { method: "POST", body: form });
    const raw = await res.text();
    const contentType = res.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      throw new Error(`HTTP ${res.status}: non-JSON response from server`);
    }
    const data = raw ? JSON.parse(raw) : {};
    if (!res.ok) {
      throw new Error(data.detail || "Prediction failed");
    }

    const isRejected = data.is_food === false || String(data.record?.status || "").toLowerCase() === "rejected";
    rejectedResult = isRejected;
    latestCuisine = isRejected ? [] : (Array.isArray(data.cuisine) ? data.cuisine : []);
    latestFlavour = isRejected ? [] : (Array.isArray(data.flavour) ? data.flavour : []);
    analyzed = true;
    showResult();
    await loadHistory();
    setStatus(
      isRejected
        ? (data.reason || data.gate_reason || "Rejected as non-food")
        : "Saved real model prediction",
      isRejected ? "error" : "success"
    );
  } catch (err) {
    setStatus(err.message || "Prediction request failed.", "error");
  } finally {
    button.disabled = false;
    button.innerHTML = '<i data-lucide="sparkles"></i>Analyze Food Attributes';
    lucide.createIcons();
  }
}

function switchPage(page) {
  const classifier = page === "classifier";
  $("page-classifier").hidden = !classifier;
  $("page-architecture").hidden = classifier;
  for (const [id, active] of [["tab-classifier", classifier], ["tab-architecture", !classifier]]) {
    const tab = $(id);
    tab.classList.toggle("active", active);
    if (active) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  if (!classifier) loadHistory();
}

$("tab-classifier").addEventListener("click", () => switchPage("classifier"));
$("tab-architecture").addEventListener("click", () => switchPage("architecture"));
document.querySelectorAll(".sample-btn").forEach(btn => btn.addEventListener("click", () => selectSample(btn.dataset.sample)));
$("image-file").addEventListener("change", e => handleFile(e.target.files[0]));
$("dropzone").addEventListener("keydown", e => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("image-file").click();
  }
});
["dragenter", "dragover"].forEach(name => $("dropzone").addEventListener(name, e => {
  e.preventDefault();
  $("dropzone").classList.add("dragover");
}));
["dragleave", "drop"].forEach(name => $("dropzone").addEventListener(name, e => {
  e.preventDefault();
  $("dropzone").classList.remove("dragover");
}));
$("dropzone").addEventListener("drop", e => handleFile(e.dataTransfer.files[0]));
$("threshold").addEventListener("input", renderAttributes);
$("history-search").addEventListener("input", renderHistory);
$("history-filter").addEventListener("change", renderHistory);
$("predict-button").addEventListener("click", predict);

lucide.createIcons();
loadHistory();
