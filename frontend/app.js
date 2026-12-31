const attributes = ["Spicy", "Fried", "Savory", "Sweet", "Grilled", "Vegetarian"];
const samples = {
  fried: {
    name: "spicy-fried-dish.jpg",
    image: "https://images.pexels.com/photos/28559530/pexels-photo-28559530.jpeg",
    alt: "Delicious golden fried tofu served with zesty dipping sauce on wooden tray.",
    scores: [91, 84, 88, 18, 42, 93]
  },
  curry: {
    name: "creamy-curry.jpg",
    image: "https://images.pexels.com/photos/11115801/pexels-photo-11115801.jpeg",
    alt: "Top view of creamy Indian paneer curry with spices.",
    scores: [57, 12, 94, 21, 8, 89]
  },
  grilled: {
    name: "grilled-platter.jpg",
    image: "https://images.pexels.com/photos/33451420/pexels-photo-33451420.jpeg",
    alt: "Grilled barbecue platter with charred tomatoes, green peppers, and assorted meats.",
    scores: [48, 18, 96, 9, 95, 13]
  }
};

const $ = id => document.getElementById(id);
const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, ch => ({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;"
}[ch]));

let current = "fried";
let uploadedFile = null;
let uploadedName = "";
let objectUrl = null;
let backendRecords = [];
let latestScores = null;
let latestModeLabel = "ILLUSTRATIVE SCORES";
let analyzed = false;
let isNonFoodResult = false;

function threshold() {
  return Number($("threshold").value);
}

function setStatus(text, type = "") {
  $("prediction-status").textContent = text;
  $("prediction-status").className = "notice canva-text " + type;
}

function renderAttributes() {
  if (!analyzed || isNonFoodResult || !latestScores) return;
  const t = threshold();
  $("threshold-value").textContent = "Threshold: " + (t / 100).toFixed(2);
  $("result-mode").textContent = latestModeLabel;
  $("attribute-results").innerHTML = latestScores.map((item, i) => {
    const score = Number(item.score ?? 0);
    const active = score >= t;
    const icon = item.icon || ["🌶️", "🍤", "🍲", "🍯", "🔥", "🥬"][i % 6];
    return `<div class="attribute canva-card ${active ? "" : "below"}"><div class="attribute-top"><span class="attribute-name">${icon} ${escapeHtml(item.label)}</span><span class="attribute-score"><span class="detected canva-tag ${active ? "" : "off"}">${active ? "Detected" : "Below threshold"}</span>${score}%</span></div><div class="track canva-progress" role="meter" aria-label="${escapeHtml(item.label)} confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${score}"><div class="fill" style="width:${Math.max(0, Math.min(100, score))}%"></div></div></div>`;
  }).join("");
}

function showResult() {
  $("results-empty").hidden = analyzed;
  $("results-alert").hidden = !analyzed || !isNonFoodResult;
  $("results-valid").hidden = !analyzed || isNonFoodResult;
  if (analyzed && !isNonFoodResult) renderAttributes();
}

function resetResult() {
  analyzed = false;
  isNonFoodResult = false;
  latestScores = null;
  showResult();
  setStatus("Selection ready. Click Analyze Food Attributes.");
}

function selectSample(key) {
  current = key;
  uploadedFile = null;
  uploadedName = "";
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  const item = samples[key];
  $("food-preview").hidden = key === "nonfood";
  $("nonfood-preview").hidden = key !== "nonfood";
  if (item) {
    $("food-preview").src = item.image;
    $("food-preview").alt = item.alt;
  }
  $("image-name").textContent = item ? item.name : "non-food-test-image.jpg";
  $("preview-tag").textContent = key === "nonfood" ? "NON-FOOD TEST" : "SAMPLE IMAGE";
  document.querySelectorAll(".sample-btn").forEach(btn => {
    const active = btn.dataset.sample === key;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  resetResult();
}

function handleFile(file) {
  if (!file) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10 * 1024 * 1024) {
    setStatus("Choose a JPG, PNG, or WebP image under 10 MB.", "error");
    return;
  }
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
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
}

function isRejectedRecord(r) {
  return r.status === "rejected" || String(r.detected_attributes || "").startsWith("Rejected:");
}

function renderHistory() {
  const q = $("history-search").value.trim().toLowerCase();
  const filter = $("history-filter").value;
  const filtered = [...backendRecords].filter(r => {
    const rejected = isRejectedRecord(r);
    return (filter === "all" || (filter === "rejected" && rejected) || (filter === "food" && !rejected)) &&
      [r.prediction_id, r.image_name, r.detected_attributes].some(v => String(v || "").toLowerCase().includes(q));
  });
  $("record-count").textContent = `${backendRecords.length} saved prediction${backendRecords.length === 1 ? "" : "s"}`;
  if (!filtered.length) {
    $("history-body").innerHTML = '<tr><td colspan="5" class="empty">No matching predictions yet. Analyze an image to add a log entry.</td></tr>';
    return;
  }
  $("history-body").innerHTML = filtered.map(r => {
    const rejected = isRejectedRecord(r);
    const time = r.timestamp ? new Date(r.timestamp) : null;
    return `<tr data-record-id="${escapeHtml(r.prediction_id)}"><td>${escapeHtml(r.prediction_id)}</td><td>${escapeHtml(r.image_name)}</td><td><span class="status-pill ${rejected ? "rejected" : ""}">${rejected ? "Rejected" : "Food"}</span></td><td>${rejected ? "—" : escapeHtml(r.detected_attributes || "None above threshold")}</td><td>${escapeHtml(time && !isNaN(time) ? time.toLocaleString() : "—")}</td></tr>`;
  }).join("");
}

async function initializeData() {
  try {
    const res = await fetch("/history");
    if (!res.ok) throw new Error("Failed to load history");
    const data = await res.json();
    backendRecords = Array.isArray(data.records) ? data.records : [];
    renderHistory();
  } catch (e) {
    $("history-body").innerHTML = '<tr><td colspan="5" class="empty">Could not load database log.</td></tr>';
    $("record-count").textContent = "Log unavailable";
  }
}

async function getImageBlobForPredict() {
  if (current === "upload" && uploadedFile) {
    return { blob: uploadedFile, filename: uploadedName || "upload.jpg" };
  }
  if (current === "nonfood") {
    const canvas = document.createElement("canvas");
    canvas.width = 224;
    canvas.height = 224;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(0, 0, 224, 224);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    return { blob, filename: "non-food-test-image.png" };
  }
  const sample = samples[current];
  const res = await fetch(sample.image);
  const blob = await res.blob();
  return { blob, filename: sample.name };
}

async function predict(event) {
  const button = event.currentTarget;
  button.disabled = true;
  button.innerHTML = '<i data-lucide="loader-circle"></i>Analyzing…';
  if (window.lucide) window.lucide.createIcons();

  try {
    const { blob, filename } = await getImageBlobForPredict();
    const formData = new FormData();
    formData.append("file", blob, filename);
    formData.append("threshold", String(threshold() / 100));

    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      analyzed = true;
      isNonFoodResult = current === "nonfood";
      if (!isNonFoodResult && current !== "upload") {
        const sampleScores = samples[current].scores;
        latestScores = attributes.map((label, i) => ({ label, score: sampleScores[i] }));
        latestModeLabel = "FALLBACK DEMO SCORES";
      }
      showResult();
      setStatus(data.detail || "Backend prediction unavailable.", "error");
      return;
    }

    analyzed = true;
    isNonFoodResult = false;
    const topCuisine = Array.isArray(data.cuisine) ? data.cuisine.slice(0, 3).map(x => ({ label: `Cuisine: ${x.label}`, score: x.score })) : [];
    const topFlavour = Array.isArray(data.flavour) ? data.flavour.slice(0, 3).map(x => ({ label: `Flavour: ${x.label}`, score: x.score })) : [];
    latestScores = [...topCuisine, ...topFlavour];
    latestModeLabel = "MODEL SCORES";
    showResult();

    if (data.record) {
      backendRecords = [data.record, ...backendRecords.filter(r => r.prediction_id !== data.record.prediction_id)];
      renderHistory();
    }
    setStatus("Prediction saved to SQLite database log.", "success");
  } catch (e) {
    setStatus("Could not reach /predict on the server.", "error");
  } finally {
    button.disabled = false;
    button.innerHTML = '<i data-lucide="sparkles"></i>Analyze Food Attributes';
    if (window.lucide) window.lucide.createIcons();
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
  if (!classifier) initializeData();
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

if (window.lucide) window.lucide.createIcons();
initializeData();