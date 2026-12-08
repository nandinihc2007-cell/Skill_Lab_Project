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

const foodPattern = /(food|dish|meal|curry|pizza|burger|snack|fruit|spice|chili|chilli|bowl|plate|pasta|salad|bread|rice|soup|cake|dessert|vegetable|veggie|tofu|chicken|fish|grill|fried|sandwich|taco|noodle|sushi|steak|egg|cheese|herb|cookie|salmon|shrimp|apple|banana|berry|tomato|potato|bean|lentil|breakfast|lunch|dinner)/i;
const nonFoodPattern = /(non.?food|car|selfie|landscape|portrait|vehicle|mountain|building|random|object|dog|cat|street|flower|computer|phone)/i;

const STORAGE_KEY = "food_attribute_predictions_v1";
const $ = id => document.getElementById(id);
const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, ch => ({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;"
}[ch]));

let current = "fried";
let uploadedName = "";
let objectUrl = null;
let backendRecords = [];
let loaded = false;
let analyzed = false;

function isFood() {
  return current !== "nonfood" && (current !== "upload" || (!nonFoodPattern.test(uploadedName) && foodPattern.test(uploadedName)));
}

function scores() {
  return current === "upload" ? [63, 37, 78, 24, 46, 52] : samples[current].scores;
}

function threshold() {
  return Number($("threshold").value);
}

function setStatus(text, type = "") {
  $("prediction-status").textContent = text;
  $("prediction-status").className = "notice " + type;
}

function renderAttributes() {
  if (!analyzed || !isFood()) return;
  const t = threshold();
  $("threshold-value").textContent = "Threshold: " + (t / 100).toFixed(2);
  $("attribute-results").innerHTML = attributes.map((name, i) => {
    const score = scores()[i];
    const active = score >= t;
    return `<div class="attribute ${active ? "" : "below"}"><div class="attribute-top"><span class="attribute-name">${["🌶️", "🍤", "🍲", "🍯", "🔥", "🥬"][i]} ${name}</span><span class="attribute-score"><span class="detected ${active ? "" : "off"}">${active ? "Detected" : "Below threshold"}</span>${score}%</span></div><div class="track" role="meter" aria-label="${name} confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${score}"><div class="fill" style="width:${score}%"></div></div></div>`;
  }).join("");
}

function showResult() {
  $("results-empty").hidden = analyzed;
  $("results-alert").hidden = !analyzed || isFood();
  $("results-valid").hidden = !analyzed || !isFood();
  if (analyzed && isFood()) renderAttributes();
}

function resetResult() {
  analyzed = false;
  showResult();
  setStatus("Selection ready. Analyze to see a demo result.");
}

function selectSample(key) {
  current = key;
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
  return String(r.detected_attributes || "").startsWith("Rejected:");
}

function renderHistory() {
  if (!loaded) return;
  const q = $("history-search").value.trim().toLowerCase();
  const filter = $("history-filter").value;
  const filtered = [...backendRecords]
    .sort((a, b) => String(b.timestamp || "").localeCompare(String(a.timestamp || "")))
    .filter(r => {
      const rejected = isRejectedRecord(r);
      return (filter === "all" || (filter === "rejected" && rejected) || (filter === "food" && !rejected)) &&
        [r.prediction_id, r.image_name, r.detected_attributes].some(v => String(v || "").toLowerCase().includes(q));
    });
  $("record-count").textContent = `${backendRecords.length} saved prediction${backendRecords.length === 1 ? "" : "s"}${backendRecords.length >= 900 ? " · nearing 999-record limit" : ""}`;
  if (!filtered.length) {
    $("history-body").innerHTML = '<tr><td colspan="5" class="empty">No matching predictions yet. Analyze an image to add a log entry.</td></tr>';
    return;
  }
  $("history-body").innerHTML = filtered.map(r => {
    const rejected = isRejectedRecord(r);
    const time = r.timestamp ? new Date(r.timestamp) : null;
    return `<tr data-record-id="${escapeHtml(r.__backendId)}"><td>${escapeHtml(r.prediction_id)}</td><td>${escapeHtml(r.image_name)}</td><td><span class="status-pill ${rejected ? "rejected" : ""}">${rejected ? "Rejected" : "Food"}</span></td><td>${rejected ? "—" : escapeHtml(r.detected_attributes || "None above threshold")}</td><td>${escapeHtml(time && !isNaN(time) ? time.toLocaleString() : "—")}</td></tr>`;
  }).join("");
}

function initializeData() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    backendRecords = raw ? JSON.parse(raw) : [];
    loaded = true;
    renderHistory();
  } catch (e) {
    backendRecords = [];
    loaded = true;
    renderHistory();
  }
}

async function saveRecord(record) {
  // Uses Canva Data SDK if running inside Canva, otherwise falls back to browser localStorage
  if (window.dataSdk && typeof window.dataSdk.create === "function") {
    return await window.dataSdk.create(record);
  }
  record.__backendId = "local-" + Date.now();
  backendRecords.push(record);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(backendRecords));
  renderHistory();
  return { isOk: true };
}

async function predict(event) {
  analyzed = true;
  showResult();
  const food = isFood();
  if (backendRecords.length >= 999) {
    setStatus("The prediction log has reached its 999-record limit.", "error");
    return;
  }
  const values = food ? scores() : [];
  const detected = food ? attributes.filter((_, i) => values[i] >= threshold()) : [];
  const record = {
    prediction_id: "PR-" + Date.now().toString(36).toUpperCase(),
    image_name: current === "upload" ? uploadedName : current === "nonfood" ? "non-food-test-image.jpg" : samples[current].name,
    detected_attributes: food ? (detected.join(", ") || "None above threshold") : "Rejected: non-food image",
    top_score: food ? Math.max(...values) : 0,
    timestamp: new Date().toISOString()
  };
  const button = event.currentTarget;
  button.disabled = true;
  button.innerHTML = '<i data-lucide="loader-circle"></i>Saving to log…';
  lucide.createIcons();
  try {
    const result = await saveRecord(record);
    if (!result.isOk) {
      setStatus("Could not confirm the save. Check the log before trying again.", "error");
    } else {
      setStatus(
        food ? "Illustrative food result saved to the database log." : "Non-food image rejected and alert saved to the database log.",
        "success"
      );
    }
  } catch (e) {
    setStatus("Could not confirm the save. Check the log before trying again.", "error");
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
initializeData();
