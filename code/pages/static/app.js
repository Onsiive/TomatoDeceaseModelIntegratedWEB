/* Tomato Leaf Disease Classification — Frontend Logic (Vanilla JS) */

(() => {
  "use strict";

  const ALLOWED_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp"]);
  const MAX_BYTES = 15 * 1024 * 1024;

  // DOM Elements
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");

  const modelStatus = document.getElementById("modelStatus");
  const modelStatusText = document.getElementById("modelStatusText");

  const imageInput = document.getElementById("imageInput");
  const dropzone = document.getElementById("dropzone");
  const uploadTriggerBtn = document.getElementById("uploadTriggerBtn");

  const previewPanel = document.getElementById("previewPanel");
  const previewImage = document.getElementById("previewImage");
  const previewFilename = document.getElementById("previewFilename");
  const previewDimensions = document.getElementById("previewDimensions");
  const previewSize = document.getElementById("previewSize");
  const previewFormat = document.getElementById("previewFormat");
  const replaceImageBtn = document.getElementById("replaceImageBtn");
  const removeImageBtn = document.getElementById("removeImageBtn");

  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeBtnLabel = document.getElementById("analyzeBtnLabel");
  const analyzeSpinner = document.getElementById("analyzeSpinner");
  const analyzeNote = document.getElementById("analyzeNote");

  const errorBanner = document.getElementById("errorBanner");
  const errorMessage = document.getElementById("errorMessage");

  const resultSection = document.getElementById("resultSection");
  const resultImage = document.getElementById("resultImage");
  const resultOrigSize = document.getElementById("resultOrigSize");
  const resultTensorShape = document.getElementById("resultTensorShape");
  const resultLatency = document.getElementById("resultLatency");
  const resultHash = document.getElementById("resultHash");
  const resultCategoryTag = document.getElementById("resultCategoryTag");
  const resultIndexTag = document.getElementById("resultIndexTag");
  const resultLabel = document.getElementById("resultLabel");
  const resultConfidence = document.getElementById("resultConfidence");
  const resultConfidenceBar = document.getElementById("resultConfidenceBar");
  const resultDescription = document.getElementById("resultDescription");
  const resultPathogen = document.getElementById("resultPathogen");
  const resultSymptoms = document.getElementById("resultSymptoms");
  const resultManagement = document.getElementById("resultManagement");
  const downloadReportBtn = document.getElementById("downloadReportBtn");
  const classifyAnotherBtn = document.getElementById("classifyAnotherBtn");
  const probabilityList = document.getElementById("probabilityList");

  const diseaseFilters = document.getElementById("diseaseFilters");
  const diseaseGrid = document.getElementById("diseaseGrid");

  const specName = document.getElementById("specName");
  const specArch = document.getElementById("specArch");
  const specInput = document.getElementById("specInput");
  const specFilters = document.getElementById("specFilters");
  const specParams = document.getElementById("specParams");
  const specKeras = document.getElementById("specKeras");
  const specLoader = document.getElementById("specLoader");
  const layerTableBody = document.getElementById("layerTableBody");

  let selectedFile = null;
  let currentObjectUrl = null;
  let allDiseases = [];
  let isModelReady = false;
  let isAnalyzing = false;

  // ---------- Utilities ----------
  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    const exp = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
    return `${(bytes / 1024 ** exp).toFixed(exp === 0 ? 0 : 2)} ${units[exp]}`;
  }

  function getFileExtension(name) {
    const idx = name.lastIndexOf(".");
    return idx >= 0 ? name.slice(idx).toLowerCase() : "";
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorMessage.textContent = "";
    errorBanner.hidden = true;
  }

  function setAnalyzingState(active) {
    isAnalyzing = active;
    analyzeBtn.disabled = active || !selectedFile || !isModelReady;
    analyzeSpinner.hidden = !active;
    analyzeBtnLabel.textContent = active ? "Analyzing Leaf…" : "Analyze / Classify";
    replaceImageBtn.disabled = active;
    removeImageBtn.disabled = active;
  }

  // ---------- Mobile Navigation ----------
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const open = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
    navLinks.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  // ---------- Health & Model Specs ----------
  async function loadHealth() {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      if (data.model_loaded) {
        isModelReady = true;
        modelStatus.classList.add("ready");
        modelStatus.classList.remove("error");
        modelStatusText.textContent = `Model ready · ${data.model.num_classes} classes`;
        populateSpecs(data.model);
        loadLayerDetails();
      } else {
        isModelReady = false;
        modelStatus.classList.add("error");
        modelStatus.classList.remove("ready");
        modelStatusText.textContent = "Model unavailable";
        showError(data.load_error || "CNN model failed to load on the server.");
      }
      analyzeBtn.disabled = !selectedFile || !isModelReady;
    } catch (err) {
      isModelReady = false;
      modelStatus.classList.add("error");
      modelStatus.classList.remove("ready");
      modelStatusText.textContent = "Server unreachable";
    }
  }

  function populateSpecs(model) {
    if (!model) return;
    specName.textContent = model.name || "cnn_tomat";
    specArch.textContent = `${model.architecture_type || "Sequential"} (${model.layer_count_config || 17} layers)`;
    specInput.textContent = `${model.input_shape || "(None, 128, 128, 3)"} · ${model.input_dtype || "float32"}`;
    if (Array.isArray(model.conv_filters) && model.conv_filters.length) {
      specFilters.textContent = model.conv_filters.join(" → ");
    }
    if (typeof model.total_params === "number") {
      specParams.textContent = `${model.total_params.toLocaleString("en-US")} (read-only, compile=False)`;
    }
    specKeras.textContent = `${model.saved_keras_version || "3.16.0"} / ${model.runtime_keras_version || "—"}`;
    specLoader.textContent = model.loader_mode || "—";
  }

  async function loadLayerDetails() {
    try {
      const res = await fetch("/api/model-info", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const layers = Array.isArray(data.layers) ? data.layers : [];
      if (!layers.length) return;

      layerTableBody.innerHTML = layers
        .map(
          (layer) => `
          <tr>
            <td>${escapeHtml(layer.index)}</td>
            <td><code>${escapeHtml(layer.name)}</code></td>
            <td>${escapeHtml(layer.class_name)}</td>
            <td><code>${escapeHtml(layer.output_shape)}</code></td>
            <td>${typeof layer.params === "number" ? layer.params.toLocaleString("en-US") : "—"}</td>
          </tr>`
        )
        .join("");
    } catch {
      // Optional detail table — fail silently
    }
  }

  // ---------- Disease Catalog ----------
  async function loadDiseases() {
    try {
      const res = await fetch("/api/diseases", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      allDiseases = Array.isArray(data.diseases) ? data.diseases : [];

      const allBtn = diseaseFilters.querySelector('[data-filter="all"]');
      if (allBtn) {
        allBtn.textContent = `All (${allDiseases.length})`;
      }
      renderDiseases("all");
    } catch (err) {
      diseaseGrid.innerHTML = `<div class="skeleton-note">Unable to load disease catalog: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderDiseases(categoryFilter) {
    const filtered =
      categoryFilter === "all"
        ? allDiseases
        : allDiseases.filter((d) => d.category === categoryFilter);

    if (!filtered.length) {
      diseaseGrid.innerHTML = `<div class="skeleton-note">No classes found under category "${escapeHtml(categoryFilter)}".</div>`;
      return;
    }

    diseaseGrid.innerHTML = filtered
      .map((item) => {
        const badgeCls = item.is_healthy ? "tag" : "tag tag-disease";
        const symptoms = Array.isArray(item.symptoms)
          ? item.symptoms.map((s) => `<li>${escapeHtml(s)}</li>`).join("")
          : "";
        return `
          <article class="disease-card">
            <div class="disease-card-head">
              <span class="${badgeCls}">${escapeHtml(item.category || "Condition")}</span>
              <span class="disease-index">class_index: ${escapeHtml(item.index)}</span>
            </div>
            <h3>${escapeHtml(item.label)}</h3>
            <p class="disease-pathogen">${escapeHtml(item.pathogen || "")}</p>
            <p class="disease-desc">${escapeHtml(item.description || "")}</p>
            <ul class="disease-symptoms">${symptoms}</ul>
          </article>`;
      })
      .join("");
  }

  if (diseaseFilters) {
    diseaseFilters.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".filter-tab");
      if (!btn) return;
      diseaseFilters.querySelectorAll(".filter-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderDiseases(btn.dataset.filter || "all");
    });
  }

  // ---------- Image Selection & Preview ----------
  function clearSelection() {
    selectedFile = null;
    imageInput.value = "";
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = null;
    }
    previewImage.removeAttribute("src");
    previewPanel.hidden = true;
    dropzone.hidden = false;
    resultSection.hidden = true;
    analyzeBtn.disabled = true;
    clearError();
  }

  function handleSelectedFile(file) {
    clearError();
    if (!file) return;

    const ext = getFileExtension(file.name);
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      showError(
        `Unsupported file format "${ext || "unknown"}". Please select a JPG, JPEG, PNG, or WEBP image.`
      );
      return;
    }

    if (file.size === 0) {
      showError("The selected file is empty.");
      return;
    }

    if (file.size > MAX_BYTES) {
      showError("File size exceeds the 15 MB limit. Please choose a smaller image.");
      return;
    }

    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
    }

    selectedFile = file;
    currentObjectUrl = URL.createObjectURL(file);

    previewImage.onload = () => {
      previewDimensions.textContent = `${previewImage.naturalWidth} × ${previewImage.naturalHeight} px`;
    };
    previewImage.onerror = () => {
      showError("Could not preview this file as a valid image.");
      clearSelection();
    };
    previewImage.src = currentObjectUrl;

    previewFilename.textContent = file.name;
    previewSize.textContent = formatBytes(file.size);
    previewFormat.textContent = ext.replace(".", "").toUpperCase();
    previewDimensions.textContent = "Reading…";

    dropzone.hidden = true;
    previewPanel.hidden = false;
    resultSection.hidden = true;
    analyzeBtn.disabled = !isModelReady || isAnalyzing;
    analyzeNote.textContent = isModelReady
      ? "Runs exact preprocessing: EXIF orient → RGB → resize → /255.0"
      : "Waiting for model to finish loading…";
  }

  // Trigger file picker
  uploadTriggerBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    imageInput.click();
  });

  dropzone.addEventListener("click", () => imageInput.click());
  dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      imageInput.click();
    }
  });

  imageInput.addEventListener("change", () => {
    if (imageInput.files && imageInput.files[0]) {
      handleSelectedFile(imageInput.files[0]);
    }
  });

  replaceImageBtn.addEventListener("click", () => imageInput.click());
  removeImageBtn.addEventListener("click", clearSelection);
  classifyAnotherBtn.addEventListener("click", () => {
    clearSelection();
    document.getElementById("classification").scrollIntoView({ behavior: "smooth" });
  });

  // Drag & Drop handlers
  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (ev) => {
    const files = ev.dataTransfer && ev.dataTransfer.files;
    if (files && files[0]) {
      handleSelectedFile(files[0]);
    }
  });

  // ---------- Inference Request ----------
  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile || isAnalyzing) return;
    if (!isModelReady) {
      showError("Model is not ready yet. Please check server status.");
      return;
    }

    clearError();
    setAnalyzingState(true);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Server returned HTTP ${res.status}`);
      }

      renderPredictionResult(data);
    } catch (err) {
      showError(`Classification failed: ${err.message}`);
    } finally {
      setAnalyzingState(false);
    }
  });

  function renderPredictionResult(data) {
    const info = data.disease_info || {};
    const meta = data.image_metadata || {};
    const isHealthy = Boolean(info.is_healthy);

    if (currentObjectUrl) {
      resultImage.src = currentObjectUrl;
    }

    resultOrigSize.textContent = meta.original_size || "—";
    resultTensorShape.textContent = meta.processed_shape || "(1, 128, 128, 3)";
    resultLatency.textContent =
      typeof data.inference_ms === "number" ? `${data.inference_ms.toFixed(2)} ms` : "—";
    resultHash.textContent = meta.sha256_short || "—";

    resultCategoryTag.textContent = isHealthy
      ? "Healthy Foliage"
      : `${info.category || "Disease"} · ${info.severity || "—"}`;
    resultCategoryTag.className = isHealthy ? "tag" : "tag tag-disease";
    resultIndexTag.textContent = `Class index #${data.predicted_index}`;

    resultLabel.textContent = data.predicted_label || "—";
    const pct = Number(data.confidence_percent || 0);
    resultConfidence.textContent = `${pct.toFixed(2)}%`;
    requestAnimationFrame(() => {
      resultConfidenceBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    });

    resultDescription.textContent = info.description || "";
    resultPathogen.textContent = info.pathogen || "—";

    const symptoms = Array.isArray(info.symptoms) ? info.symptoms : [];
    resultSymptoms.innerHTML = symptoms.map((s) => `<li>${escapeHtml(s)}</li>`).join("");

    const mgmt = Array.isArray(info.management) ? info.management : [];
    resultManagement.innerHTML = mgmt.map((m) => `<li>${escapeHtml(m)}</li>`).join("");

    if (data.report_download_url) {
      downloadReportBtn.href = data.report_download_url;
      if (data.report_filename) {
        downloadReportBtn.setAttribute("download", data.report_filename);
      }
    }

    const probs = Array.isArray(data.probabilities) ? data.probabilities : [];
    probabilityList.innerHTML = probs
      .map((item, idx) => {
        const val = Math.max(0, Math.min(100, Number(item.percentage || 0)));
        const topClass = idx === 0 ? " top" : "";
        return `
          <div class="prob-row${topClass}">
            <span class="prob-label" title="${escapeHtml(item.label)}">${escapeHtml(item.label)}</span>
            <div class="prob-track" role="progressbar" aria-valuenow="${val.toFixed(2)}" aria-valuemin="0" aria-valuemax="100" aria-label="${escapeHtml(item.label)} probability">
              <div class="prob-fill" style="width:${val.toFixed(2)}%"></div>
            </div>
            <span class="prob-value">${val.toFixed(2)}%</span>
          </div>`;
      })
      .join("");

    resultSection.hidden = false;
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---------- Initialize ----------
  loadHealth();
  loadDiseases();
})();
