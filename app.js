/**
 * Frontend for the AI image detector.
 *
 * - User picks an image; we show a preview and send it to POST /predict.
 * - The server returns { prob_ai: number } (0–1); we show AI % and Human % and a short label.
 */
(function () {
  "use strict";

  const fileInput = document.getElementById("file-input");
  const analyzeBtn = document.getElementById("analyze-btn");
  const previewArea = document.getElementById("preview-area");
  const statusEl = document.getElementById("status");
  const resultEl = document.getElementById("result");
  const resultLabel = document.getElementById("result-label");
  const barAi = document.getElementById("bar-ai");
  const barHuman = document.getElementById("bar-human");
  const pctAi = document.getElementById("pct-ai");
  const pctHuman = document.getElementById("pct-human");

  let selectedFile = null;

  function setStatus(text) {
    statusEl.textContent = text;
  }

  function setResultVisible(visible) {
    resultEl.hidden = !visible;
  }

  function setAnalyzeDisabled(disabled) {
    analyzeBtn.disabled = disabled;
  }

  /**
   * Update the result panel with a probability in [0, 1].
   * probAi = probability the image is AI-generated; Human % = 100 - AI %.
   */
  function showResult(probAi) {
    const p = Math.max(0, Math.min(1, Number(probAi)));
    const pctAiVal = Math.round(p * 100);
    const pctHumanVal = 100 - pctAiVal;

    barAi.style.width = pctAiVal + "%";
    barHuman.style.width = pctHumanVal + "%";
    pctAi.textContent = pctAiVal + "%";
    pctHuman.textContent = pctHumanVal + "%";

    resultLabel.textContent =
      p >= 0.5 ? "Likely AI-generated" : "Likely human";
    setResultVisible(true);
  }

  analyzeBtn.addEventListener("click", async function () {
    if (!selectedFile) return;
    setStatus("Analyzing…");
    setAnalyzeDisabled(true);
    setResultVisible(false);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const res = await fetch("/predict", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Request failed");
      }
      showResult(data.prob_ai);
      setStatus("Done.");
    } catch (err) {
      setStatus("Analysis failed. " + (err.message || "See console."));
      console.error(err);
    } finally {
      setAnalyzeDisabled(!selectedFile);
    }
  });

  fileInput.addEventListener("change", function () {
    const file = this.files && this.files[0];
    selectedFile = file || null;

    if (!file) {
      previewArea.hidden = true;
      previewArea.innerHTML = "";
      setAnalyzeDisabled(true);
      setResultVisible(false);
      setStatus("Choose an image to begin.");
      return;
    }

    const img = document.createElement("img");
    img.alt = "Preview";
    img.src = URL.createObjectURL(file);
    img.onload = function () {
      URL.revokeObjectURL(img.src);
    };
    previewArea.innerHTML = "";
    previewArea.appendChild(img);
    previewArea.hidden = false;
    setAnalyzeDisabled(false);
    setResultVisible(false);
    setStatus("Click Analyze to run detection.");
  });

  setStatus("Choose an image to begin.");
})();
