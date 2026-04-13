const API_BASE = "http://127.0.0.1:8000";

const form = document.getElementById("sentiment-form");
const reviewInput = document.getElementById("review-text");
const lengthSelect = document.getElementById("length-type");
const ratingInput = document.getElementById("rating");
const analyzeBtn = document.getElementById("analyze-btn");
const statusMessage = document.getElementById("status-message");
const outputContent = document.getElementById("output-content");
const modelInfoDiv = document.getElementById("model-info");

function setStatus(message, isError = false) {
  statusMessage.textContent = message || "";
  statusMessage.classList.toggle("error", !!isError);
}

function renderOutput(result) {
  const sentiment = result.sentiment || "unknown";
  const sentimentClass =
    sentiment === "positive"
      ? "sentiment-positive"
      : sentiment === "negative"
      ? "sentiment-negative"
      : "sentiment-neutral";

  const keywords = (result.keywords || []).map(
    (kw) => `<span class="keyword-badge">${kw}</span>`
  );

  outputContent.innerHTML = `
    <div class="sentiment-label">
      <span>Predicted Sentiment:</span>
      <span class="sentiment-pill ${sentimentClass}">${sentiment.toUpperCase()}</span>
    </div>
    <p><span class="confidence">Confidence:</span> ${result.confidence.toFixed(
      2
    )}%</p>
    <p>Model Used: <strong>${result.model_name || "N/A"}</strong></p>
    ${
      keywords.length
        ? `<p class="keywords">Highlighted Keywords (attention): ${keywords.join(
            " "
          )}</p>`
        : `<p class="keywords">Highlighted Keywords: <span style="color:#9ca3af;">not available for this prediction</span></p>`
    }
  `;
}

async function fetchModelInfo() {
  try {
    const resp = await fetch(`${API_BASE}/model-info`);
    if (!resp.ok) return;
    const info = await resp.json();
    modelInfoDiv.innerHTML = `
      <p><span>Best Model:</span> ${info.model_name}</p>
      <p><span>Accuracy:</span> ${info.accuracy.toFixed(
        2
      )}% · <span>F1-score:</span> ${info.f1_score.toFixed(2)}%</p>
    `;
  } catch (err) {
    // Silent failure for model-info; backend might still be starting.
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const text = reviewInput.value.trim();
  if (!text) {
    setStatus("Please enter a review or excerpt before analyzing.", true);
    return;
  }

  let rating = ratingInput.value ? Number(ratingInput.value) : null;
  if (ratingInput.value && (rating < 1 || rating > 5)) {
    setStatus("Rating must be between 1 and 5.", true);
    return;
  }

  const payload = {
    text,
    review_length_type: lengthSelect.value || null,
    rating: rating,
  };

  try {
    analyzeBtn.disabled = true;
    setStatus("Analyzing sentiment, please wait...");

    const resp = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!resp.ok) {
      const errorBody = await resp.json().catch(() => ({}));
      const message =
        errorBody.detail || "The server returned an error while predicting.";
      throw new Error(message);
    }

    const result = await resp.json();
    renderOutput(result);
    setStatus("Analysis complete.");
  } catch (err) {
    setStatus(err.message || "Unable to analyze sentiment.", true);
  } finally {
    analyzeBtn.disabled = false;
  }
});

// Fetch model metadata on load
fetchModelInfo();

