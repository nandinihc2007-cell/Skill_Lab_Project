# Food Attribute Classification Frontend

Extracted and structured frontend files from Canva Code for **Food Attribute Classification Using a Multi-Scale CNN**.

## Files Included
- `index.html` — Semantic HTML structure for the Attribute Classifier and Architecture & DB Log views.
- `styles.css` — Responsive styling, theme variables, and layout rules.
- `app.js` — Interactive sample selection, file upload preview, threshold slider, and local storage prediction history log (replacing Canva's `/_sdk/data_sdk.js` runtime dependency so it works standalone in any browser or backend setup).

## Running Locally
1. Extract the `.zip` archive.
2. Open `index.html` directly in your browser or run a local server (e.g., VS Code Live Server or `python -m http.server 8000`).
3. To connect your real Python/TensorFlow backend API, replace the `predict()` scoring and `saveRecord()` logic in `app.js` with a `fetch('/predict', ...)` call to your Flask/FastAPI endpoint.
