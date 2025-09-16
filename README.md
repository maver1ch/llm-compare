OCR Comparison App (OpenAI vs. Gemini)
======================================

Desktop Tkinter app to compare per-image OCR text from two sources (OpenAI vs. Gemini),
use Gemini 2.0 Flash to list mathematical-content differences, let a teacher choose
per-difference resolutions, and build the final merged output (using Gemini as base).

Features
- Load a CSV of OCR pairs (`image, openai_result, gemini_result, ...`).
- Show the cut image and both OCR texts side-by-side.
- “Compare with LLM” calls Gemini 2.0 Flash to detect ONLY math-content differences.
- Handle additions/removals (one side has extra bullet/segment).
- Edit each difference and pick: use Gemini, OpenAI, or a custom fix.
- “Build Final Output” merges choices into a final string (base = Gemini).
- If both inputs are empty/non‑math → final output is null.
- Flag low confidence when there are too many mismatches.

Project Layout
- `comparison_app.py` – Tkinter UI app
- `llm_comparator.py` – Gemini 2.0 Flash comparator + merge/confidence logic
- `config.py` – reads `.env` and exposes `GEMINI_API_KEY`
- `requirements.txt` – Python deps
- `Data/cut_images_third/` – input images used by the CSV
- `merged_ocr_results.csv` – sample CSV (optional)
- `comparison_results.json` – saved results from the app (optional)

Prerequisites
- Python 3.10+
- Git LFS (for large image files)
- A Google API key with access to Gemini 2.0 Flash

Setup
1) Clone and enter folder
   - `git clone https://github.com/maver1ch/llm-compare.git`
   - `cd llm-compare`

2) (Windows) Create and activate venv
   - `python -m venv .venv`
   - `.venv\\Scripts\\activate`

3) Install deps
   - `pip install -r requirements.txt`

4) Configure environment
   - Create a `.env` file in this folder (same level as `config.py`) with:
     - `GEMINI_API_KEY=YOUR_KEY_HERE`

Run
- `python comparison_app.py`

Usage
1) On launch, the app tries to load `merged_ocr_results.csv`.
   - CSV columns expected: `image, openai_result, gemini_result, ...`
   - Images should exist under `Data/cut_images_third/<image>`.
2) Select an item on the left to see image + two OCR texts.
3) Click “Compare with LLM” to get differences (array-only JSON internally).
4) Double‑click a difference to edit and choose resolution (Gemini/OpenAI/Custom).
5) Click “Build Final Output” to merge choices into the final text (base = Gemini).
6) Click “Save Results” to write `comparison_results.json`.
7) Use “Export Report” to export CSV/JSON summary.

Notes
- If both inputs are non‑math/empty, final output becomes null.
- When differences overwhelm the structure, the app flags low confidence.
- `.gitignore` excludes `.env` and temp files; do NOT commit secrets.

Troubleshooting
- JSON parse error on compare: comparator now strips code fences and extracts the
  first JSON array. If issues persist, ensure `GEMINI_API_KEY` is valid.
- Missing images: ensure files referenced by CSV exist in `Data/cut_images_third/`.
- Windows Tkinter: Tkinter ships with Python for Windows; if import fails, verify
  your Python installation.

License
- See repository settings. Secrets and large binary outputs are excluded.

