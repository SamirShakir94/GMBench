# Reproduce the figures

From the repository root, using the local virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r plot_scripts\requirements.txt
.\.venv\Scripts\python.exe plot_scripts\make_plots.py
```

The script reads the three canonical experiment manifests and their saved turn journals. It verifies model-level scores, generated-token totals, response counts and correct prefixes against the existing audited summaries. It does not call models or modify benchmark records. Existing aggregate thinking-token and work analyses must be present under `analysis/`.

Figures are written to `plots/` as PNG, PDF and SVG; the gallery is `plots/index.html`. Numeric exports and source hashes are in `plots/data/`. Models are ordered by assumed effective size, largest first, and quantization is ordered 2/4/8-bit. Re-running replaces only generated figure outputs.

The additional grouped model-work figure, inserted between the formula and the accuracy–work scatter in the presentation, is generated separately:

```powershell
.\.venv\Scripts\python.exe plot_scripts\model_work_bars.py
```

It reads the verified `plots/data/model_summary.csv` and saves `plots/07a_model_work_by_quantization` as PNG, PDF and SVG. Labels show two decimals and the vertical scale is linear.
