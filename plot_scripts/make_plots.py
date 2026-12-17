"""Reproduce the seven descriptive research figures from canonical saved runs.

No network, model calls, rescoring, or changes to the saved benchmark records.
Run from any directory: python path/to/plot_scripts/make_plots.py
"""
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "plots"
MODELS = ["Gemma 4 12B", "Qwen3.5 9B", "Gemma 4 E4B", "Qwen3.5 4B", "Qwen3.5 2B"]
SHORT = ["Gemma 4\n12B", "Qwen3.5\n9B", "Gemma 4\nE4B", "Qwen3.5\n4B", "Qwen3.5\n2B"]
PREFIXES = ["gemma4-12b", "qwen35-9b", "gemma4-e4b", "qwen35-4b", "qwen35-2b"]
CONDITIONS = ["2-bit", "4-bit", "8-bit"]
MANIFESTS = [
    "experiments/gguf-q2k-prefix-thinking-v1.json",
    "experiments/five-model-int4-results.json",
    "experiments/int8-prefix-thinking-v1.json",
]
COLORS = {"2-bit": "#C46B28", "4-bit": "#367D9C", "8-bit": "#378466"}
MARKERS = {"2-bit": "o", "4-bit": "s", "8-bit": "^"}
MODEL_COLORS = ["#66548E", "#227C9D", "#A44A68", "#5C8C44", "#BB7839"]
BINS = [0, 8192, 16384, 24576, 32768, 49152, 65536, float("inf")]
BIN_LABELS = ["0–8", "8–16", "16–24", "24–32", "32–48", "48–64", "64+"]
FIGURES = []


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def write_csv(name, rows):
    path = OUT / "data" / name
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_index(filename):
    return {(r["model"], "2-bit" if r["condition"] == "Q2_K" else r["condition"]): r
            for r in read(filename)["models"]}


def load_data():
    thinking = metric_index("analysis/thinking-token-results.json")
    prefixes = metric_index("analysis/first-error-results.json")
    work = metric_index("analysis/model-work-results.json")
    calibration = read("analysis/qwen35-9b-tps-3090-v1-results.json")
    factors = dict(zip(CONDITIONS, [r["relative_decode_time_per_token_q8_reference"]
                                  for r in calibration["results"]], strict=True))
    assert [r["quantization"] for r in calibration["results"]] == ["Q2_K", "Q4_K_M", "Q8_0"]
    summary, turns = {}, []
    for condition, manifest in zip(CONDITIONS, MANIFESTS, strict=True):
        plan = read(manifest)
        assert plan["status"] == "complete"
        for model in plan["models"]:
            name = next(n for p, n in zip(PREFIXES, MODELS, strict=True) if model["label"].startswith(p))
            key = name, condition
            paths = model.get("runs") or ([s["run"] for s in model["shards"]]
                                          if model.get("shards") else [model["run"]])
            correct = authored = returned = output = 0
            clean_prefixes, track_ids, request_ids = [], set(), set()
            for relative in paths:
                run = ROOT / relative
                saved = json.loads((run / "summary.json").read_text(encoding="utf-8"))
                run_returned = 0
                for track in saved["tracks"]:
                    track_id = track["track_id"]
                    assert track_id not in track_ids
                    track_ids.add(track_id)
                    latest = {}
                    journal = run / "tracks" / track_id / "turns.jsonl"
                    for line in journal.read_text(encoding="utf-8").splitlines():
                        row = json.loads(line)
                        latest[row["turn"]] = row
                    length = track["authored_turns"]
                    authored += length
                    n_correct = sum(r.get("score", 0) == 1 for r in latest.values())
                    assert n_correct == track["correct_turns"]
                    correct += n_correct
                    first = next((i for i in range(1, length + 1)
                                  if latest.get(i, {}).get("score", 0) != 1), None)
                    assert first == track["first_incorrect_turn"]
                    clean_prefixes.append(first - 1 if first else length)
                    for row in latest.values():
                        if not isinstance(row.get("assistant_message"), str):
                            continue  # No measurable input/output usage for a missing response.
                        assert row["request_id"] not in request_ids
                        request_ids.add(row["request_id"])
                        prompt = row["usage"]["prompt_tokens"]
                        generated = row["usage"]["completion_tokens"]
                        assert type(prompt) is int and prompt > 0
                        assert type(generated) is int and generated >= 0
                        returned += 1
                        run_returned += 1
                        output += generated
                        turns.append(dict(model=name, quantization=condition, track=track_id,
                                          turn=row["turn"], input_tokens=prompt,
                                          output_tokens=generated, correct=int(row.get("score", 0) == 1)))
                assert run_returned == saved["responses_received"]
            assert len(track_ids) == 36 and authored == 964
            assert returned == work[key]["returned_responses"] == thinking[key]["returned_responses"]
            assert output == work[key]["total_output_tokens"]
            clean = sum(clean_prefixes) / 36
            assert abs(clean - prefixes[key]["mean_correct_turns_before_first_error"]) < 1e-10
            thought = thinking[key]["mean_thinking_tokens_per_returned_response"]
            mean_output = output / returned
            assert 0 <= thought <= mean_output
            raw_work = work[key]["mean_work_trillion_parameter_tokens_per_response"]
            summary[key] = dict(model=name, quantization=condition, authored_turns=authored,
                                returned_responses=returned, correct_turns=correct,
                                accuracy_percent=100 * correct / authored,
                                mean_correct_prefix=clean, mean_output_tokens=mean_output,
                                mean_thinking_tokens=thought, mean_other_tokens=mean_output - thought,
                                raw_work=raw_work, speed_multiplier=factors[condition],
                                adjusted_work=raw_work * factors[condition])
    assert len(summary) == 15 and len(turns) == 14304
    assert summary["Gemma 4 12B", "2-bit"]["returned_responses"] == 808
    expected_8 = {r["label"]: r["correct_turns"]
                  for r in read("analysis/int8-prefix-thinking-v1-results.json")["models"]}
    expected_2 = {r["label"]: r["correct_turns"]
                  for r in read("analysis/gguf-q2k-prefix-thinking-v1-results.json")["models"]}
    for condition, filename, expected in [("2-bit", MANIFESTS[0], expected_2),
                                           ("8-bit", MANIFESTS[2], expected_8)]:
        for model in read(filename)["models"]:
            name = next(n for p, n in zip(PREFIXES, MODELS, strict=True) if model["label"].startswith(p))
            assert summary[name, condition]["correct_turns"] == expected[model["label"]]
    for model in read(MANIFESTS[1])["models"]:
        assert summary[model["name"], "4-bit"]["correct_turns"] == model["correct_turns"]
    return summary, turns


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": "#303D49",
                         "text.color": "#24323E", "xtick.color": "#394B59",
                         "ytick.color": "#394B59", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "figure.facecolor": "white"})


def axis(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEE5EA", linewidth=0.8)


def save(fig, name, note=""):
    # Presentation exports omit footnotes; preserve them as speaker-note references.
    if note:
        (OUT / "data" / f"{name}_notes.txt").write_text(note + "\n", encoding="utf-8")
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{extension}", dpi=190, facecolor="white")
    FIGURES.append(name)
    plt.close(fig)


def basic_bars(summary, metric, title, ylabel, name, maximum, note):
    fig, ax = plt.subplots(figsize=(11.5, 6.7))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.23)
    fig.suptitle(title, x=0.09, y=0.95, ha="left", fontsize=19, weight="bold")
    x, width = np.arange(5), 0.24
    for j, quant in enumerate(CONDITIONS):
        values = [summary[m, quant][metric] for m in MODELS]
        bars = ax.bar(x + (j - 1) * width, values, width, color=COLORS[quant], label=quant)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=4, fontsize=9)
    ax.set_xticks(x, SHORT)
    ax.set_xlabel("Model")
    ax.set_ylim(0, maximum)
    axis(ax, ylabel)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01))
    save(fig, name, note)


def accuracy_8(summary):
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.82, bottom=0.22)
    fig.suptitle("8-bit benchmark accuracy", x=0.10, y=0.95, ha="left", fontsize=21, weight="bold")
    values = [summary[m, "8-bit"]["accuracy_percent"] for m in MODELS]
    bars = ax.bar(np.arange(5), values, width=0.60, color=COLORS["8-bit"])
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=7, fontsize=13, weight="bold")
    ax.set_xticks(np.arange(5), SHORT)
    ax.set_xlabel("Model")
    ax.set_ylim(0, 100)
    axis(ax, "Exact-state accuracy (%)")
    save(fig, "01_accuracy_8bit", "964 authored turns per model · 36 tracks · 3 story families\n"
         "Turn-weighted exact-state match; one sampled run per track, not repeated-trial estimates.")


def context_plot(turns, selected_models=None):
    counts, successes = defaultdict(int), defaultdict(int)
    for row in turns:
        b = next(i for i in range(7) if BINS[i] <= row["input_tokens"] < BINS[i + 1])
        key = row["model"], row["quantization"], b
        counts[key] += 1
        successes[key] += row["correct"]
    exported = []
    models = selected_models or MODELS
    single = len(models) == 1
    fig, axes = plt.subplots(1, len(models), figsize=(12, 7) if single else (19, 6.8), sharey=True)
    axes = np.atleast_1d(axes)
    left = 0.085 if single else 0.055
    fig.subplots_adjust(left=left, right=0.97 if single else 0.985, bottom=0.20, top=0.76, wspace=0.14)
    title = f"{models[0]}: accuracy versus input context" if single else "Accuracy versus occupied input context"
    fig.suptitle(title, x=left, y=0.965, ha="left", fontsize=21 if single else 23, weight="bold")
    for col, model in enumerate(models):
        top = axes[col]
        if not single:
            top.set_title(model, fontsize=13)
        for quant in CONDITIONS:
            n = [counts[model, quant, b] for b in range(7)]
            accuracy = [100 * successes[model, quant, b] / n[b] if n[b] else np.nan for b in range(7)]
            top.plot(range(7), accuracy, color=COLORS[quant], linewidth=1.7, label=quant)
            for b, number in enumerate(n):
                if number:
                    top.scatter(b, accuracy[b], marker=MARKERS[quant], s=18 + 0.14 * number,
                                facecolor="white" if number < 20 else COLORS[quant],
                                edgecolor=COLORS[quant], linewidth=1.1, zorder=5)
                exported.append(dict(model=model, quantization=quant, bin=BIN_LABELS[b],
                                     returned_responses=number, correct=successes[model, quant, b],
                                     accuracy_percent=accuracy[b] if number else ""))
        top.set_ylim(-3, 103)
        top.set_yticks([0, 25, 50, 75, 100])
        tick_labels = [f"{label}k" if label != "64+" else "64k+" for label in BIN_LABELS]
        top.set_xticks(range(7), tick_labels, rotation=45, ha="right", fontsize=10)
        axis(top, "Accuracy (%)" if col == 0 else "")
    handles = [Line2D([], [], color=COLORS[q], marker=MARKERS[q], label=q) for q in CONDITIONS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, 0.91), ncol=3, frameon=False)
    sample_handles = [Line2D([], [], color="#647B8A", marker="o", linestyle="",
                             markersize=np.sqrt(18 + 0.14 * n), label=f"{n} turns")
                      for n in [10, 100, 500]]
    fig.legend(handles=sample_handles, loc="upper right", bbox_to_anchor=(0.98, 0.91),
               ncol=3, frameon=False, title="Larger points = more turns")
    fig.text(0.53, 0.035, "Occupied input context (tokens; 1k = 1,024)", ha="center", fontsize=12)
    save(fig, "04_qwen4b_accuracy_vs_context" if single else "05_accuracy_vs_context")
    if not single:
        write_csv("context_bins.csv", exported)


def token_plot(summary):
    fig, ax = plt.subplots(figsize=(12, 7.3))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.24)
    fig.suptitle("Generated tokens per turn", x=0.09, y=0.95, ha="left", fontsize=21, weight="bold")
    x, width = np.arange(5), 0.24
    for j, quant in enumerate(CONDITIONS):
        thought = [summary[m, quant]["mean_thinking_tokens"] for m in MODELS]
        other = [summary[m, quant]["mean_other_tokens"] for m in MODELS]
        positions = x + (j - 1) * width
        ax.bar(positions, thought, width, color=COLORS[quant], label=quant)
        upper = ax.bar(positions, other, width, bottom=thought, color=COLORS[quant],
                       alpha=0.38, hatch="///", edgecolor=COLORS[quant])
        ax.bar_label(upper, labels=[f"{a + b:,.0f}" for a, b in zip(thought, other, strict=True)],
                     padding=5, fontsize=9)
    ax.set_xticks(x, SHORT)
    ax.set_xlabel("Model")
    ax.set_ylim(0, 7600)
    axis(ax, "Mean generated tokens per turn")
    legend = ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01))
    ax.add_artist(legend)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#647B8A", label="Thinking"),
                       Patch(facecolor="#C6D0D7", hatch="///", edgecolor="#647B8A",
                             label="Other output + control tokens")],
              frameon=False, ncol=2, bbox_to_anchor=(0.36, 1.005), loc="lower left", fontsize=9)
    save(fig, "06_output_tokens", "Thinking counts use explicit API usage or audited token spans; conventions differ across backends, so the split is approximate.\n"
         "Other includes final text, control tokens and unclassified malformed output. Labels show total output, including capped replies.\n"
         "Averages: 964 returned turns per condition, except Gemma 12B 2-bit (808). Missing replies are not treated as zero-token outputs.")


def work_plot(summary):
    fig, ax = plt.subplots(figsize=(12, 7.4))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.76, bottom=0.20)
    fig.suptitle("Accuracy versus estimated model work", x=0.09, y=0.955,
                 ha="left", fontsize=21, weight="bold")
    for i, model in enumerate(MODELS):
        for quant in CONDITIONS:
            row = summary[model, quant]
            ax.scatter(row["adjusted_work"], row["accuracy_percent"], s=115,
                       color=MODEL_COLORS[i], marker=MARKERS[quant],
                       edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 65)
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_ylim(-4, 100)
    ax.set_xlabel("Estimated model work per turn\n(trillion weighted parameter-tokens; log scale)")
    axis(ax, "Exact-state accuracy (%)")
    model_handles = [Line2D([], [], color=c, marker="o", linestyle="", label=m)
                     for m, c in zip(MODELS, MODEL_COLORS, strict=True)]
    quant_handles = [Line2D([], [], color="#566674", marker=MARKERS[q], linestyle="", label=q)
                     for q in CONDITIONS]
    fig.legend(handles=model_handles, ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.90), loc="upper center", fontsize=10)
    fig.legend(handles=quant_handles, ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.855), loc="upper center", fontsize=10)
    save(fig, "07_accuracy_vs_work", "Estimated model work = effective active parameters × mean total output tokens × relative time/token multiplier; excludes prefill, attention and serving overhead. Not measured FLOPs or energy.\n"
         "Multipliers: 0.608 / 0.739 / 1.000, shown rounded. Qwen 9B GGUF calibration on RTX 3090 is transferred to all models and main AWQ 4/8-bit runs.\n"
         "Gemma 12B 2-bit cost averages 808 returned replies; accuracy still uses all 964 authored turns. Treat cross-backend comparisons as descriptive.")


def gallery():
    thumbs = []
    for name in FIGURES:
        with Image.open(OUT / f"{name}.png") as source:
            thumb = ImageOps.contain(source.convert("RGB"), (1050, 620))
        tile = Image.new("RGB", (1090, 665), "#EEF2F5")
        tile.paste(thumb, ((1090 - thumb.width) // 2, 20))
        thumbs.append(tile)
    sheet = Image.new("RGB", (2180, 665 * ((len(thumbs) + 1) // 2)), "#EEF2F5")
    for i, tile in enumerate(thumbs):
        sheet.paste(tile, ((i % 2) * 1090, (i // 2) * 665))
    sheet.save(OUT / "overview.png")
    cards = "\n".join(f'<section><h2>{name.replace("_", " ")}</h2>'
                       f'<a href="{name}.png"><img src="{name}.png" alt="{name}"></a>'
                       f'<p><a href="{name}.pdf">PDF</a> · <a href="{name}.svg">SVG</a></p></section>'
                       for name in FIGURES)
    (OUT / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>GMBench figures</title>'
        '<style>body{font:16px system-ui;background:#eef2f5;color:#24323e;max-width:1450px;margin:32px auto;padding:0 20px}'
        'section{background:white;padding:20px;margin:28px 0;border-radius:12px}img{width:100%;height:auto}'
        'h2{font-size:20px}a{color:#227c9d}</style><h1>GMBench — seven research figures</h1>'
        '<p>Descriptive single-run results. Failure-type analysis is deferred. See README.md for methods and limitations.</p>'
        + cards, encoding="utf-8")


def main():
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    style()
    summary, turns = load_data()
    write_csv("model_summary.csv", [summary[m, q] for m in MODELS for q in CONDITIONS])
    write_csv("context_turns.csv", turns)
    accuracy_8(summary)
    basic_bars(summary, "accuracy_percent", "Accuracy across quantization levels", "Exact-state accuracy (%)",
               "02_accuracy_by_quantization", 100,
               "All conditions: 964 authored turns per model. Context failures and subsequent unattempted turns count as incorrect.\n"
               "2-bit uses GGUF Q2_K / llama.cpp; 4/8-bit use AWQ / vLLM. Prefix cache: off at 4-bit, on at 2/8-bit. Bit width is not the only changed condition.")
    basic_bars(summary, "mean_correct_prefix", "Correct turns before the first mistake",
               "Average correct turns\nbefore the first mistake", "03_correct_prefix", 22,
               "Mean over 36 tracks per model. A first-turn error contributes 0; a perfect track contributes its full observed length.\n"
               "This measures the observed correct prefix, not an uncensored time to failure. Track lengths vary; same tracks across all models.")
    context_plot(turns, ["Qwen3.5 4B"])
    context_plot(turns)
    token_plot(summary)
    work_plot(summary)
    gallery()
    inputs = MANIFESTS + ["analysis/thinking-token-results.json", "analysis/first-error-results.json",
                          "analysis/model-work-results.json", "analysis/qwen35-9b-tps-3090-v1-results.json"]
    metadata = dict(generated_at=datetime.now(timezone.utc).isoformat(), figures=FIGURES,
                    verified_conditions=15, context_response_rows=len(turns),
                    accuracy_denominator_per_condition=964,
                    source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in inputs},
                    matplotlib_version=matplotlib.__version__)
    (OUT / "data/provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
