# Full-history Rubick examples

```powershell
.\.venv\Scripts\python.exe -m pip install -r pdf_scripts\requirements.txt
.\.venv\Scripts\python.exe pdf_scripts\rubick_examples.py
```

Requires the benchmark's existing `jsonschema` dependency and Arial/Consolas fonts from Windows. Outputs two PDFs to `../pdf/`, directly under Downloads and outside the repository; staging files and verification receipts go to `tmp/pdfs/rubick/`.

The two cases use the same 29-turn S3T1 action track, at 8-bit: Gemma 12B is correct on all 29 turns, while Gemma E4B is correct on the first 28 and fails at assembly on the final turn. The failure creates the scepter but leaves all four ingredient holders as `rubick` instead of `combined`.

The script re-scores every turn and verifies all 58 messages in each saved final request against the recorded actions and previous outputs. Each PDF presents the system prompt, a separate story-setup section, the numbered action/response turns, then the actual final response. A note explains that setup and the first action shared the original first user message. This is a display separation only. Narration uses readable prose and states use indented JSON. Overview annotations are explicitly separate from the model input. Long JSON lines wrap visually; exact original request and response JSON, plus verification hashes, are embedded as PDF attachments. These are deliberately selected explanatory examples, not estimates of typical model behavior.
