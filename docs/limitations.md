# Limitations & Known Constraints

1. **Small, exploratory sample sizes:**
   - Phase 0 contains 30 samples (`10` per language).
   - Diagnostic V1 and V2 contain 15 samples per configuration (`5` tasks × `3` languages).
   - These sample sizes support descriptive observations only, not statistically conclusive claims or model rankings.

2. **Pending native-speaker translation review:**
   - All 20 Tamil (`ta`) and Tanglish (`tanglish`) instructions in `data/scenarios.json` remain marked `pending_native_review`.
   - Language-wise performance differences cannot be definitively attributed to model capability until translation equivalence is verified by proficient Tamil/Tanglish speakers.

3. **Single model & local backend:**
   - Only `ollama/qwen3:4b` (`Q4_K_M`) via `Ollama 0.40.19` has been evaluated so far. Results may not generalize to other model families, parameter scales, or quantization levels.

4. **Plain-text reasoning under `reasoning: {"effort": "none"}`:**
   - Setting `extra_body={"reasoning": {"effort": "none"}}` disables Ollama's structured reasoning field on `/v1/chat/completions`, but does **not** disable all model reasoning. `qwen3:4b` still writes lengthy step-by-step planning in plain text, causing truncation at `max_tokens=2048` and high latency at `max_tokens=4096`.

5. **Non-guaranteed determinism:**
   - `temperature=0.0` and `seed=42` are configured as reproducibility settings, not a guarantee of bit-identical execution across runs on local quantized inference.

6. **Scorer limitations:**
   - **CSV-task `final_response_ok`:** On CSV-export tasks (`expected_csv` is not `None`), `final_response_ok` requires only a non-empty final assistant response. It does not verify that prose accurately summarizes the CSV numbers (data correctness is enforced strictly on the CSV artifact itself).
   - **Conservative `LANGUAGE_MISMATCH` heuristic:** Detects Tamil Unicode characters (`\u0B80-\u0BFF`) and a small, explicit `_CONSERVATIVE_TANGLISH_TOKENS` set in `_ENGLISH_ID_FIELDS`. Novel Romanized Tamil spellings outside that list are classified as `WRONG_ARGUMENT` rather than `LANGUAGE_MISMATCH`.
   - **Value-presence checking on text:** `tool_result_ok` and `final_response_ok` verify numeric/string presence rather than full semantic parsing of sentences.

7. **Diagnostic V1 integrity issues:**
   - The preserved Diagnostic V1 run (`reports/diagnostic/`) was affected by a `sales.db` row-duplication bug (100 rows instead of 20) and pre-audit scorer weaknesses. Use Diagnostic V2 (`reports/diagnostic_v2/`) for verified measurements, and do not interpret V1-to-V2 differences as model improvement.

8. **Local infrastructure interruptions:**
   - Evaluation on local laptop hardware took ~138–315s per sample on average. Diagnostic V2 Config B experienced 4 server-restart interruptions on in-progress batches (recorded separately under `infrastructure_events` and re-run cleanly).

9. **Not production-ready:**
   - TAM-ToolBench is an early research proof-of-concept and evaluation harness, not a production benchmark service or deployment-ready agent framework.
