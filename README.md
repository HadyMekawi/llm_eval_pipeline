# evalpipe: LLM evaluation & regression pipeline

[![LLM regression gate](https://github.com/HadyMekawi/llm_eval_pipeline/actions/workflows/eval.yml/badge.svg)](https://github.com/HadyMekawi/llm_eval_pipeline/actions/workflows/eval.yml)

Every time you change a prompt, swap a model, or Google's free tier quietly moves `gemini-flash-latest` to a new
version, this tells you **what got worse, by how much, and whether it's real or noise**. Then it blocks the merge.

How it works:
1. A suite (`suites/*.yaml`) lists test cases and how to score them.
2. The runner sends each case to the model (async, cached, with retries) and scores the answers.
3. The run is saved as JSON and compared with `baselines/<suite>.json`.
4. The gate writes `report.md` and `report.html` and exits 0 (pass) or 1 (regression).

## Quick start (offline, no API key)

```bash
pip install -e ".[dev]"
evalpipe gate suites/freight_basic.yaml --model mock:v1 --baseline fixtures/mock_baseline.json
evalpipe gate suites/freight_basic.yaml --model mock:v2 --baseline fixtures/mock_baseline.json
pytest -q
```

The first gate passes, because `fixtures/mock_baseline.json` is a `mock:v1` run. The second one fails with 3 new failures and a
real score drop. Open `reports/report.html` to see why.

## Real models

| Spec | Key | Notes |
|---|---|---|
| `gemini:auto` | `GEMINI_API_KEY` (also reads `Gemini_API_KEY`) | Free tier. A busy model (429/5xx) gets a 1.5 s wait and one retry, then the next model in this order: `gemini-flash-latest`, `gemini-2.5-flash`, `gemini-flash-lite-latest`, `gemini-2.5-flash-lite`, `gemini-2.0-flash`. 404 skips, 400/401/403 stop. |
| `gemini:gemini-flash-lite-latest` | same | That model first, then the chain. With `GEMINI_STRICT=1`: that model only. |
| `anthropic:<model-id>` | `ANTHROPIC_API_KEY` | Paid option. |
| `openai:<model>` | `OPENAI_API_KEY` | Set `OPENAI_BASE_URL` for Ollama / vLLM / LM Studio (no key needed locally). |

Put your key in a `.env` file in the project folder (it is git-ignored and loaded automatically):

```
GEMINI_API_KEY=your-key
```

Then run the suite and, once the results look right, make that run the baseline and commit `baselines/freight_basic.json`:

```bash
GEMINI_STRICT=1 evalpipe run suites/freight_basic.yaml --model gemini:gemini-flash-lite-latest --judge gemini:gemini-flash-lite-latest
evalpipe accept runs/freight_basic/<that-run>.json
```

The committed `baselines/freight_basic.json` is a real run of `gemini:gemini-flash-lite-latest` with 3 repeats per case.
Re-accept it whenever you change the suite or switch models.

### Fallback vs. clean comparisons (the one real trade-off)
Fallback is right for a product in production: a customer's run should never fail because one model is busy.
In an eval it's a trap, because if half the cases were answered by `flash-lite` the score is no longer about the
model you meant to test. Every case records `model_used`, and the gate warns when a run was served by more than one
model. For gating, use `GEMINI_STRICT=1` (the CI workflow does). For a "what will customers actually get" check,
run without it.

## Writing a suite

```yaml
name: my-suite
judge_model: gemini:gemini-flash-lite-latest
repeats: 1
thresholds: {min_pass_rate: 0.8, max_score_drop: 0.02, max_new_failures: 0, max_latency_increase_pct: 50}
system: "..."
cases:
  - id: detention-math
    tags: [math]
    prompt: "..."
    scorers:
      - {type: regex, pattern: '\$?175\b'}
      - {type: llm_judge, rubric: "...", must_cover: [hold], threshold: 0.75}
  - id: lumper
    matrix: [{amount: "185.00"}, {amount: "240.50"}]
    prompt: "... ${{amount}} ..."
    scorers: [{type: contains, value: ["{{amount}}"]}]
```

`repeats` runs each case several times and a case passes on a majority of samples. Use 3 for real models: Gemini gives different answers to the same prompt even at temperature 0, and with 1 repeat the gate fails on chance.
`matrix` runs one case template over many inputs, giving `lumper[0]`, `lumper[1]` and so on.

**Scorers:** `exact`, `contains` (all/any, partial credit), `not_contains`, `regex`, `json_schema` (required keys,
types, enums; strips ```` ``` ```` fences), `max_words`, `similarity` (token F1 vs `reference`), `max_latency_ms`,
`llm_judge` (a 1 to 5 rubric grade, mapped to 0 to 1), `json_path` (checks a field in a JSON answer, see below). Each has a `threshold`; a case passes when all its scorers pass. Add your own with
`@scorer("name")` in `evalpipe/scorers.py`.

## Testing a document-reading prompt

`suites/freight_docs.yaml` tests a prompt that reads freight PDFs and answers in JSON. The prompt goes in as the user
message, then each PDF as `File: <name>` plus the file, then the brokerage, shipper and customer rate. The checks look
at the fields in the JSON answer. The 9 cases cover a shortage, refused pallets, a clean delivery, a lumper receipt, a
carrier overbill, detention math, a missing rate con, no customer rate and an instruction hidden in a POD.

The suite uses `suites/freight_prompt.txt` if it exists (it is git-ignored, so a private production prompt never
lands in the repo) and falls back to the public `suites/freight_prompt_example.txt`. With 3 repeats on `gemini-flash-lite-latest` the example
prompt passes all 9 cases. Before its lumper line was added it missed the lumper company on the receipt, which is
what the `lumper_payee` case is there to catch.

```bash
python tools/make_docs.py
GEMINI_STRICT=1 evalpipe gate suites/freight_docs.yaml --model gemini:gemini-flash-lite-latest --concurrency 1
```

If your prompt lives in a JavaScript file as `const SYSTEM` and `const SCHEMA`, `tools/sync_prompt.py` copies it out
with Node so the eval tests exactly what is deployed. Any extra arguments are text to remove from the prompt:

```bash
python tools/sync_prompt.py path/to/worker.js suites/freight_prompt.txt
```

`make_docs.py` rebuilds the test PDFs in `suites/freight_pdfs/`.

To test a prompt change before deploying it, save the new prompt to a file and gate it against the baseline:

```bash
evalpipe gate suites/freight_docs.yaml --system-file new_prompt.txt --model gemini:gemini-flash-lite-latest --concurrency 1
```

Changing the system prompt does not change a case's fingerprint, so every case is still compared with the baseline.

`json_path` examples:

```yaml
- {type: json_path, path: "invoice.hold", equals: true}
- {type: json_path, path: "checks[*].level", none_equals: stop}
- {type: json_path, path: "carrier_pay.status", matches: "hold"}
- {type: json_path, path: "checks[*]", where: {level: [warn, stop], detail: "385"}}
- {type: json_path, path: "documents[*].fields[*]", where: {label: "payee", value: "capstone"}}
```

`[*]` walks every item of a list. In `where`, a list means one of these values and a string is a case-insensitive
regex.

## How the gate decides

| Rule | Fails when |
|---|---|
| New failures | a case that passed on the baseline fails now (more than `max_new_failures`) |
| Pass-rate floor | candidate pass rate < `min_pass_rate` |
| Score drop | mean per-case delta is below negative `max_score_drop` **and** the 95% paired-bootstrap CI is entirely below 0 |
| Latency | p50 latency up more than `max_latency_increase_pct` |
| Errors | any case errored (a provider failure is a failure) |

Small drops whose CI crosses 0 are reported as warnings ("likely noise"), not failures. With ~10 cases the CI is wide.
Below about 30 cases, trust the per-case "new failure" rule more than the averages.

If a case's prompt, reference or scorers change, its fingerprint changes. It's then shown as `changed` and left
out of the stats instead of being compared against an outdated baseline.

## CI
`.github/workflows/eval.yml` has two jobs:

1. `unit-tests` runs `ruff` and `pytest` on Python 3.10, 3.11, 3.12 and 3.13. It needs no keys.
2. `gate` runs `suites/freight_docs.yaml` on Gemini in strict mode and fails the run on a regression.

It runs on every push to `main` and every pull request that touches the code, suites, tools or tests, once a day at
04:17 UTC, and on demand from the Actions tab. The daily run is the drift check: if Google changes the model behind
an alias and the answers get worse, that day's run fails and GitHub emails you. Only one live gate runs at a time, so
two runs never compete for the same free-tier quota.

The gate needs two repository secrets: `GEMINI_API_KEY` and `FREIGHT_PROMPT` (the prompt text, written to
`suites/freight_prompt.txt` at run time). Without them it is skipped. The markdown report appears on the run page
and the HTML report is uploaded as the `eval-report` artifact. Dependabot keeps the GitHub Actions versions current.

**Caching:** `evalpipe run` caches answers in `.evalcache` (keyed on model + prompt + params, expires after
`--cache-ttl-hours`, default 24), so iterating on scorers doesn't re-call the model. `evalpipe gate` does **not**
use the cache unless you pass `--use-cache`: a gate that replays yesterday's answers can't notice that
`gemini-flash-latest` now points to a different model.

## Layout
```
evalpipe/  config.py  providers.py  scorers.py  runner.py  regression.py  report.py  cli.py
suites/freight_docs.yaml     9 cases on PDFs with a JSON answer (the main suite)
suites/freight_prompt_example.txt  public example prompt (a private freight_prompt.txt takes priority)
suites/freight_pdfs/         test PDFs: rate cons, PODs, lumper receipt, carrier invoice, detention request
suites/freight_basic.yaml    11 text cases with a simple prompt (used by the offline demo)
tools/sync_prompt.py         copies a prompt and schema out of a JavaScript file
tools/make_docs.py           builds the test PDFs
.github/workflows/eval.yml   CI: lint, tests on 4 Python versions, live gate on push, PR, daily and on demand
fixtures/mock_responses.yaml offline answers: v1 good, v2 with planted regressions
baselines/freight_docs.json  committed baseline (gemini-flash-lite-latest, 3 repeats)
baselines/freight_basic.json baseline for the text suite
fixtures/mock_baseline.json  baseline for the offline demo
```

## License

MIT, see `LICENSE`.
