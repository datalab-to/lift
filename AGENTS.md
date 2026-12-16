# lift

lift extracts structured JSON from PDFs and images by passing a schema: a 9B vision model, plus the
package that renders pages, calls the model through vLLM or transformers, and parses the output.
Published to PyPI as `lift-pdf`; the weights are
[`datalab-to/lift`](https://huggingface.co/datalab-to/lift) on Hugging Face. User documentation:
the [README](README.md) and [docs/](docs/).

## Layout

| Path | What it is |
| --- | --- |
| `lift/` | The library: `extract.py` (entry point), `input.py` (PDF and image loading), `prompts.py`, `settings.py` |
| `lift/model/` | Inference: `vllm.py` (OpenAI-compatible client, constrained decoding, retries), `hf.py` (transformers), `util.py` (image sizing) |
| `lift/scripts/` | The CLI entry points: `lift_extract`, `lift_vllm` (starts the vLLM container), `lift_app` (Schema Studio) |
| `lift/schemas/` | Saved schemas, referenced by name |
| `tests/` | Schema building, input loading and output helpers; no model, GPU or network |
| `docs/` | Self-hosting guide and benchmarks |
| `MODEL_CARD.md` | Source of the Hugging Face model card |

## Setup and checks

```bash
uv sync --frozen --group dev   # what CI installs
uv run pytest                  # what CI runs on every PR, on Ubuntu and Windows
```

The repo has no linter or formatter configured.

## Rules

- Follow the [org guide](https://github.com/datalab-to/.github/blob/main/CONTRIBUTING.md).
  Write PR descriptions with the headings in the PR template.
- Title PRs as Conventional Commits, `<type>(<scope>): <description>`; the guide lists the types.
  Add a scope naming the part of the repo you changed, usually a package or top-level folder
  (`fix(cli): ...`); leave it out only when no single part fits. PRs are squash-merged, so the
  title becomes the commit message.
- Keep each PR to one change. Match the patterns and tests near the code you change, and don't
  reformat unrelated files.
- Run the smallest relevant checks first, and say in the PR which checks you didn't run and why.
- Don't bump the version or edit `CHANGELOG.md` unless a maintainer asks: merging a version bump
  publishes to PyPI. When asked, load the `release` skill.
- When you change a CLI flag, Python API or output format, update the README and the
  `lift-extraction` skill to match.
- Don't commit model weights, API keys, or sample documents you don't have the rights to share.
- `MODEL_CARD.md` is the source of the Hugging Face card. Edit it there, never on the Hub; a
  maintainer uploads it with the "Model card" workflow. When you change a tested version (a bound
  in `pyproject.toml`, the vLLM image in `lift/scripts/vllm_launcher.py`), update the Tested
  versions tables in the README, `MODEL_CARD.md` and `docs/self-hosting.md` in the same PR.
- Take prompts, image sizes and sampling settings from the package's code, never from the Hub's
  generated "Use this model" snippets. When you change `lift/prompts.py`, `lift/model/util.py`,
  `lift/input.py`, the sampling in `lift/model/vllm.py` or the server flags in
  `lift/scripts/vllm_launcher.py`, update `docs/self-hosting.md` and `MODEL_CARD.md` to match.

## Skills

Skills live in `.agents/skills/`; `.claude/skills` is a link to the same folder.

- `lift-extraction`: extract structured data from documents with the local lift model.
- `datalab-api`: extract through the hosted Datalab API, with a helper script, when no GPU is
  available or results need verification.
- `release`: bump the version and write the changelog section.
