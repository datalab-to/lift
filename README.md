<p align="center">
  <img src="assets/datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">Datalab</h1>
<p align="center">
  <strong>State of the art models for document intelligence</strong>
</p>
<p align="center">
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg" alt="Code License"></a>
  <a href="https://www.datalab.to/pricing?utm_source=gh-lift&utm_medium=readme"><img src="https://img.shields.io/badge/Model%20License-OpenRAIL--M-blue.svg" alt="Model License"></a>
  <a href="https://www.datalab.to/community?utm_source=gh-lift&utm_medium=readme"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
  <a href="https://huggingface.co/datalab-to/lift"><img src="https://img.shields.io/badge/Models-Hugging%20Face-yellow" alt="Models"></a>
</p>
<p align="center">
  <a href="https://www.datalab.to/?utm_source=gh-lift&utm_medium=readme"><img src="https://img.shields.io/badge/Homepage-datalab.to-blue" alt="Homepage"></a>
  <a href="https://docs.datalab.to"><img src="https://img.shields.io/badge/Docs-Read%20the%20docs-blue" alt="Docs"></a>
  <a href="https://www.datalab.to/playground?utm_source=gh-lift&utm_medium=readme"><img src="https://img.shields.io/badge/Datalab%20Playground-Try%20it-orange" alt="Datalab Playground"></a>
</p>

<hr/>

# lift

lift extracts structured JSON from PDFs and images by passing a schema. It's a 9B vision model that returns a JSON object matching your schema, with schema-constrained decoding guaranteeing valid output.

- **Accurate** - 90.2% field accuracy on a 225-document extraction benchmark (see [Benchmarks](#benchmarks))
- **Fast** - 9.5s median latency per document, served with vLLM on a single GPU
- **Any JSON schema** - pass a file, an inline string or a saved schema name
- **Multi-page documents in a single pass**, including values that span pages
- **Two inference modes** - local (HuggingFace) and remote (vLLM server)
- **CLI** for single files, inline schemas, or whole directories
- **Schema Studio** - a Streamlit app to build, save, and test schemas against your documents

<p align="center">
  <img src="assets/extraction-example.png" alt="lift extracting schema-aligned JSON from an invoice" width="48%"/>
  <img src="assets/accuracy.png" alt="Extraction accuracy benchmark" width="48%"/>
</p>

## Try Datalab's Managed Platform

Our managed platform runs improved extraction with higher accuracy than the open weights, plus per-field verification, citations, and confidence scores. If you have high volume workloads, we offer a batch processing service that has processed 1B+ pages in a day at peak.

The Datalab API turns documents into verifiable knowledge your agents act on. Every result traces back to its page and position, and one API can parse, extract, fill and edit documents.

Get started with **about 5,000 free convert pages every month** (work email): [sign up](https://www.datalab.to/?utm_source=gh-lift&utm_medium=readme) (takes under 30 seconds) or try lift in our [public playground](https://www.datalab.to/playground?utm_source=gh-lift&utm_medium=readme).

Commercial self-hosting requires a license: see [Commercial usage](#commercial-usage). For on-prem licensing, [contact us](https://www.datalab.to/contact?utm_source=gh-lift-onprem&utm_medium=readme).

## Quickstart

```shell
pip install lift-pdf

# With vLLM (recommended, lightweight install)
lift_vllm
lift_extract input.pdf ./output --schema schema.json

# With HuggingFace (requires torch)
pip install lift-pdf[hf]
lift_extract input.pdf ./output --schema schema.json --method hf
```

`lift_vllm` starts the `vllm/vllm-openai:v0.22.0` Docker image on an NVIDIA GPU. On first use, the server (or the `hf` method) downloads the [`datalab-to/lift`](https://huggingface.co/datalab-to/lift) weights, about 19GB.

## Tested versions

| | Tested |
|---|---|
| Python | 3.12 and later (CI runs 3.12) |
| vLLM image | `vllm/vllm-openai:v0.22.0` |
| transformers (`hf` method) | 5.2.0 and later |
| Models | Hugging Face `datalab-to/lift`, `main` branch (not pinned to a revision) |

## Usage

### Installation

```bash
# Base install (for vLLM backend)
pip install lift-pdf

# With HuggingFace backend (includes torch, transformers)
pip install lift-pdf[hf]

# With the Schema Studio app
pip install lift-pdf[app]

# With all extras
pip install lift-pdf[all]
```

If you're using the HuggingFace method, we also recommend installing [flash attention](https://github.com/Dao-AILab/flash-attention) for better performance.

From source:

```bash
git clone https://github.com/datalab-to/lift.git
cd lift
uv sync
source .venv/bin/activate
```

### Schemas

A schema is standard JSON Schema. Keep it simple: `string`, `number`, `integer`, `boolean`, arrays of those, arrays of objects, and nested objects are all supported. Avoid `enum`, `anyOf`/`oneOf`, `$ref`, and `additionalProperties`; the schema-constrained decoder skips schemas it can't compile, which weakens the output guarantee.

```json
{
  "type": "object",
  "properties": {
    "invoice_number": {"type": "string", "description": "Invoice identifier"},
    "total": {"type": "number", "description": "Total amount due"},
    "line_items": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "description": {"type": "string"},
          "amount": {"type": "number"}
        }
      }
    }
  },
  "required": ["invoice_number", "total"]
}
```

Write a `description` for any field whose name isn't self-explanatory. Mark a field `required` only when it must appear; fields genuinely absent from a document come back `null`.

### CLI

Process single files or entire directories:

```bash
# Single file, with the vLLM server (see below for how to launch it)
lift_extract input.pdf ./output --schema schema.json

# Inline JSON schema
lift_extract scans/ ./output --schema '{"type": "object", "properties": {...}}'

# A schema saved by name in the schemas/ directory, limited to some pages
lift_extract input.pdf ./output --schema invoice --page-range 0-5,8

# Process a whole directory with the local HuggingFace model
lift_extract ./documents ./output --schema schema.json --method hf
```

Options:

- `--schema TEXT` (required): a path to a JSON schema file, an inline JSON string, or the name of a saved schema in the schema library.
- `--method [hf|vllm]`: inference method (default: `vllm`).
- `--page-range TEXT`: page range for PDFs, e.g. `"0-5,7,9-12"` (PDFs only).
- `--max-output-tokens INTEGER`: maximum number of output tokens.

### From Python

```python
from lift import extract

# schema: a dict, a path to a .json file, an inline JSON string, or a library name
result = extract("document.pdf", "schema.json")
if result.extraction is not None:
    data = result.extraction  # dict matching the schema
```

Pass a reused model - `from lift.model import InferenceManager; model=InferenceManager(method="hf")` - to load weights in-process and reuse them across calls, and `page_range="0-5"` to limit PDF pages. Set `VLLM_API_BASE` to target a remote server.

### Output

For each processed file, `lift_extract` writes to the output directory:

- `<filename>.json`: the extraction matching your schema
- `<filename>_metadata.json`: page count, token count, and error info (with the raw model output when extraction fails, for debugging)

### Schema Studio

Launch the interactive app to build, save, and test extraction schemas against your documents (requires `pip install lift-pdf[app]`):

```bash
lift_app
```

### vLLM server

For production deployments or batch processing, launch the vLLM server:

```bash
lift_vllm                # defaults to H100 settings
lift_vllm --gpu a100-80  # tune batch settings for your GPU
```

This launches a Docker container with optimized inference settings, automatically scaling batch size to your GPU's VRAM. Supported GPUs: `h100`, `a100-80`, `a100`/`a100-40`, `l40s`, `a10`, `l4`, `4090`, `3090`, `t4`.

### Configuration

Settings can be configured via environment variables or a `local.env` file:

```bash
# Model settings
MODEL_CHECKPOINT=datalab-to/lift
MAX_OUTPUT_TOKENS=12384
TORCH_DEVICE=cuda:0     # pin the HF backend to a device

# vLLM settings
VLLM_API_BASE=http://localhost:8000/v1
VLLM_MODEL_NAME=lift
VLLM_GPUS=0
```

## Serving the model yourself

To run the model on your own server without this package, see
[docs/self-hosting.md](docs/self-hosting.md): tested server commands, the exact prompts, sampling
settings and how to parse the output.

## Benchmarks

| Model | Size | Field accuracy | Full-document accuracy | Median latency* |
|---|---|---:|---:|---:|
| Datalab API | — | 95.9% | 44.4% | 30.8s |
| Gemini Flash 3.5 | — | 91.3% | 40.0% | 28.1s |
| **lift** | 9B | **90.2%** | 20.9% | 9.5s |
| Azure Content Understanding | — | 83.4% | 22.2% | 73.7s |
| NuExtract3 | 4B | 81.5% | 8.4% | 8.3s |
| Qwen3.5-9B | 9B | 76.32% | 24.0% | 16.8s |

225 documents of 6–64 pages, ~11,000 scored fields, deterministic exact-match scoring. \* Per document, 8 concurrent requests; local models served with vLLM on a single GPU. Full results, the latency chart and how the benchmark is built: [docs/benchmarks.md](docs/benchmarks.md).

## Troubleshooting

- **Extraction is `None`, or the CLI says "Extraction failed".** Inspect `raw` in `<filename>_metadata.json`. It is usually truncated output on a very long document: limit pages with `--page-range`, split the document, or raise `--max-output-tokens`.
- **Connection errors with the default `vllm` method.** No server is running at `VLLM_API_BASE` (default `http://localhost:8000/v1`). Start one with `lift_vllm` on a GPU machine, point `VLLM_API_BASE` at a remote server, or use `--method hf`.
- **"HuggingFace backend requires additional dependencies".** Install the extra: `pip install lift-pdf[hf]`.
- **"Schema failed validation with error ..., skipping guardrails".** The schema couldn't be compiled for constrained decoding, so the output isn't guaranteed to match it. Remove `enum`, `anyOf`/`oneOf`, `$ref` and `additionalProperties`.
- **Long documents fail on your own vLLM server.** All pages of a document go in one request, about 1,000 tokens a page. Start the server with a large `--max-model-len`; `lift_vllm` uses 131072.

Something else? Ask in the [Slack community](https://www.datalab.to/community?utm_source=gh-lift&utm_medium=readme) or open a [GitHub issue](https://github.com/datalab-to/lift/issues).

## License

| Part | Where it comes from | License |
|---|---|---|
| Code (this repository, the `lift-pdf` package) | GitHub, PyPI | [Apache 2.0](LICENSE) |
| Model weights | [Hugging Face](https://huggingface.co/datalab-to/lift) | Modified OpenRAIL-M: [MODEL_LICENSE](MODEL_LICENSE) |

## Commercial usage

The code is Apache 2.0. The model weights use a modified OpenRAIL-M license: free for research,
personal use, and startups under $5M in funding or revenue, and not for use that competes with the
Datalab API. To remove the OpenRAIL license requirements, or for broader commercial licensing,
see our [pricing page](https://www.datalab.to/pricing?utm_source=gh-lift&utm_medium=readme).

## Community

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=gh-lift&utm_medium=readme) to ask questions, share what you're building and hear about new releases. Report bugs and request features in [GitHub issues](https://github.com/datalab-to/lift/issues).

## Credits

Thank you to the following open source projects:

- [Huggingface Transformers](https://github.com/huggingface/transformers)
- [vLLM](https://github.com/vllm-project/vllm)
- [Qwen 3.5](https://github.com/QwenLM/Qwen3)
