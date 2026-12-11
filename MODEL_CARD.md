---
license: other
license_name: datalab-openrail-m
license_link: LICENSE
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - pdf
  - extraction
  - structured-data
  - json
---

<!--
  The model card of https://huggingface.co/datalab-to/lift. Its source is MODEL_CARD.md in
  https://github.com/datalab-to/lift; edit it there. The "Model card" workflow uploads it as README.md.
-->

<p align="center">
  <img src="datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">lift</h1>
<p align="center">
  <a href="https://github.com/datalab-to/lift"><img src="https://img.shields.io/badge/GitHub-lift-black?logo=github" alt="GitHub"></a>
  <a href="https://pypi.org/project/lift-pdf/"><img src="https://img.shields.io/pypi/v/lift-pdf" alt="PyPI"></a>
  <a href="https://www.datalab.to/pricing?utm_source=hf-lift&utm_medium=model-card"><img src="https://img.shields.io/badge/Model%20License-OpenRAIL--M-blue.svg" alt="Model License"></a>
  <a href="https://www.datalab.to/community?utm_source=hf-lift&utm_medium=model-card"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
</p>

lift is a 9B vision-language model from [Datalab](https://www.datalab.to/?utm_source=hf-lift&utm_medium=model-card)
that pulls structured JSON out of PDFs and images. Pass the page images and any JSON schema, and one
call returns a JSON object matching it. It reads multi-page documents in a single pass, including
values that span pages. With schema-constrained decoding, the output is valid, well-typed JSON.

<p align="center">
  <img src="accuracy.png" alt="Extraction accuracy benchmark" width="720"/>
</p>

## Intended use

- **For:** extracting fields from documents such as invoices, papers, forms, statements and
  contracts, as JSON matching a schema you write.
- **Not for:** schemas that rely on `enum`, `anyOf`/`oneOf`, `$ref` or `additionalProperties`,
  which constrained decoding can't compile. For the hardest documents or large volumes, use the
  hosted [Datalab API](https://www.datalab.to/?utm_source=hf-lift&utm_medium=model-card): higher
  accuracy, per-field verification, citations and confidence scores. Try it in the
  [free playground](https://www.datalab.to/playground?utm_source=hf-lift&utm_medium=model-card).

## Quickstart

The [`lift-pdf`](https://github.com/datalab-to/lift) package starts a vLLM server, renders the pages,
sends the prompt and parses the output for you:

```shell
pip install lift-pdf
lift_vllm                                              # starts vLLM in Docker on an NVIDIA GPU
lift_extract input.pdf ./output --schema schema.json   # writes output/input.json
```

```python
from lift import extract
from lift.model import InferenceManager

model = InferenceManager(method="vllm")   # or method="hf" to load the weights in-process (pip install lift-pdf[hf])
result = extract("document.pdf", "schema.json", model=model)
print(result.extraction)
```

`extract` accepts the schema as a dict, a path to a `.json` file, an inline JSON string, or the name
of a saved schema. A schema is standard JSON Schema: `string`, `number`, `integer`, `boolean`, arrays
and nested objects. Write a `description` for any field whose name isn't self-explanatory; fields
absent from a document come back `null`.

## Serving the model without the package

Any OpenAI-compatible server works. With vLLM:

```bash
docker run --runtime nvidia --gpus device=0 -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 --ipc=host vllm/vllm-openai:v0.22.0 --model datalab-to/lift --no-enforce-eager \
  --max-num-seqs 64 --dtype bfloat16 --max-model-len 131072 --max_num_batched_tokens 8192 \
  --gpu-memory-utilization .85 --enable-prefix-caching \
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 861696}' --served-model-name lift
```

Send one user message with every page image first, in page order, then the prompt. Sample greedily
(`temperature=0`, `top_p=0.1`) with up to 12,384 output tokens, and constrain the output with
`response_format` set to your schema, with `null` allowed for every leaf property. Use this prompt
exactly, with `{schema}` replaced by your schema as JSON indented by 2 spaces; the model was trained
on it:

````text
Extract structured data from this document according to the provided JSON schema.  The document is provided as images, in page order.

## JSON Schema
```json
{schema}
```

## Instructions
- Return a JSON object matching the schema
- Use the correct type for each field (string, number, array)
````

The output is one JSON object matching the schema; parse it with `json.loads`.

The full guide, with image sizes, the retry behavior and a complete request:
[Serving lift yourself](https://github.com/datalab-to/lift/blob/master/docs/self-hosting.md).

## Tested versions

| Backend | Tested version |
|---|---|
| vLLM | `vllm/vllm-openai:v0.22.0` |
| transformers | 5.2.0 and later (`pip install lift-pdf[hf]`) |

## Benchmarks

| Model | Size | Field accuracy | Full-document accuracy | Median latency* |
|---|---|---:|---:|---:|
| Datalab API | — | 95.9% | 44.4% | 30.8s |
| Gemini Flash 3.5 | — | 91.3% | 40.0% | 28.1s |
| **lift** | 9B | **90.2%** | 20.9% | 9.5s |
| Azure Content Understanding | — | 83.4% | 22.2% | 73.7s |
| NuExtract3 | 4B | 81.5% | 8.4% | 8.3s |
| Qwen3.5-9B | 9B | 76.32% | 24.0% | 16.8s |

A 225-document extraction benchmark (6–64 pages per document, ~11,000 scored fields) with
adversarial cases planted throughout: cross-page values, exhaustive lists, fields that must be left
null, near-miss distractors and multi-source aggregation. Scoring is deterministic exact-match
against ground truth (numeric tolerance, normalized strings). All models receive the same rendered
page images and extract each document in a single pass. \* Per document, 8 concurrent requests;
lift, Qwen3.5-9B and NuExtract3 served with vLLM on a single GPU, the others via API. Latency varies
with hardware and load; treat it as relative.

<p align="center">
  <img src="latency.png" alt="Latency benchmark" width="720"/>
</p>

Full results: [benchmarks](https://github.com/datalab-to/lift/blob/master/docs/benchmarks.md).

## Model details

- **Architecture:** Qwen3.5 vision-language architecture (`Qwen3_5ForConditionalGeneration`),
  9.65B parameters in bf16.
- **Training:** document page images and a JSON schema in, a JSON object matching the schema out.
- **Fine-tuning:** for help fine-tuning on your own data, or to use our managed training stack,
  email hi@datalab.to.

## License

The model weights use a modified OpenRAIL-M license ([LICENSE](LICENSE)): free for research,
personal use, and startups under $5M in funding or revenue, and not for use that competes with the
Datalab API. For broader commercial licensing, see our
[pricing page](https://www.datalab.to/pricing?utm_source=hf-lift&utm_medium=model-card).
The `lift-pdf` code is Apache 2.0.

## Community

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=hf-lift&utm_medium=model-card)
for questions and release news. Report bugs in
[GitHub issues](https://github.com/datalab-to/lift/issues). Changes to the Datalab platform are in
the [changelog](https://docs.datalab.to/platform/changelog).

## Credits

- [Huggingface Transformers](https://github.com/huggingface/transformers)
- [vLLM](https://github.com/vllm-project/vllm)
- [Qwen 3.5](https://github.com/QwenLM/Qwen3)
