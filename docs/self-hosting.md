# Serving lift yourself

The `lift-pdf` package starts a vLLM server and sends it your pages for you. This page is for
running the model without it: your own vLLM server, called from your own code. Everything here
matches what `lift-pdf` sends; the source is `lift/model/vllm.py`, `lift/prompts.py`,
`lift/input.py` and `lift/scripts/vllm_launcher.py` in this repo.

Weights: [`datalab-to/lift`](https://huggingface.co/datalab-to/lift) (bf16 safetensors, 9.65B
parameters, for vLLM and transformers).

## Tested versions

| Backend | Tested version | Notes |
|---|---|---|
| vLLM | `vllm/vllm-openai:v0.22.0` | The image `lift_vllm` runs. |

## Start a server

### vLLM (NVIDIA GPU)

```bash
docker run --runtime nvidia --gpus device=0 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 --ipc=host \
  vllm/vllm-openai:v0.22.0 \
  --model datalab-to/lift \
  --no-enforce-eager \
  --max-num-seqs 64 \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max_num_batched_tokens 8192 \
  --gpu-memory-utilization .85 \
  --enable-prefix-caching \
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 861696}' \
  --served-model-name lift
```

This is the command `lift_vllm` runs (with `sudo`) for its default GPU, an H100 80GB.

- **`--max-model-len 131072`:** every page of a document goes in one request, at about 1,000
  tokens a page, so the context window bounds the document length. The model's hybrid attention
  keeps the KV cache small, so a large window is cheap.
- **`--max-num-seqs` and `--max_num_batched_tokens`:** `lift_vllm --gpu <name>` scales them to the
  GPU's memory, from 64 and 8192 on an 80GB GPU. Supported names: `h100`, `a100-80`, `a100`,
  `a100-40`, `l40s`, `a10`, `l4`, `4090`, `3090`, `t4`.
- **`--mm-processor-kwargs`:** caps each page at 861,696 pixels.
- **`--served-model-name lift`:** the name `lift-pdf` requests (`VLLM_MODEL_NAME`). Use the same
  name in your requests.
- **MTP:** `lift_vllm --mtp` adds `--speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'`.
  It is off by default because it is unstable with vLLM.

## Send a request

Send one user message: every page image first, in page order, as base64 PNG data URLs, then the
prompt. Constrain the output with `response_format` (see [Structured output](#structured-output)).

````python
import base64
import copy
import json
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

schema = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string", "description": "Invoice identifier"},
        "total": {"type": "number", "description": "Total amount due"},
    },
    "required": ["invoice_number", "total"],
}

PROMPT = """Extract structured data from this document according to the provided JSON schema.  The document is provided as images, in page order.

## JSON Schema
```json
{schema}
```

## Instructions
- Return a JSON object matching the schema
- Use the correct type for each field (string, number, array)"""


def nullable(node):
    """Allow null for every string, number, integer and boolean property, as lift-pdf does."""
    if isinstance(node, dict):
        for spec in (node.get("properties") or {}).values():
            if isinstance(spec, dict) and spec.get("type") in ("string", "number", "integer", "boolean"):
                spec["type"] = [spec["type"], "null"]
        for value in node.values():
            nullable(value)
    elif isinstance(node, list):
        for value in node:
            nullable(value)
    return node


pages = ["page-1.png", "page-2.png"]
content = [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()}}
    for p in pages
]
content.append({"type": "text", "text": PROMPT.replace("{schema}", json.dumps(schema, indent=2))})

response = client.chat.completions.create(
    model="lift",
    messages=[{"role": "user", "content": content}],
    max_tokens=12384,
    temperature=0.0,
    top_p=0.1,
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "DynamicModel", "schema": nullable(copy.deepcopy(schema))},
    },
)
raw = response.choices[0].message.content
````

### Prompts

Use this prompt exactly, as the package sends it, with `{schema}` replaced by your schema as JSON
indented by 2 spaces (`json.dumps(schema, indent=2)`). Note the two spaces after the first
sentence. The model was trained on it, and other wording gives worse output.

| Task | Prompt | Max tokens |
|---|---|---:|
| Extract a document | `DIRECT_EXTRACTION_PROMPT` in `lift/prompts.py`, below | 12,384 |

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

### Images and sampling

- **Resolution:** render PDF pages at 96 DPI, or higher if needed so the shorter side is at least
  692 pixels. Flatten annotations and form fields first. Scale images whose shorter side is under
  692 pixels up to 692 (`lift/input.py`).
- **Image size:** each image is then resized to at most 1088 × 1408 pixels in area (at least
  1408 × 28), with both sides multiples of 28, keeping the aspect ratio
  (`lift/model/util.py:scale_to_fit`). A US Letter page at 96 DPI becomes 812 × 1064. The server's
  `max_pixels` then caps it at 861,696 pixels.
- **Sampling:** greedy (`temperature=0`, `top_p=0.1`). When the output ends in a repeated
  sequence, or the request fails, `lift-pdf` retries up to 6 times (`MAX_VLLM_RETRIES`) with
  `top_p=0.95` and the temperature raised by 0.2 each time, up to 0.8. After a failed request it
  waits 2, 4, 6... seconds first.

### Structured output

`lift-pdf` constrains the output to your schema with `response_format`:

1. Build a Pydantic model from the schema with `json_schema_to_pydantic.create_model`, and take
   its `model_json_schema()`.
2. Allow `null` for every `string`, `number`, `integer` and `boolean` property
   (`make_properties_nullable` in `lift/model/vllm.py`), so fields missing from the document can be
   `null`.
3. Send it as
   `{"type": "json_schema", "json_schema": {"name": <model name>, "schema": <that schema>}}`.

The example above skips step 1 and sends your schema with only the `null` change; the Pydantic
round trip adds titles and `"default": null` to optional fields. If the schema can't be compiled
this way, `lift-pdf` sends the request without `response_format`.
Keep schemas to `string`, `number`, `integer`, `boolean`, arrays and nested objects; avoid `enum`,
`anyOf`/`oneOf`, `$ref` and `additionalProperties`.

## Parse the output

The output is one JSON object matching the schema:

```json
{"invoice_number": "INV-0042", "total": 1250.0}
```

Parse it with `json.loads`. `lift.output.load_output` does the same and returns `None` when the
output isn't valid JSON, usually because a long document ran out of output tokens. Installing
`lift-pdf` for this alone is fine: the base install has no ML dependencies.
