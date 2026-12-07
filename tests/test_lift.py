"""Tests that need no model, GPU or network: schema building, input loading and output helpers."""

import json

import pypdfium2 as pdfium
import pytest
from click.testing import CliRunner
from PIL import Image

from lift.extract import resolve_schema
from lift.input import load_file, load_image, parse_range_str
from lift.model.util import detect_repeat_token, scale_to_fit
from lift.output import load_output
from lift.schema_builder import list_schemas, rows_to_schema, schema_to_rows, validate_schema
from lift.scripts.extract_cli import main as extract_cli
from lift.settings import settings

ROWS = [
    {"field": "invoice_number", "type": "string", "description": "The invoice ID", "required": True},
    {"field": "total", "type": "number", "description": "", "required": False},
    {"field": "customer.name", "type": "string", "description": "", "required": True},
    {"field": "items[].sku", "type": "string", "description": "", "required": False},
    {"field": "tags", "type": "string[]", "description": "", "required": False},
]


def test_rows_to_schema_builds_nested_objects_and_arrays():
    schema = rows_to_schema(ROWS)
    props = schema["properties"]
    assert schema["required"] == ["invoice_number"]
    assert props["invoice_number"] == {"type": "string", "description": "The invoice ID"}
    assert props["customer"]["properties"]["name"] == {"type": "string"}
    assert props["customer"]["required"] == ["name"]
    assert props["items"]["type"] == "array"
    assert props["items"]["items"]["properties"]["sku"] == {"type": "string"}
    assert "required" not in props["items"]["items"]
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}


def test_schema_to_rows_round_trips():
    assert schema_to_rows(rows_to_schema(ROWS)) == ROWS


@pytest.mark.parametrize(
    "rows",
    [
        [{"field": "", "type": "string"}],
        [{"field": "a", "type": "string"}, {"field": "a", "type": "string"}],
        [{"field": "a", "type": "date"}],
        [{"field": "1bad", "type": "string"}],
        [{"field": "items[]", "type": "string"}],
        [{"field": "a", "type": "string"}, {"field": "a.b", "type": "string"}],
    ],
    ids=["empty", "duplicate", "unknown-type", "bad-name", "array-without-child", "leaf-as-object"],
)
def test_rows_to_schema_rejects_bad_rows(rows):
    with pytest.raises(ValueError):
        rows_to_schema(rows)


def test_schema_to_rows_rejects_unsupported_constructs():
    with pytest.raises(ValueError):
        schema_to_rows({"type": "object", "properties": {"a": {"type": "string", "enum": ["x"]}}})


def test_validate_schema():
    assert validate_schema(rows_to_schema(ROWS)) is None


def test_bundled_schemas_resolve():
    names = list_schemas()
    assert names, f"no schemas in {settings.SCHEMA_DIR}"
    for name in names:
        assert resolve_schema(name)["type"] == "object"


def test_resolve_schema_accepts_inline_json_and_files(tmp_path):
    schema = rows_to_schema(ROWS)
    assert resolve_schema(json.dumps(schema)) == schema
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(schema))
    assert resolve_schema(str(path)) == schema
    with pytest.raises(ValueError):
        resolve_schema("no-such-schema")


def test_parse_range_str():
    assert parse_range_str("0,2-4,3") == [0, 2, 3, 4]


def test_load_image_upscales_small_images(tmp_path):
    path = tmp_path / "small.png"
    Image.new("RGB", (100, 200), "white").save(path)
    image = load_image(str(path))
    assert image.mode == "RGB"
    assert min(image.size) == settings.MIN_IMAGE_DIM


def test_load_file_renders_pdf_pages(tmp_path):
    path = tmp_path / "doc.pdf"
    pdf = pdfium.PdfDocument.new()
    for _ in range(3):
        pdf.new_page(612, 792)
    pdf.save(str(path))
    pdf.close()

    assert len(load_file(str(path), {})) == 3
    images = load_file(str(path), {"page_range": "0,2"})
    assert len(images) == 2
    assert min(images[0].size) >= settings.MIN_PDF_IMAGE_DIM


def test_scale_to_fit_snaps_to_grid_within_max():
    image = scale_to_fit(Image.new("RGB", (3000, 2000)))
    width, height = image.size
    assert width % 28 == 0 and height % 28 == 0
    assert width * height <= 1088 * 1408


def test_detect_repeat_token():
    assert detect_repeat_token("abc" * 50)
    assert not detect_repeat_token("The quick brown fox jumps over the lazy dog.")


def test_load_output():
    assert load_output('{"a": 1}') == {"a": 1}
    assert load_output("not json") is None


def test_extract_cli_help():
    result = CliRunner().invoke(extract_cli, ["--help"])
    assert result.exit_code == 0, result.output
    assert "--schema" in result.output
