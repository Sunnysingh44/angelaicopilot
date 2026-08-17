# Angel Investor Parser

A Python library for parsing various document types into Markdown format.

## Features

- Parse PDF documents
- Parse Word documents (.docx)
- Parse PowerPoint presentations (.pptx)
- Parse Excel files (.xlsx)
- Consistent output format (Markdown)
- Deterministic parsing results

## Installation

```bash
pip install -e .
```

## Usage

```python
from app.parsers import parse

# Parse a document
result = parse("document.pdf")
print(result.markdown)
print(result.metadata)
```

## Supported Formats

- PDF (.pdf)
- Word (.docx)
- PowerPoint (.pptx)
- Excel (.xlsx)

## Testing

Run all tests:

```bash
pytest tests/
```

Run specific tests:

```bash
pytest tests/unit/test_xlsx_parser.py
```

## License

MIT
