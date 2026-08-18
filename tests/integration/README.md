# Integration Tests

This directory contains integration tests for the DocumentPipeline component.

## Overview

These tests verify that the DocumentPipeline works correctly end-to-end with various document formats and that all components integrate properly together.

## Running Tests

To run the integration tests:



## Test Coverage

The integration tests cover:

1. **Basic document processing** - Testing PDF, DOCX, PPTX, and XLSX files
2. **Duplicate handling** - Ensuring same documents aren't processed multiple times
3. **Source integrity** - Verifying checksums match original files
4. **Batch processing** - Testing processing multiple documents at once
5. **Error handling** - Testing behavior with unsupported file types
6. **Pipeline lifecycle** - Testing context manager functionality

## Dependencies

The integration tests require additional dependencies that are not part of the core package:

- `reportlab` - For PDF generation
- `python-docx` - For DOCX processing
- `python-pptx` - For PPTX processing
- `openpyxl` - For XLSX processing

Install them with:
