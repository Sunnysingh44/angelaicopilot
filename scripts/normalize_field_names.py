#!/usr/bin/env python3
"""
Patch script to add field name normalization to the runner.

This script updates scripts/analyse_data_room.py to normalize field names
from the LLM output. The LLM sometimes outputs 'scoring' instead of
'scoring_signals', so we need to rename it before contract validation.

Run this from the repository root:
    python task028_1/normalize_field_names.py
"""

from pathlib import Path


def normalize_field_names():
    """Add field name normalization to the runner."""
    runner_file = Path("scripts/analyse_data_room.py")

    if not runner_file.exists():
        print(f"ERROR: {runner_file} not found")
        return False

    content = runner_file.read_text()
    original_content = content

    # Check if already patched
    if "_normalize_field_names" in content:
        print("✓ Field name normalization already present")
        return True

    # Find the _normalise_contract_output function and add field name normalization
    # Look for the function definition
    if "def _normalise_contract_output" not in content:
        print("⚠ Could not find _normalise_contract_output function")
        return False

    # Add the field name normalization function before _normalise_contract_output
    normalize_func = '''def _normalize_field_names(payload: dict) -> dict:
    """Normalize field names from LLM output.

    The LLM sometimes outputs 'scoring' instead of 'scoring_signals'.
    This function renames common field name variations to the expected names.

    Args:
        payload: The parsed JSON payload from the LLM

    Returns:
        The payload with normalized field names
    """
    # Map of incorrect field names to correct field names
    field_mappings = {
        "scoring": "scoring_signals",
        "score": "scoring_signals",
        "signals": "scoring_signals",
    }

    for wrong_name, correct_name in field_mappings.items():
        if wrong_name in payload and correct_name not in payload:
            logger.info(f"Normalized field name: '{wrong_name}' -> '{correct_name}'")
            payload[correct_name] = payload.pop(wrong_name)

    return payload


'''

    # Insert the function before _normalise_contract_output
    old_marker = "def _normalise_contract_output(text: str) -> str:"
    if old_marker in content:
        content = content.replace(old_marker, normalize_func + old_marker)
        print("✓ Added _normalize_field_names function")
    else:
        print("⚠ Could not find insertion point for _normalize_field_names")
        return False

    # Now update _normalise_contract_output to call _normalize_field_names
    # Find the line where payload is parsed from JSON
    old_parse = "        payload = json.loads(text)\n    except (json.JSONDecodeError, ValueError):\n        return text"
    new_parse = """        payload = json.loads(text)
        payload = _normalize_field_names(payload)
    except (json.JSONDecodeError, ValueError):
        return text"""

    if old_parse in content:
        content = content.replace(old_parse, new_parse)
        print("✓ Updated _normalise_contract_output to normalize field names")
    else:
        print("⚠ Could not find JSON parsing section to update")
        return False

    # Write the updated content
    if content != original_content:
        runner_file.write_text(content)
        print(f"\n✓ Successfully patched {runner_file}")
        print("\nNext steps:")
        print("1. Run: ruff check scripts/analyse_data_room.py")
        print("2. Run: black scripts/analyse_data_room.py")
        print("3. Re-run the analysis:")
        print(
            "   PYTHONPATH=. python scripts/analyse_data_room.py --reindex data/test_data_room/Bug_Biome"
        )
        return True
    else:
        print("\n⚠ No changes were made")
        return False


if __name__ == "__main__":
    success = normalize_field_names()
    exit(0 if success else 1)
