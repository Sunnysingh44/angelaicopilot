---
name: AngelInvestorCopilot Project Rules
alwaysApply: true
---

# AngelInvestorCopilot - Project Context

## Mandatory Coding Standard
The authoritative development standard is:

AI Coding Standard v1.0.txt

It is located in the project root.

Always read and follow this document before proposing or implementing code changes.
It takes precedence over generic coding preferences.

Do not duplicate or override its requirements.

## Project Purpose
AngelInvestorCopilot is a UK angel investment document intelligence platform.

It analyses investment data rooms containing PDF, DOCX and XLSX documents.

Its purpose is to:
- Summarise investment opportunities.
- Identify investment merits and risks.
- Highlight missing information.
- Generate due diligence questions.
- Analyse valuations, cap tables and shareholder agreements.
- Assess SEIS/EIS eligibility and compatibility.

## Project Architecture
The main application is under app/.

Existing components include:
- agents/
- api/
- core/
- database/
- embeddings/
- llm/
- models/
- parsers/
- pipeline/
- prompts/
- rag/
- services/
- utils/

Inspect actual files before describing or changing architecture.

## Important Development Rules

1. Existing implementation is the source of truth for current functionality.
2. Never assume functionality is missing without inspecting the relevant code.
3. Never invent modules, classes, functions or architecture.
4. Reuse existing functionality wherever possible.
5. Preserve existing tests and working functionality.
6. Make small, incremental changes.
7. Ask before significant architectural changes.
8. Explain proposed changes before implementing them.
9. Keep the user informed and provide commands one step at a time.

## UK Investment Context

Pay particular attention to:
- SEIS and EIS eligibility.
- HMRC advance assurance.
- Share classes and investor rights.
- Pre-money and post-money valuations.
- Dilution and option pools.
- EMI options.
- Shareholder agreements.
- Investment agreements.
- Cap tables.

Distinguish verified facts from assumptions and identify missing evidence.

## Testing

The previously established test baseline was 44 passing tests.

Verify the current baseline before relying on that figure.

Run relevant tests after changes and preserve existing functionality.
