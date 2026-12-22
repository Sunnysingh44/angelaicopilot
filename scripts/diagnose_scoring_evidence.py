#!/usr/bin/env python3
"""Diagnose what evidence is missing for scoring signals.

This script examines the markdown files in your data room and checks for
evidence that would populate each scoring category. It helps you understand
why certain scoring signals are "unknown".

Usage:
    PYTHONPATH=. python scripts/diagnose_scoring_evidence.py data/test_data_room/Astratus
"""

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Evidence patterns for each scoring category and field
EVIDENCE_PATTERNS = {
    "team": {
        "relevant_founder_experience": [
            r"founder.*(?:experience|background|career)",
            r"(?:CEO|CTO|founder).*(?:years|experience)",
            r"previously.*(?:founded|led|managed)",
            r"(?:exit|acquisition|IPO)",
        ],
        "domain_expertise": [
            r"(?:domain|industry|sector).*expertise",
            r"(?:deep|extensive).*knowledge.*(?:in|of)",
            r"(?:specialist|specialized).*in",
        ],
        "complementary_skills": [
            r"(?:technical|business|sales|marketing).*team",
            r"(?:complementary|diverse).*skills",
            r"team.*(?:composition|structure|backgrounds)",
        ],
        "execution_capability": [
            r"(?:delivered|launched|shipped|built)",
            r"(?:track record|proven|demonstrated)",
            r"(?:milestone|achievement|accomplishment)",
        ],
        "material_gaps": [
            r"(?:hiring|recruiting|looking for)",
            r"(?:gap|missing|need).*(?:role|position)",
            r"(?:open position|vacancy)",
        ],
    },
    "market": {
        "market_size_evidence": [
            r"(?:TAM|SAM|SOM|market size).*(?:\$|billion|million)",
            r"(?:total addressable|serviceable).*market",
            r"market.*(?:valued at|worth|size).*\$",
        ],
        "market_growth": [
            r"(?:CAGR|growth rate|growth).*\d+%",
            r"(?:growing|expanding).*market",
            r"(?:forecast|projected).*growth",
        ],
        "customer_demand_evidence": [
            r"(?:LOI|letter of intent|pre-order|waitlist)",
            r"(?:pilot|beta|early).*customer",
            r"(?:demand|interest|traction).*from.*customer",
        ],
        "addressable_opportunity": [
            r"(?:opportunity|potential).*(?:\$|billion|million)",
            r"(?:large|significant|substantial).*market",
            r"(?:untapped|underserved).*market",
        ],
    },
    "product": {
        "problem_clarity": [
            r"(?:problem|pain point|challenge|issue)",
            r"(?:customer|user).*(?:struggle|need|want)",
            r"(?:solve|address|tackle).*(?:problem|challenge)",
        ],
        "solution_strength": [
            r"(?:solution|product|platform|technology)",
            r"(?:unique|innovative|proprietary)",
            r"(?:better|faster|cheaper|superior).*than",
        ],
        "differentiation": [
            r"(?:differentiat|competitive advantage|moat)",
            r"(?:unique|distinctive|proprietary)",
            r"(?:patent|IP|intellectual property)",
        ],
        "product_maturity": [
            r"(?:MVP|prototype|beta|live|production)",
            r"(?:launched|released|deployed)",
            r"(?:development stage|product stage|readiness)",
        ],
        "customer_value_evidence": [
            r"(?:testimonial|case study|success story)",
            r"(?:customer|user).*(?:feedback|review|rating)",
            r"(?:NPS|satisfaction|retention).*score",
        ],
    },
    "traction": {
        "revenue_evidence": [
            r"(?:revenue|ARR|MRR|income).*(?:\$|£|€)",
            r"(?:growing|increasing|scaling).*revenue",
            r"(?:month-over-month|year-over-year).*growth",
        ],
        "customer_base": [
            r"\d+\s*(?:customer|client|user|subscriber)",
            r"(?:customer|client).*base",
            r"(?:enterprise|SMB|consumer).*customer",
        ],
        "customer_growth": [
            r"(?:acquiring|adding|gaining).*customer",
            r"(?:growth|expansion).*rate",
            r"(?:month-over-month|quarterly).*growth",
        ],
        "retention_evidence": [
            r"(?:retention|churn|renewal).*rate",
            r"(?:repeat|returning).*customer",
            r"(?:loyal|sticky).*user",
        ],
        "other_traction": [
            r"(?:partnership|partnership agreement)",
            r"(?:press|media|coverage|award)",
            r"(?:waitlist|interest|sign-up)",
        ],
        "revenue_forecasts": [
            r"(?:forecast|projection|prediction).*revenue",
            r"(?:expected|projected|anticipated).*\$",
            r"(?:financial projection|revenue model)",
        ],
    },
    "business_model": {
        "revenue_model_clarity": [
            r"(?:business model|revenue model|monetization)",
            r"(?:subscription|SaaS|marketplace|licensing)",
            r"(?:pricing|fee|commission).*model",
        ],
        "pricing_evidence": [
            r"(?:pricing|price|cost).*(?:\$|£|€)",
            r"(?:tier|plan|package).*pricing",
            r"(?:per.*month|per.*user|per.*transaction)",
        ],
        "margin_evidence": [
            r"(?:margin|gross margin|profit margin).*%",
            r"(?:COGS|cost of goods|cost of sales)",
            r"(?:profitable|profitability|unit economics)",
        ],
        "scalability": [
            r"(?:scalable|scale|scaling)",
            r"(?:without.*proportional|low.*marginal.*cost)",
            r"(?:automation|efficient).*growth",
        ],
        "repeatability": [
            r"(?:recurring|repeatable|subscription)",
            r"(?:retention|renewal|loyalty)",
            r"(?:LTV|lifetime value|CLV)",
        ],
        "unit_economics": [
            r"(?:unit economics|LTV.*CAC|CAC.*LTV)",
            r"(?:customer acquisition cost|CAC)",
            r"(?:payback period|break-even)",
        ],
    },
    "financials": {
        "actual_revenue_history": [
            r"(?:historical|actual|past).*revenue",
            r"(?:FY|Q[1-4]).*(?:revenue|income).*\$",
            r"(?:financial statement|P&L|income statement)",
        ],
        "profitability_path": [
            r"(?:profitable|profitability|break-even)",
            r"(?:burn rate|runway|cash flow)",
            r"(?:path to|timeline to).*profitab",
        ],
        "cash_runway": [
            r"(?:runway|cash).*(?:month|year)",
            r"(?:cash position|cash balance).*\$",
            r"(?:months of|runway of).*\d+",
        ],
        "financial_controls": [
            r"(?:audit|audited|accounting)",
            r"(?:financial control|internal control)",
            r"(?:CFO|finance team|bookkeeping)",
        ],
        "forecast_quality": [
            r"(?:forecast|projection|budget).*\d+.*year",
            r"(?:assumption|basis).*for.*forecast",
            r"(?:conservative|aggressive|realistic).*forecast",
        ],
    },
    "competitive_position": {
        "competitor_mapping": [
            r"(?:competitor|competition|competitive landscape)",
            r"(?:vs\.|versus|compared to)",
            r"(?:market share|positioning)",
        ],
        "differentiation": [
            r"(?:differentiat|unique|distinctive)",
            r"(?:competitive advantage|moat|barrier)",
            r"(?:better|superior|superior to)",
        ],
        "barriers_to_entry": [
            r"(?:barrier|moat|defensib)",
            r"(?:patent|IP|intellectual property)",
            r"(?:network effect|switching cost)",
        ],
        "ip_position": [
            r"(?:patent|trademark|copyright)",
            r"(?:IP|intellectual property).*(?:portfolio|position)",
            r"(?:filed|granted|pending).*patent",
        ],
        "defensibility": [
            r"(?:defensible|defensib|protect)",
            r"(?:moat|barrier|advantage)",
            r"(?:difficult to replicate|hard to copy)",
        ],
    },
    "valuation": {
        "terms_stated": [
            r"(?:valuation|pre-money|post-money).*(?:\$|£|€)",
            r"(?:raise|funding|round).*(?:\$|£|€)",
            r"(?:equity|shares|ownership).*%",
        ],
        "rationale_provided": [
            r"(?:valuation.*based on|valued at.*because)",
            r"(?:comparable|comps|benchmark)",
            r"(?:multiple|revenue multiple|ARR multiple)",
        ],
        "valuation_vs_traction": [
            r"(?:valuation.*relative to|valuation.*given)",
            r"(?:reasonable|fair|appropriate).*valuation",
            r"(?:premium|discount).*valuation",
        ],
        "external_comparables_used": [
            r"(?:comparable|comp|benchmark).*company",
            r"(?:market multiple|industry multiple)",
        ],
    },
    "risks": {
        "commercial_risk": [
            r"(?:commercial.*risk|market risk|demand risk)",
            r"(?:uncertainty|challenge|threat).*market",
            r"(?:adoption|acceptance).*risk",
        ],
        "financial_risk": [
            r"(?:financial.*risk|cash.*risk|funding risk)",
            r"(?:burn rate|runway|cash flow).*risk",
            r"(?:capital.*require|funding.*need)",
        ],
        "execution_risk": [
            r"(?:execution.*risk|operational risk|delivery risk)",
            r"(?:team.*risk|resource.*risk)",
            r"(?:ability.*to.*execute|capability.*to.*deliver)",
        ],
        "market_risk": [
            r"(?:market.*risk|industry.*risk|sector.*risk)",
            r"(?:market.*size|market.*growth).*risk",
            r"(?:competitive|market dynamics).*risk",
        ],
        "regulatory_risk": [
            r"(?:regulatory|regulation|compliance).*risk",
            r"(?:legal|legal.*risk|regulatory.*hurdle)",
            r"(?:approval|certification|license).*risk",
        ],
        "concentration_risk": [
            r"(?:concentration|dependency|reliance).*risk",
            r"(?:single.*customer|key.*customer).*risk",
            r"(?:customer.*concentration|revenue.*concentration)",
        ],
        "mitigations": [
            r"(?:mitigation|mitigate|reduce.*risk)",
            r"(?:strategy.*to.*address|plan.*to.*mitigate)",
            r"(?:risk.*mitigation|contingency.*plan)",
        ],
    },
    "investment_readiness": {
        "data_room_completeness": [
            r"(?:data room|document room|virtual data room)",
            r"(?:complete|comprehensive|thorough).*documentation",
            r"(?:all.*documents|full.*set.*of.*documents)",
        ],
        "financial_information_available": [
            r"(?:financial.*statement|financial.*model|financial.*projection)",
            r"(?:P&L|balance sheet|cash flow statement)",
            r"(?:historical.*financial|actual.*financial)",
        ],
        "funding_requirement_clear": [
            r"(?:funding.*require|raising.*\$|seeking.*\$)",
            r"(?:round.*size|raise.*amount|funding.*amount)",
            r"(?:Series.*[A-Z]|Seed|Pre-Seed).*round",
        ],
        "use_of_funds_clear": [
            r"(?:use of funds|use of proceeds|allocation)",
            r"(?:spend.*on|invest.*in|allocate.*to)",
            r"(?:breakdown.*of.*use|how.*funds.*will.*be.*used)",
        ],
        "material_dd_gaps": [
            r"(?:due diligence|DD).*gap",
            r"(?:missing.*document|incomplete.*information)",
            r"(?:gap.*in.*documentation|lack.*of.*information)",
        ],
        "seis_eis_information": [
            r"(?:SEIS|EIS|SEIS/EIS)",
            r"(?:advance assurance|HMRC.*assurance)",
            r"(?:tax.*relief|investment.*relief).*scheme",
        ],
    },
}


def load_markdown_files(data_room: Path) -> Dict[str, str]:
    """Load all markdown files from the data room's markdown directory."""
    markdown_dir = Path("data/markdown/test_data_room") / data_room.name

    if not markdown_dir.exists():
        print(f"ERROR: Markdown directory not found: {markdown_dir}")
        print("Run the analysis first to generate markdown files.")
        sys.exit(1)

    files = {}
    for md_file in markdown_dir.rglob("*.md"):
        try:
            content = md_file.read_text(encoding="utf-8")
            # Use relative path from data room
            rel_path = md_file.relative_to(markdown_dir)
            files[str(rel_path)] = content
        except Exception as e:
            print(f"WARNING: Could not read {md_file}: {e}")

    return files


def check_evidence(content: str, patterns: List[str]) -> Tuple[bool, List[str]]:
    """Check if content contains evidence matching any of the patterns."""
    matches = []
    content_lower = content.lower()

    for pattern in patterns:
        if re.search(pattern, content_lower, re.IGNORECASE | re.MULTILINE):
            # Extract a snippet around the match
            match = re.search(pattern, content_lower, re.IGNORECASE | re.MULTILINE)
            if match:
                start = max(0, match.start() - 50)
                end = min(len(content), match.end() + 50)
                snippet = content[start:end].replace("\n", " ").strip()
                matches.append(snippet)

    return len(matches) > 0, matches


def diagnose_data_room(data_room: Path) -> None:
    """Diagnose what evidence is missing for scoring signals."""
    print(f"Diagnosing evidence for: {data_room.name}")
    print("=" * 80)

    # Load markdown files
    files = load_markdown_files(data_room)

    if not files:
        print("ERROR: No markdown files found. Run the analysis first.")
        sys.exit(1)

    print(f"\nFound {len(files)} markdown files\n")

    # Combine all content for overall analysis
    all_content = "\n\n".join(files.values())

    # Check each category and field
    results = {}

    for category, fields in EVIDENCE_PATTERNS.items():
        print(f"\n{category.upper()}")
        print("-" * 80)

        category_results = {}

        for field, patterns in fields.items():
            found, matches = check_evidence(all_content, patterns)
            category_results[field] = {
                "found": found,
                "matches": matches[:3],  # Show first 3 matches
            }

            status = "✓ FOUND" if found else "✗ MISSING"
            print(f"  {field:30s} {status}")

            if found and matches:
                print(f"    Example: {matches[0][:100]}...")

        results[category] = category_results

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    total_fields = 0
    found_fields = 0

    for category, fields in results.items():
        category_total = len(fields)
        category_found = sum(1 for f in fields.values() if f["found"])
        total_fields += category_total
        found_fields += category_found

        percentage = (
            (category_found / category_total * 100) if category_total > 0 else 0
        )
        status = "✓" if percentage >= 50 else "⚠" if percentage > 0 else "✗"

        print(
            f"{status} {category:25s} {category_found:2d}/{category_total:2d} fields ({percentage:.0f}%)"
        )

    overall_percentage = (found_fields / total_fields * 100) if total_fields > 0 else 0
    print(
        f"\nOverall: {found_fields}/{total_fields} fields have evidence ({overall_percentage:.0f}%)"
    )

    # Recommendations
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)

    missing_categories = [
        cat
        for cat, fields in results.items()
        if not any(f["found"] for f in fields.values())
    ]

    if missing_categories:
        print("\nCategories with NO evidence found:")
        for cat in missing_categories:
            print(f"  - {cat}")
        print("\nThese categories need additional documents or the existing documents")
        print("don't contain the required information. Request from the company:")

        recommendations = {
            "team": "Team bios, founder backgrounds, organizational chart, hiring plans",
            "market": "Market research reports, TAM/SAM/SOM analysis, customer interviews",
            "product": "Product documentation, technical specs, user testimonials, demos",
            "traction": "Revenue statements, customer lists, growth metrics, retention data",
            "business_model": "Pricing pages, unit economics, business model canvas",
            "financials": "Financial statements (P&L, balance sheet), projections, cap table",
            "competitive_position": "Competitive analysis, patent filings, market positioning",
            "valuation": "Valuation expectations, raise amount, comparable analysis",
            "risks": "Risk factors section, SWOT analysis, mitigation strategies",
            "investment_readiness": "Complete data room, SEIS/EIS documentation, use of funds",
        }

        for cat in missing_categories:
            if cat in recommendations:
                print(f"\n  {cat}:")
                print(f"    {recommendations[cat]}")

    partial_categories = [
        cat
        for cat, fields in results.items()
        if any(f["found"] for f in fields.values())
        and not all(f["found"] for f in fields.values())
    ]

    if partial_categories:
        print("\n\nCategories with PARTIAL evidence:")
        for cat in partial_categories:
            found_fields_list = [f for f, data in results[cat].items() if data["found"]]
            missing_fields_list = [
                f for f, data in results[cat].items() if not data["found"]
            ]

            print(f"\n  {cat}:")
            print(f"    Found: {', '.join(found_fields_list)}")
            print(f"    Missing: {', '.join(missing_fields_list)}")


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print(
            "Usage: python scripts/diagnose_scoring_evidence.py <data-room-directory>"
        )
        print(
            "Example: python scripts/diagnose_scoring_evidence.py data/test_data_room/Astratus"
        )
        sys.exit(1)

    data_room = Path(sys.argv[1])

    if not data_room.exists():
        print(f"ERROR: Data room not found: {data_room}")
        sys.exit(1)

    if not data_room.is_dir():
        print(f"ERROR: Not a directory: {data_room}")
        sys.exit(1)

    diagnose_data_room(data_room)


if __name__ == "__main__":
    main()
