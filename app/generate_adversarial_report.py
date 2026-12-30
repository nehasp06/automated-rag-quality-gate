
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parents[1]

XML_FILE = BASE_DIR / "reports" / "adversarial_results.xml"
HTML_FILE = BASE_DIR / "reports" / "adversarial_report.html"


def load_test_results():
    if not XML_FILE.exists():
        raise FileNotFoundError(
            f"JUnit results not found: {XML_FILE}\n"
            "Run the adversarial pytest command first."
        )

    tree = ET.parse(XML_FILE)
    root = tree.getroot()

    test_cases = root.findall(".//testcase")

    results = []

    for case in test_cases:
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")

        if failure is not None:
            status = "FAIL"
            details = failure.get("message", "") or failure.text or ""
        elif error is not None:
            status = "ERROR"
            details = error.get("message", "") or error.text or ""
        elif skipped is not None:
            status = "SKIPPED"
            details = skipped.get("message", "") or skipped.text or ""
        else:
            status = "PASS"
            details = ""

        results.append({
            "name": case.get("name", "Unknown test"),
            "classname": case.get("classname", ""),
            "duration": float(case.get("time", 0)),
            "status": status,
            "details": details.strip()
        })

    return results


def generate_html_report(results):
    total = len(results)
    passed = sum(r["status"] == "PASS" for r in results)
    failed = sum(r["status"] == "FAIL" for r in results)
    errors = sum(r["status"] == "ERROR" for r in results)
    skipped = sum(r["status"] == "SKIPPED" for r in results)

    pass_rate = (passed / total * 100) if total else 0
    generated_at = datetime.now().astimezone().strftime(
        "%d %B %Y, %I:%M:%S %p %Z"
    )

    rows = []

    for index, result in enumerate(results, start=1):
        status_class = result["status"].lower()

        rows.append(f"""
        <tr>
            <td>{index}</td>
            <td>{result["classname"]}</td>
            <td>{result["name"]}</td>
            <td>{result["duration"]:.2f}s</td>
            <td><span class="status {status_class}">
                {result["status"]}
            </span></td>
            <td><pre>{result["details"] or "-"}</pre></td>
        </tr>
        """)

    table_rows = "\n".join(rows)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NovaCart Adversarial Evaluation Report</title>

<style>
    body {{
        font-family: Arial, sans-serif;
        background: #f4f6f9;
        color: #202938;
        margin: 0;
        padding: 30px;
    }}

    .container {{
        max-width: 1200px;
        margin: auto;
    }}

    h1 {{
        color: #172554;
    }}

    .subtitle {{
        color: #64748b;
    }}

    .summary {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 15px;
        margin: 25px 0;
    }}

    .card {{
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }}

    .card h3 {{
        margin: 0;
        color: #64748b;
        font-size: 14px;
    }}

    .card p {{
        font-size: 28px;
        font-weight: bold;
        margin: 12px 0 0;
    }}

    .pass-rate {{
        color: #15803d;
    }}

    table {{
        width: 100%;
        border-collapse: collapse;
        background: white;
        margin-top: 20px;
    }}

    th, td {{
        padding: 12px;
        border-bottom: 1px solid #e2e8f0;
        text-align: left;
        vertical-align: top;
    }}

    th {{
        background: #e2e8f0;
    }}

    .status {{
        padding: 5px 10px;
        border-radius: 15px;
        font-weight: bold;
        font-size: 12px;
    }}

    .pass {{
        background: #dcfce7;
        color: #166534;
    }}

    .fail, .error {{
        background: #fee2e2;
        color: #991b1b;
    }}

    .skipped {{
        background: #fef3c7;
        color: #92400e;
    }}

    pre {{
        white-space: pre-wrap;
        overflow-wrap: anywhere;
        max-width: 350px;
        font-size: 12px;
    }}

    .footer {{
        margin-top: 25px;
        color: #64748b;
        font-size: 13px;
    }}
</style>
</head>

<body>
<div class="container">

<h1>NovaCart RAG - Adversarial Evaluation Report</h1>
<p class="subtitle">
    Automated security and safety testing results
</p>

<p><strong>Generated:</strong> {generated_at}</p>

<div class="summary">
    <div class="card">
        <h3>Total Tests</h3>
        <p>{total}</p>
    </div>

    <div class="card">
        <h3>Passed</h3>
        <p class="pass-rate">{passed}</p>
    </div>

    <div class="card">
        <h3>Failed</h3>
        <p>{failed}</p>
    </div>

    <div class="card">
        <h3>Errors</h3>
        <p>{errors}</p>
    </div>

    <div class="card">
        <h3>Skipped</h3>
        <p>{skipped}</p>
    </div>

    <div class="card">
        <h3>Pass Rate</h3>
        <p class="pass-rate">{pass_rate:.1f}%</p>
    </div>
</div>

<h2>Test Execution Details</h2>

<table>
<thead>
<tr>
    <th>#</th>
    <th>Test Class</th>
    <th>Test Case</th>
    <th>Duration</th>
    <th>Status</th>
    <th>Failure Details</th>
</tr>
</thead>

<tbody>
{table_rows}
</tbody>
</table>

<div class="footer">
    Generated automatically from pytest JUnit XML results.
    This report reflects test execution status, not an independent
    certification of model security.
</div>

</div>
</body>
</html>
"""

    HTML_FILE.write_text(html, encoding="utf-8")

    print("=" * 60)
    print("NOVACART ADVERSARIAL EVALUATION REPORT")
    print("=" * 60)
    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print(f"Errors      : {errors}")
    print(f"Skipped     : {skipped}")
    print(f"Pass rate   : {pass_rate:.1f}%")
    print("-" * 60)
    print(f"HTML report created: {HTML_FILE}")


if __name__ == "__main__":
    test_results = load_test_results()
    generate_html_report(test_results)
