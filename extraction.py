"""
Document extraction layer for the mortgage POC.

Pipeline:  PDF -> text (pdfplumber) -> Claude API -> structured JSON
           -> deterministic feature computation (Python, not AI)
           -> 7 model features

Split of responsibilities (important for the pitch):
  - AI does READING (pull numbers out of documents)
  - CODE does MATH (2-yr average, add-backs, 75% haircut, DTI, cross-checks)
  Underwriting arithmetic must be deterministic and auditable — never let
  the LLM do the calculation.

DEMO_MODE: if no API key is set, returns pre-verified values that match
the bundled sample documents, so a live demo never dies on a network/API
failure.
"""
import json
import os
import pdfplumber

EXTRACTION_SCHEMA = """{
  "tax_returns": [
    {"year": <int>, "gross_receipts": <number>, "net_profit_line_31": <number>,
     "depreciation_line_13": <number or 0>}
  ],
  "bank": {"deposits_by_year": {"<year>": <number>}, "total_savings": <number or null>},
  "credit": {"credit_score": <int or null>, "late_payments_24mo": <int or null>,
             "existing_monthly_debt": <number or null>},
  "application": {"purchase_price": <number or null>, "down_payment_amount": <number or null>,
                  "monthly_piti": <number or null>, "years_self_employed": <number or null>}
}"""

# Pre-verified values matching the bundled sample docs (fallback / demo mode)
DEMO_EXTRACTION = {
    "tax_returns": [
        {"year": 2025, "gross_receipts": 128400, "net_profit_line_31": 81200, "depreciation_line_13": 9500},
        {"year": 2024, "gross_receipts": 117900, "net_profit_line_31": 74600, "depreciation_line_13": 9500},
    ],
    "bank": {"deposits_by_year": {"2025": 121700, "2024": 112300}, "total_savings": 55000},
    "credit": {"credit_score": 745, "late_payments_24mo": 0, "existing_monthly_debt": 350},
    "application": {"purchase_price": 240000, "down_payment_amount": 36000,
                    "monthly_piti": 1600, "years_self_employed": 6},
}


def pdfs_to_text(file_objs):
    """file_objs: list of (name, file-like). Returns concatenated labelled text."""
    chunks = []
    for name, f in file_objs:
        with pdfplumber.open(f) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        chunks.append(f"===== DOCUMENT: {name} =====\n{text}")
    return "\n\n".join(chunks)


def extract_with_claude(doc_text, api_key):
    """One LLM call: documents text in, structured JSON out."""
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        messages=[{"role": "user", "content": f"""You are a mortgage document processor. Extract the following fields from these applicant documents. Respond with ONLY valid JSON matching this schema, no markdown fences, no commentary:

{EXTRACTION_SCHEMA}

Use null for anything not found. Numbers must be plain (no $ or commas).

DOCUMENTS:
{doc_text}"""}],
    )
    raw = msg.content[0].text.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)


def compute_features(ex):
    """Deterministic underwriting math. Returns (features_dict, audit_trail_list)."""
    audit = []
    trs = sorted(ex["tax_returns"], key=lambda t: -t["year"])[:2]
    if len(trs) < 2:
        raise ValueError("Need 2 years of tax returns; found " + str(len(trs)))

    net_avg = (trs[0]["net_profit_line_31"] + trs[1]["net_profit_line_31"]) / 2
    audit.append(f"2-year average net income: (${trs[0]['net_profit_line_31']:,.0f} + ${trs[1]['net_profit_line_31']:,.0f}) / 2 = ${net_avg:,.0f}")

    addback = (trs[0].get("depreciation_line_13") or 0)
    with_addback = net_avg + addback
    audit.append(f"Add back depreciation (non-cash): + ${addback:,.0f} = ${with_addback:,.0f}")

    qualifying = round(with_addback * 0.75)
    audit.append(f"Apply 75% self-employed stability haircut: ${qualifying:,.0f} qualifying income")

    # DTI
    monthly_q = qualifying / 12
    debt = (ex["credit"].get("existing_monthly_debt") or 0) + (ex["application"].get("monthly_piti") or 0)
    dti = round(100 * debt / monthly_q, 1)
    audit.append(f"DTI: (${ex['credit'].get('existing_monthly_debt') or 0:,.0f} debts + ${ex['application'].get('monthly_piti') or 0:,.0f} new PITI) / ${monthly_q:,.0f} monthly income = {dti}%")

    # Down payment %
    pp = ex["application"].get("purchase_price") or 0
    dp = ex["application"].get("down_payment_amount") or 0
    down_pct = round(100 * dp / pp, 1) if pp else 0
    audit.append(f"Down payment: ${dp:,.0f} / ${pp:,.0f} = {down_pct}%")

    # Reserves
    savings = ex["bank"].get("total_savings") or 0
    piti = ex["application"].get("monthly_piti") or 1
    reserves = round(max(savings - dp, 0) / piti, 1)
    audit.append(f"Post-close reserves: (${savings:,.0f} savings - ${dp:,.0f} down payment) / ${piti:,.0f} PITI = {reserves} months")

    # Income stability: YoY gross revenue growth mapped to 0-100
    g_new, g_old = trs[0]["gross_receipts"], trs[1]["gross_receipts"]
    growth = (g_new - g_old) / g_old if g_old else 0
    stability = round(max(0, min(100, 50 + (growth / 0.30) * 50)))
    audit.append(f"Revenue trend: ${g_old:,.0f} -> ${g_new:,.0f} ({growth:+.1%}) -> stability score {stability}/100")

    # Document consistency (fraud) score: bank deposits vs declared gross, per year
    checks, score = [], 90
    for tr in trs:
        dep = ex["bank"]["deposits_by_year"].get(str(tr["year"]))
        if dep is None:
            continue
        ratio = dep / tr["gross_receipts"]
        ok = 0.85 <= ratio <= 1.10
        checks.append((tr["year"], ratio, ok))
        if not ok:
            score = 40  # deposits don't back up the returns -> below hard-rule cut
    for yr, r, ok in checks:
        audit.append(f"Cross-check {yr}: bank deposits = {r:.0%} of declared revenue -> {'CONSISTENT' if ok else 'MISMATCH (red flag)'}")
    late = ex["credit"].get("late_payments_24mo") or 0
    if late > 0 and score > 40:
        score -= min(20, late * 5)
        audit.append(f"{late} late payment(s) in 24mo -> consistency score reduced to {score}")
    audit.append(f"Document consistency score: {score}/100")

    features = {
        "Qualifying_Income": qualifying,
        "Income_Stability_Score": stability,
        "Credit_Score": ex["credit"].get("credit_score") or 620,
        "DTI_Ratio_%": dti,
        "Down_Payment_%": down_pct,
        "Post_Close_Reserves_Months": reserves,
        "Fraud_Risk_Score": score,
    }
    return features, audit


# ---------------------------------------------------------------- offline parser
import re

def _num(s):
    return float(s.replace(",", "").replace("$", ""))

def extract_offline(doc_text: str) -> dict:
    """Deterministic extraction for the bundled sample-document format.
    No API needed. Raises ValueError if the documents don't match the format."""
    out = {"tax_returns": [], "bank": {"deposits_by_year": {}, "total_savings": None},
           "credit": {"credit_score": None, "late_payments_24mo": None, "existing_monthly_debt": None},
           "application": {"purchase_price": None, "down_payment_amount": None,
                           "monthly_piti": None, "years_self_employed": None}}

    # Split per document
    for chunk in doc_text.split("===== DOCUMENT:"):
        if "SCHEDULE C" in chunk:
            year = re.search(r"Tax Year (\d{4})", chunk)
            gross = re.search(r"Line 1\s+Gross receipts or sales\s+\$([\d,]+)", chunk)
            net = re.search(r"Line 31\s+NET PROFIT\s+\$([\d,]+)", chunk)
            dep = re.search(r"Line 13 depreciation of \$([\d,]+)", chunk)
            if year and gross and net:
                out["tax_returns"].append({
                    "year": int(year.group(1)),
                    "gross_receipts": _num(gross.group(1)),
                    "net_profit_line_31": _num(net.group(1)),
                    "depreciation_line_13": _num(dep.group(1)) if dep else 0,
                })
        if "Deposit Summary" in chunk:
            for m in re.finditer(r"Total deposits [-\u2014] calendar year (\d{4})\s+\$([\d,]+)", chunk):
                out["bank"]["deposits_by_year"][m.group(1)] = _num(m.group(2))
            sav = re.search(r"Current total savings[^$]*\$([\d,]+)", chunk)
            if sav:
                out["bank"]["total_savings"] = _num(sav.group(1))
        if "CREDIT SUMMARY" in chunk:
            pats = {
                ("credit", "credit_score"): r"Credit score[^\d]*(\d{3})",
                ("credit", "late_payments_24mo"): r"Late payments, past 24 months\s+(\d+)",
                ("credit", "existing_monthly_debt"): r"Existing monthly debt[^$]*\$([\d,]+)",
                ("application", "purchase_price"): r"Property purchase price\s+\$([\d,]+)",
                ("application", "down_payment_amount"): r"Down payment amount\s+\$([\d,]+)",
                ("application", "monthly_piti"): r"monthly PITI[^$]*\$([\d,]+)",
                ("application", "years_self_employed"): r"Years self-employed[^\d]*(\d+)",
            }
            for (sec, key), pat in pats.items():
                m = re.search(pat, chunk)
                if m:
                    out[sec][key] = _num(m.group(1))
            # savings may also appear on the credit summary
            sav = re.search(r"Current total savings[^$]*\$([\d,]+)", chunk)
            if sav and out["bank"]["total_savings"] is None:
                out["bank"]["total_savings"] = _num(sav.group(1))

    if len(out["tax_returns"]) < 2:
        raise ValueError("Offline parser needs 2 Schedule C documents in the bundled sample format. "
                         "For arbitrary document formats, provide an API key for AI extraction.")
    if out["credit"]["credit_score"] is None:
        raise ValueError("Offline parser could not find the credit summary document.")
    return out
