"""
Innovatics — Lending Decision Intelligence (POC v4)
Run:  streamlit run app.py

Tabs:
  1. Decision Engine — enter applicant details, get an explained decision
  2. Audit Trail — permanent record of every decision issued
  3. How It Works — high-level architecture

Every decision logs a full audit record: inputs, rules evaluated, model PD,
decision confidence, per-factor contributions, tier policy, and the exact
reasons shown to the customer.
"""
import json
import math
import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from audit import (new_decision_id, build_audit_record, append_record,
                   load_records, AUDIT_PATH, ENGINE_VERSION)

# ---------------------------------------------------------------- branding
BRAND_BLUE = "#00A4E3"
BRAND_INK = "#12293A"
LOGO_URL = "https://cdn.sanity.io/images/ez9tvume/production/631ae5c01fedac7e67b2f92503bf7154e2c17a9e-153x50.svg"

st.set_page_config(page_title="Innovatics · Lending Decision Intelligence",
                   page_icon="📘", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@500&display=swap');

html, body, [class*="css"], .stMarkdown, .stButton, .stMetric, p, li, label {{
  font-family: 'Open Sans', sans-serif !important;
}}
h1, h2, h3, h4 {{
  color: {BRAND_INK};
  font-family: 'Open Sans', sans-serif !important;
  font-weight: 700;
  letter-spacing: -0.01em;
}}

/* ---------- Innovatics header ---------- */
.innov-header {{
  background: #FFFFFF;
  border: 1px solid #E3EDF3;
  border-bottom: 4px solid {BRAND_BLUE};
  border-radius: 12px;
  padding: 20px 26px;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
}}
.innov-logo img {{ height: 40px; display: block; }}
.innov-logo .fallback {{
  font-weight: 800; font-size: 1.2rem; letter-spacing: 0.16em;
  color: {BRAND_INK}; text-transform: uppercase;
}}
.innov-head-text {{ flex: 1; min-width: 220px; }}
.innov-title {{
  color: {BRAND_INK}; font-weight: 800; font-size: 1.45rem; line-height: 1.2;
}}
.innov-sub {{ color: #5E7B8D; font-size: 0.85rem; margin-top: 3px; }}

.decision-ref {{
  font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem;
  background: #E7F6FD; color: {BRAND_INK};
  border: 1px solid {BRAND_BLUE}; border-radius: 6px;
  padding: 3px 10px; display: inline-block; word-break: break-all;
}}

.stTabs [data-baseweb="tab"] {{ font-weight: 600; font-family: 'Open Sans', sans-serif; }}
div[data-testid="stMetricValue"] {{ color: {BRAND_INK}; }}

/* ---------- architecture diagram ---------- */
.arch-flow {{ display: flex; flex-direction: column; gap: 0; max-width: 760px; margin: 0 auto; }}
.arch-box {{
  background: #FFFFFF; border: 1.5px solid #D4E4EE; border-left: 5px solid {BRAND_BLUE};
  border-radius: 10px; padding: 14px 18px; margin: 0;
}}
.arch-box b {{ color: {BRAND_INK}; font-size: 0.98rem; }}
.arch-box span {{ color: #5E7B8D; font-size: 0.85rem; display: block; margin-top: 2px; }}
.arch-arrow {{ text-align: center; color: {BRAND_BLUE}; font-size: 1.3rem; line-height: 1.6; }}
.arch-box.rule {{ border-left-color: #E05252; }}
.arch-box.human {{ border-left-color: #35A063; }}

/* ---------- responsive: tablets & phones ---------- */
@media (max-width: 768px) {{
  .innov-header {{ padding: 14px 16px; gap: 12px; }}
  .innov-title {{ font-size: 1.12rem; }}
  .innov-sub {{ font-size: 0.76rem; }}
  .innov-logo img {{ height: 30px; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.4rem !important; }}
  .arch-box {{ padding: 11px 13px; }}
}}
@media (max-width: 480px) {{
  .innov-title {{ font-size: 1rem; }}
  h1 {{ font-size: 1.3rem; }}
  h3 {{ font-size: 1.05rem; }}
}}
</style>

<div class="innov-header">
  <div class="innov-logo">
    <img src="{LOGO_URL}" alt="INNOVATICS"
         onerror="this.outerHTML='<div class=fallback>INNOVATICS</div>'">
  </div>
  <div class="innov-head-text">
    <div class="innov-title">Lending Decision Intelligence</div>
    <div class="innov-sub">Home-loan underwriting POC · ML risk scoring · full decision explainability &amp; audit trail · teaminnovatics.com</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- load
@st.cache_resource
def load():
    meta = json.load(open("model_meta.json"))
    try:
        model = joblib.load("pd_model.joblib")
        model.predict(pd.DataFrame([meta["healthy_baseline"]])[meta["features"]])
    except Exception:
        from xgboost import XGBRegressor
        df = pd.read_csv("SYNTHETIC_SELF_EMPLOYED_BORROWERS_5000_1.csv")
        model = XGBRegressor(n_estimators=600, max_depth=4, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9, random_state=42)
        model.fit(df[meta["features"]], df["Probability_of_Default_%"])
        joblib.dump(model, "pd_model.joblib")
    explainer = shap.TreeExplainer(model)
    return model, meta, explainer

model, meta, explainer = load()
FEATURES = meta["features"]
FRAUD_CUT = meta["fraud_deny_threshold"]
SIGMA = max(meta["test_mae_pd_points"] * 1.2533, 1e-6)  # normal-equivalent std of model error

TIER_BOUNDS = [
    (0.0, 3.0,  "APPROVE",                 "✅"),
    (3.0, 5.0,  "APPROVE WITH CONDITIONS", "🟡"),
    (5.0, 7.0,  "MANUAL REVIEW",           "🔍"),
    (7.0, 10.0, "SUSPEND",                 "⏸️"),
    (10.0, float("inf"), "DENY",           "❌"),
]
TIER_POLICY = [
    {"pd_below_percent": 3,  "status": "APPROVE"},
    {"pd_below_percent": 5,  "status": "APPROVE_WITH_CONDITIONS"},
    {"pd_below_percent": 7,  "status": "MANUAL_REVIEW"},
    {"pd_below_percent": 10, "status": "SUSPEND"},
    {"pd_above_percent": 10, "status": "DENY"},
]
TIER_NEXT_STEPS = {
    "APPROVE": "Conditional approval issued. Expected processing time: under 1 day.",
    "APPROVE WITH CONDITIONS": "Approved pending extra documents (e.g. CPA letter or income verification). Expected: 3–5 days.",
    "MANUAL REVIEW": "A senior underwriter will personally review this file. Expected: 5–10 days.",
    "SUSPEND": "We need significant additional information before we can proceed. Expected: 10–15 days.",
    "DENY": "The application does not meet lending criteria at this time. Decision issued in under 1 day.",
}
LAYMAN = {
    "Qualifying_Income": {
        "label": "Qualifying income",
        "hurts": "your verified yearly income of ${v:,.0f} is on the lower side for the loan requested",
        "helps": "your verified yearly income of ${v:,.0f} is a strong point",
        "improve": "Increase documented income, or apply for a smaller loan amount.",
    },
    "Income_Stability_Score": {
        "label": "Income stability",
        "hurts": "your business income has been declining or inconsistent over the last two years (stability score {v:.0f}/100)",
        "helps": "your business income has been steady or growing (stability score {v:.0f}/100)",
        "improve": "Re-apply after 6–12 months of stable or growing revenue.",
    },
    "Credit_Score": {
        "label": "Credit score",
        "hurts": "your credit score of {v:.0f} is below the level we look for",
        "helps": "your credit score of {v:.0f} works in your favour",
        "improve": "Pay every bill on time for 6+ months and reduce credit card balances.",
    },
    "DTI_Ratio_%": {
        "label": "Debt-to-income ratio",
        "hurts": "{v:.0f}% of your monthly income already goes to debt payments — that is high",
        "helps": "only {v:.0f}% of your monthly income goes to existing debt — comfortable room for a mortgage",
        "improve": "Pay down existing loans/credit cards, or increase income, before re-applying.",
    },
    "Down_Payment_%": {
        "label": "Down payment",
        "hurts": "your down payment of {v:.1f}% is on the small side",
        "helps": "your down payment of {v:.1f}% reduces the lender's risk",
        "improve": "Save toward a larger down payment (15%+ significantly improves outcomes).",
    },
    "Post_Close_Reserves_Months": {
        "label": "Savings cushion after closing",
        "hurts": "after closing you would have only {v:.1f} months of mortgage payments in savings",
        "helps": "you would still have {v:.1f} months of payments saved after closing — a healthy cushion",
        "improve": "Build savings to cover at least 6 months of the new mortgage payment.",
    },
    "Fraud_Risk_Score": {
        "label": "Document consistency",
        "hurts": "your tax returns, bank statements and P&L do not fully agree with each other (consistency score {v:.0f}/100)",
        "helps": "your tax returns, bank statements and P&L all tell the same story",
        "improve": "Provide IRS transcripts and a CPA letter so we can reconcile the documents.",
    },
}


def pd_to_tier(p):
    for lo, hi, name, icon in TIER_BOUNDS:
        if lo <= p < hi:
            return name, icon, lo, hi
    return TIER_BOUNDS[-1][2], TIER_BOUNDS[-1][3], TIER_BOUNDS[-1][0], TIER_BOUNDS[-1][1]


def decision_confidence(pd_pct, lo, hi):
    """Probability that the true PD lands in the same tier, given the model's
    known hold-out error (treated as normal). This is the decision confidence."""
    phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2)))
    upper = phi((hi - pd_pct) / SIGMA) if hi != float("inf") else 1.0
    lower = phi((lo - pd_pct) / SIGMA) if lo > 0 else 0.0
    return max(0.0, min(1.0, upper - lower))


def render_audit_reference(record: dict):
    st.markdown(
        f'**Decision reference:** <span class="decision-ref">{record["decision_id"]}</span> '
        f'&nbsp;·&nbsp; logged {record["timestamp"]}',
        unsafe_allow_html=True,
    )
    with st.expander("🛡️ Full audit record for this decision"):
        st.caption(
            "Permanent record: inputs used, rules evaluated, model output with "
            "per-factor contributions, decision confidence, the tier policy applied, "
            "and the exact reasons shown to the customer."
        )
        st.json(record)
        st.download_button(
            "Download this audit record (JSON)",
            data=json.dumps(record, indent=2),
            file_name=f"{record['decision_id']}.json",
            mime="application/json",
            key=f"dl_{record['decision_id']}",
        )


def shap_chart(contrib):
    """Diverging horizontal bar chart of per-factor contributions."""
    df = pd.DataFrame({
        "Factor": [LAYMAN[f]["label"] for f, _, _ in contrib],
        "Contribution (pd pts)": [round(float(s), 3) for _, s, _ in contrib],
        "Effect": ["Adds risk" if s > 0 else "Reduces risk" for _, s, _ in contrib],
    })
    return alt.Chart(df).mark_bar(cornerRadius=3).encode(
        x=alt.X("Contribution (pd pts):Q", title="Contribution to default risk (pd points)"),
        y=alt.Y("Factor:N", sort=None, title=None),
        color=alt.Color("Effect:N",
                        scale=alt.Scale(domain=["Adds risk", "Reduces risk"],
                                        range=["#E05252", "#35A063"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Factor", "Contribution (pd pts)", "Effect"],
    ).properties(height=230)


def importance_chart():
    """Global weightage: what the model learned vs the underwriting framework."""
    rows = []
    for f in FEATURES:
        rows.append({"Factor": LAYMAN[f]["label"], "Weight %": meta["learned_importance_pct"][f],
                     "Source": "Learned by model (from 5,000 files)"})
        rows.append({"Factor": LAYMAN[f]["label"], "Weight %": meta["stated_weights_pct"][f],
                     "Source": "Underwriting framework (manual weightage)"})
    df = pd.DataFrame(rows)
    return alt.Chart(df).mark_bar(cornerRadius=3).encode(
        y=alt.Y("Factor:N", title=None, sort="-x"),
        x=alt.X("Weight %:Q", title="Weight (%)"),
        yOffset="Source:N",
        color=alt.Color("Source:N",
                        scale=alt.Scale(range=[BRAND_BLUE, "#B9CFDC"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Factor", "Source", "Weight %"],
    ).properties(height=260)


def render_decision(feature_row: dict, *, intake_mode: str):
    row = pd.DataFrame([feature_row])[FEATURES]
    fraud = feature_row["Fraud_Risk_Score"]
    decision_id = new_decision_id()

    fraud_rule = {
        "rule": "Document consistency hard stop",
        "logic": f"Fraud_Risk_Score <= {FRAUD_CUT:.0f} -> DENY before model",
        "applicant_value": float(fraud),
        "result": "TRIGGERED" if fraud <= FRAUD_CUT else "PASSED",
    }

    # --- Layer 1: hard policy rule ---
    if fraud <= FRAUD_CUT:
        st.error("### ❌ DENY — Document verification failed")
        st.markdown(
            "This decision was made by a **policy rule, not the model**: the document "
            f"consistency score ({fraud:.0f}/100) is at or below the cut-off of {FRAUD_CUT:.0f}. "
            "The applicant's income documentation could not be reconciled."
        )
        customer_msg = ("We were unable to verify your income documentation. Your tax returns, "
                        "bank deposits and business financials do not agree with each other. You may "
                        "re-apply with IRS transcripts (Form 4506-C) and a CPA-prepared financial statement.")
        st.markdown("**What the customer is told:**")
        st.markdown(f"> {customer_msg}")

        record = build_audit_record(
            decision_id=decision_id, intake_mode=intake_mode, inputs=feature_row,
            source_documents=None, extracted_values=None, underwriting_math=None,
            policy_rules=[fraud_rule], model_output=None, decision_tiers=TIER_POLICY,
            final_status="DENY (policy rule — document verification failed)",
            customer_reasons=[customer_msg], model_meta=meta,
        )
        record["decision_confidence"] = {
            "value": 1.0,
            "basis": "Deterministic policy rule — no model uncertainty involved",
        }
        append_record(record)
        st.divider()
        render_audit_reference(record)
        return

    # --- Layer 2: ML model ---
    pd_pct = max(0.0, float(model.predict(row)[0]))
    tier, icon, lo, hi = pd_to_tier(pd_pct)
    conf = decision_confidence(pd_pct, lo, hi)

    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of default", f"{pd_pct:.2f}%",
              help="The model's estimate of how likely this applicant is to default, "
                   "learned from 5,000 historical files.")
    c2.metric("Decision", f"{icon} {tier}",
              help="The status tier this risk level maps to under the lender's decision policy. "
                   "Cut-offs are policy, set by the credit committee — not by the model.")
    c3.metric("Decision confidence", f"{conf:.0%}",
              help="Probability that this file stays in the same decision tier when accounting "
                   "for the model's measured error margin. Low confidence = the file sits close "
                   "to a tier boundary and deserves a closer look.")
    st.progress(min(pd_pct / 12, 1.0))
    if conf < 0.70:
        st.warning(f"⚠️ Borderline file: predicted risk sits close to a tier boundary "
                   f"(confidence {conf:.0%}). In production, files like this can be "
                   f"auto-routed to an underwriter.")
    st.markdown(f"**Next step:** {TIER_NEXT_STEPS[tier]}")

    # --- SHAP explanation ---
    sv = explainer.shap_values(row)[0]
    base = float(np.ravel(explainer.expected_value)[0])
    contrib = sorted(zip(FEATURES, sv, row.iloc[0]), key=lambda t: -abs(t[1]))

    st.divider()
    st.markdown("#### 🔍 Why this decision — factor by factor (SHAP)")
    st.caption(
        f"Portfolio baseline risk is {base:.1f}%. Each bar shows how much this applicant's "
        f"value on that factor pushed the risk up (red) or down (green). "
        f"Baseline + all bars = {pd_pct:.2f}% exactly — the explanation always adds up."
    )
    st.altair_chart(shap_chart(contrib), use_container_width=True)

    st.markdown("#### 📄 Customer-facing explanation (plain English)")
    hurts, helps, customer_reasons = [], [], []
    for feat, s, val in contrib:
        if abs(s) < 0.05:
            continue
        entry = LAYMAN[feat]
        if s > 0:
            txt = entry["hurts"].format(v=val)
            hurts.append((txt, entry["improve"], s))
            customer_reasons.append(f"[against] {txt} ({s:+.2f} pd pts)")
        else:
            txt = entry["helps"].format(v=val)
            helps.append((txt, s))
            customer_reasons.append(f"[in favour] {txt} ({s:+.2f} pd pts)")
    if hurts:
        st.markdown("**Working against the application:**")
        for txt, _, s in hurts:
            st.markdown(f"- 🔺 {txt.capitalize()} *(added {s:+.2f} pts of risk)*")
    if helps:
        st.markdown("**Working in the applicant's favour:**")
        for txt, s in helps:
            st.markdown(f"- 🔻 {txt.capitalize()} *(removed {abs(s):.2f} pts of risk)*")
    if tier in ("DENY", "SUSPEND", "MANUAL REVIEW") and hurts:
        st.markdown("**How to improve before re-applying:**")
        for _, improve, _ in hurts[:3]:
            st.markdown(f"- 💡 {improve}")

    with st.expander("📊 What the model weighs overall — feature importance"):
        st.caption(
            "Blue: importance the model learned from 5,000 historical files. "
            "Grey: the manual weightage from the underwriting framework. Broad agreement "
            "means the model matches underwriting intuition rather than contradicting it."
        )
        st.altair_chart(importance_chart(), use_container_width=True)

    record = build_audit_record(
        decision_id=decision_id, intake_mode=intake_mode, inputs=feature_row,
        source_documents=None, extracted_values=None, underwriting_math=None,
        policy_rules=[fraud_rule],
        model_output={
            "predicted_pd_percent": round(pd_pct, 3),
            "portfolio_baseline_percent": round(base, 3),
            "per_factor_contributions_pd_points": {f: round(float(s), 3) for f, s, _ in contrib},
            "global_feature_importance_pct": meta["learned_importance_pct"],
        },
        decision_tiers=TIER_POLICY, final_status=tier,
        customer_reasons=customer_reasons, model_meta=meta,
    )
    record["decision_confidence"] = {
        "value": round(conf, 4),
        "basis": f"P(true PD stays within tier bounds {lo}–{hi}%) given model error "
                 f"sigma={SIGMA:.3f} pd points (from hold-out MAE)",
    }
    append_record(record)
    st.divider()
    render_audit_reference(record)


# ---------------------------------------------------------------- tabs
tab_engine, tab_audit, tab_how = st.tabs([
    "🏦 Decision Engine", "🛡️ Audit Trail", "🧭 How It Works"
])

# ================= TAB 1: DECISION ENGINE =================
with tab_engine:
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.subheader("1️⃣ Applicant details")
        st.caption("Values a loan officer gathers during document collection. Hover the ⓘ on any field for what it means.")
        income = st.number_input(
            "Qualifying income ($/year)", 30_000, 250_000, 77_000, step=1_000,
            help="Verified annual income used for the loan: 2-year average of business net income, "
                 "plus non-cash add-backs (e.g. depreciation), with a 75% stability haircut for self-employed applicants.")
        stability = st.slider(
            "Income stability score", 0, 100, 77,
            help="How steady the applicant's income has been. 0 = declining sharply, 50 = flat, "
                 "100 = growing steadily. Derived from year-over-year revenue trend and deposit consistency.")
        credit = st.slider(
            "Credit score (FICO)", 580, 800, 663,
            help="Tri-merge middle credit score. Higher = stronger repayment history.")
        dti = st.slider(
            "Debt-to-income ratio (%)", 20.0, 55.0, 35.0, 0.5,
            help="All monthly debt payments (including the new mortgage) divided by monthly qualifying income. "
                 "Above ~43% is generally considered stretched.")
        downpay = st.slider(
            "Down payment (%)", 3.0, 30.0, 15.0, 0.5,
            help="Applicant's own money in the purchase. Larger down payments reduce the lender's loss if things go wrong.")
        reserves = st.slider(
            "Post-close reserves (months)", 0.0, 36.0, 7.5, 0.5,
            help="After paying the down payment and closing costs, how many months of full mortgage "
                 "payments the applicant could cover from remaining savings.")
        fraud = st.slider(
            "Document consistency score", 0, 100, 79,
            help="From automated cross-checks: do the tax returns, bank deposits, and financial statements "
                 "tell the same story? 100 = fully consistent. At 50 or below, the application is "
                 "denied by policy rule before the model is consulted.")
        run = st.button("Run decision engine ▶", type="primary", use_container_width=True)
    with right:
        st.subheader("2️⃣ Decision & explanation")
        if not run:
            st.info("Fill the applicant details and click **Run decision engine**.")
        else:
            render_decision({
                "Qualifying_Income": income, "Income_Stability_Score": stability,
                "Credit_Score": credit, "DTI_Ratio_%": dti, "Down_Payment_%": downpay,
                "Post_Close_Reserves_Months": reserves, "Fraud_Risk_Score": fraud,
            }, intake_mode="manual_entry")

# ================= TAB 2: AUDIT TRAIL =================
with tab_audit:
    st.subheader("🛡️ Audit Trail")
    records = load_records()

    if not records:
        st.info("No decisions logged yet. Run a decision in the Decision Engine tab — every "
                "decision automatically creates a permanent audit record here.")
    else:
        statuses = [r["final_status"] for r in records]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Decisions logged", len(records),
                  help="Total decisions issued by this engine, all permanently recorded.")
        c2.metric("Approved / with conditions",
                  sum(1 for s in statuses if s.startswith("APPROVE")))
        c3.metric("Manual review / suspended",
                  sum(1 for s in statuses if s in ("MANUAL REVIEW", "SUSPEND")))
        c4.metric("Denied", sum(1 for s in statuses if s.startswith("DENY")))

        st.markdown("#### Decision log")
        st.caption("Every status ever issued, newest first. Open a reference to see the complete record: "
                   "inputs used, rules evaluated, model output, decision confidence, and the exact "
                   "reasons shown to the customer.")
        table = pd.DataFrame([{
            "Decision ID": r["decision_id"],
            "Timestamp": r["timestamp"],
            "Status": r["final_status"],
            "PD %": (r["model_output"] or {}).get("predicted_pd_percent", "— (rule)"),
            "Confidence": (lambda c: f"{c['value']:.0%}" if c else "—")(r.get("decision_confidence")),
        } for r in reversed(records)])
        st.dataframe(table, use_container_width=True, hide_index=True)

        sel = st.selectbox("Open full audit record",
                           [r["decision_id"] for r in reversed(records)],
                           help="Select any decision reference to inspect its complete, permanent record.")
        rec = next(r for r in records if r["decision_id"] == sel)
        st.json(rec)
        d1, d2 = st.columns(2)
        d1.download_button("Download this record (JSON)", json.dumps(rec, indent=2),
                           file_name=f"{sel}.json", mime="application/json")
        d2.download_button("Download complete audit log (JSONL)",
                           open(AUDIT_PATH, encoding="utf-8").read(),
                           file_name="audit_log.jsonl", mime="application/json")

    st.divider()
    st.markdown("#### Decision policy registry")
    st.caption("The rules and thresholds currently in force. These are policy — the lender's credit "
               "committee changes them; the model cannot.")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("**Hard rules (evaluated before the model)**")
        st.dataframe(pd.DataFrame([{
            "Rule": "Document consistency hard stop",
            "Condition": f"consistency score ≤ {FRAUD_CUT:.0f}",
            "Outcome": "DENY — model is never consulted",
        }]), use_container_width=True, hide_index=True)
    with p2:
        st.markdown("**Risk tiers (applied to model PD)**")
        st.dataframe(pd.DataFrame([
            {"Predicted PD": "< 3%", "Status": "APPROVE"},
            {"Predicted PD": "3 – 5%", "Status": "APPROVE WITH CONDITIONS"},
            {"Predicted PD": "5 – 7%", "Status": "MANUAL REVIEW"},
            {"Predicted PD": "7 – 10%", "Status": "SUSPEND"},
            {"Predicted PD": "> 10%", "Status": "DENY"},
        ]), use_container_width=True, hide_index=True)

    st.markdown("**Model version in force**")
    st.dataframe(pd.DataFrame([{
        "Engine": ENGINE_VERSION,
        "Algorithm": "XGBoost (600 trees, depth 4)",
        "Training data": "5,000 historical files (synthetic, POC)",
        "Hold-out R²": meta["test_r2"],
        "Explainability": "SHAP — exact per-factor decomposition",
    }]), use_container_width=True, hide_index=True)

# ================= TAB 3: HOW IT WORKS =================
with tab_how:
    st.subheader("🧭 How It Works — high-level architecture")
    st.caption("Three layers, each doing what it is best at. AI never makes an unexplained or unrecorded decision.")

    st.markdown(f"""
<div class="arch-flow">
  <div class="arch-box">
    <b>1 · Applicant data intake</b>
    <span>Loan officer enters verified applicant details (this POC). In production: AI document
    extraction reads tax returns, bank statements &amp; credit reports, a human verifies the
    extracted values, and deterministic code computes the underwriting features.</span>
  </div>
  <div class="arch-arrow">▼</div>
  <div class="arch-box rule">
    <b>2 · Policy rules — hard stops (code, not AI)</b>
    <span>Non-negotiable lender rules fire first. Example: if income documents cannot be
    reconciled (consistency ≤ 50), the file is denied before the model is ever consulted.
    Rules are owned by the credit committee.</span>
  </div>
  <div class="arch-arrow">▼</div>
  <div class="arch-box">
    <b>3 · ML risk model (XGBoost)</b>
    <span>Trained on 5,000 historical files, the model estimates each applicant's probability
    of default. It scores risk — it does not approve or deny anything by itself.</span>
  </div>
  <div class="arch-arrow">▼</div>
  <div class="arch-box">
    <b>4 · Decision tiers (lender policy)</b>
    <span>The risk score maps to a status through cut-offs the lender controls:
    &lt;3% approve · 3–5% conditions · 5–7% manual review · 7–10% suspend · &gt;10% deny.
    A decision confidence score flags borderline files for human attention.</span>
  </div>
  <div class="arch-arrow">▼</div>
  <div class="arch-box human">
    <b>5 · Explanation — for the customer and the underwriter (SHAP)</b>
    <span>Every decision decomposes into per-factor contributions that sum exactly to the
    predicted risk. The customer gets plain-English reasons and improvement steps; the
    underwriter gets the precise numbers.</span>
  </div>
  <div class="arch-arrow">▼</div>
  <div class="arch-box human">
    <b>6 · Audit record (permanent)</b>
    <span>Inputs, rules evaluated, model output, confidence, policy applied, and the verbatim
    reasons shown to the customer — stored under a unique decision reference,
    reconstructable at any time.</span>
  </div>
</div>
""", unsafe_allow_html=True)

    st.divider()
    q1, q2, q3 = st.columns(3)
    with q1:
        st.markdown("**Is the AI deciding loans?**")
        st.caption("No. Rules you control decide the hard stops; the model scores risk; "
                   "your policy cut-offs turn risk into a status. Every layer is auditable.")
    with q2:
        st.markdown("**Can we change the cut-offs?**")
        st.caption("Yes — tiers and rules are policy settings, changeable by the credit "
                   "committee without retraining the model.")
    with q3:
        st.markdown("**What changes in production?**")
        st.caption("The model retrains on your real portfolio, document AI replaces manual "
                   "entry, and the engine plugs into your loan origination system. "
                   "The architecture stays exactly this.")

# ---------------- footer ----------------
st.divider()
st.caption(f"Innovatics · Lending Decision Intelligence · engine {ENGINE_VERSION} · "
           "POC on synthetic data · teaminnovatics.com")
