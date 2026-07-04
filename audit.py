"""
Decision audit trail for the lending engine.

Every decision — approved or declined, document-intake or manual — produces a
permanent, self-contained audit record answering: WHAT inputs were used, WHICH
rules fired, WHAT the model predicted and why, HOW that mapped to the status
shown to the customer, and WHEN.

Records are append-only JSON lines in audit_log.jsonl (in production this
would be a database table with retention policy; the record structure is the
part that matters).
"""
import json
import os
import uuid
from datetime import datetime, timezone

AUDIT_PATH = "audit_log.jsonl"
ENGINE_VERSION = "POC-1.0"


def new_decision_id() -> str:
    return "LND-" + datetime.now().strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()


def build_audit_record(
    *,
    decision_id: str,
    intake_mode: str,                 # "document_upload" | "manual_entry"
    inputs: dict,                     # the 7 model features actually used
    source_documents: list | None,    # filenames, if document intake
    extracted_values: dict | None,    # raw extracted values, if document intake
    underwriting_math: list | None,   # audit trail lines from feature computation
    policy_rules: list,               # [{rule, threshold, applicant_value, result}]
    model_output: dict | None,        # {pd_percent, baseline_percent, contributions:{feat: pts}}
    decision_tiers: list,             # the tier policy applied
    final_status: str,
    customer_reasons: list,           # plain-English reasons shown to the customer
    model_meta: dict,
) -> dict:
    return {
        "decision_id": decision_id,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "engine_version": ENGINE_VERSION,
        "model_fingerprint": {
            "algorithm": "XGBoost regressor (600 trees, depth 4)",
            "trained_on": f"{model_meta.get('n_train', 'n/a')} historical files",
            "holdout_r2": model_meta.get("test_r2"),
        },
        "intake": {
            "mode": intake_mode,
            "source_documents": source_documents or [],
            "extracted_values": extracted_values or {},
            "underwriting_math": underwriting_math or [],
        },
        "inputs_used_for_decision": inputs,
        "policy_rules_evaluated": policy_rules,
        "model_output": model_output,   # None when a hard rule decided before the model
        "decision_policy": {"tiers": decision_tiers},
        "final_status": final_status,
        "customer_communication": {"reasons_shown": customer_reasons},
    }


def append_record(record: dict, path: str = AUDIT_PATH) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_records(path: str = AUDIT_PATH) -> list:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out
