"""
Two-Stage Inference Pipeline for CWE Vulnerability Detection.

Reads CWE descriptions, CSSLP mapping, and remediation hints
from the Knowledge Base files (single source of truth).

Usage:
    python inference.py --code-file function.py                  # human format (default)
    python inference.py --code-file function.py --format json    # json output
    python inference.py --code-file function.py --format json --pretty
    cat function.py | python inference.py --stdin
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import joblib
from transformers import RobertaTokenizer, RobertaModel
from peft import LoraConfig, get_peft_model, TaskType


# Configuration
MODEL_NAME      = "microsoft/codebert-base"
HIDDEN_DIM      = 256
DROPOUT         = 0.3
MAX_LENGTH      = 512
LORA_R          = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.1


class CWEClassifier(nn.Module):
    """CodeBERT + LoRA + Classification Head."""
    def __init__(self, codebert, n_classes, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.codebert = codebert
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(768, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.codebert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_emb)


def select_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_knowledge_base(kb_dir: Path):
    """Load CWE descriptions, CSSLP mapping, and domain descriptions."""
    print("  Loading Knowledge Base...", file=sys.stderr)
    
    cwe_top25 = json.loads((kb_dir / "cwe_top25.json").read_text(encoding="utf-8"))
    cwe_data = cwe_top25.get("cwes", {})
    
    mapping_raw = json.loads((kb_dir / "cwe_csslp_mapping.json").read_text(encoding="utf-8"))
    cwe_to_domain = mapping_raw.get("mappings", {})
    
    domains_raw = json.loads((kb_dir / "csslp_domains.json").read_text(encoding="utf-8"))
    domain_data = domains_raw.get("domains", {})
    
    print(f"    Loaded {len(cwe_data)} CWE entries", file=sys.stderr)
    print(f"    Loaded {len(cwe_to_domain)} CSSLP mappings", file=sys.stderr)
    print(f"    Loaded {len(domain_data)} CSSLP domains", file=sys.stderr)
    
    return cwe_data, cwe_to_domain, domain_data


def get_cwe_info(cwe_id: str, cwe_data: dict, cwe_to_domain: dict, domain_data: dict):
    """Look up CWE description, CSSLP domain, and remediation hint from KB."""
    cwe_entry = cwe_data.get(cwe_id, {})
    mapping   = cwe_to_domain.get(cwe_id, {})
    
    name        = cwe_entry.get("name", "Unknown")
    full_name   = cwe_entry.get("full_name") or name
    remediation = cwe_entry.get("mitigation_description") or "Refer to MITRE CWE documentation."
    if len(remediation) > 600:
        remediation = remediation[:600].rsplit(". ", 1)[0] + "..."
    
    primary_code     = mapping.get("primary_domain", "")
    domain_entry     = domain_data.get(primary_code, {})
    primary_name     = domain_entry.get("name", "Unknown")
    secondary_codes  = mapping.get("secondary_domains", [])
    secondary_names  = [domain_data.get(c, {}).get("name", c) for c in secondary_codes]
    rationale        = mapping.get("rationale", "")
    phase_source     = mapping.get("phase_source", "")
    
    return {
        "cwe_id":            cwe_id,
        "name":              name,
        "full_name":         full_name,
        "primary_code":      primary_code,
        "primary_name":      primary_name,
        "secondary_codes":   secondary_codes,
        "secondary_names":   secondary_names,
        "rationale":         rationale,
        "phase_source":      phase_source,
        "remediation":       remediation,
        "mitigation_strategy": cwe_entry.get("mitigation_strategy", []),
    }


def load_models(models_dir: Path, device):
    """Load Stage 1 + Stage 2 models."""
    print("  Loading tokenizer...", file=sys.stderr)
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
    
    print("  Loading Stage 1 (CodeBERT frozen + Logistic Regression)...", file=sys.stderr)
    codebert_stage1 = RobertaModel.from_pretrained(MODEL_NAME).eval().to(device)
    lr_model = joblib.load(models_dir / "logistic_regression.pkl")
    
    print("  Loading Stage 2 (CodeBERT + LoRA + Classifier)...", file=sys.stderr)
    codebert_stage2 = RobertaModel.from_pretrained(MODEL_NAME)
    lora_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=["query", "value"],
        lora_dropout=LORA_DROPOUT, bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    codebert_stage2 = get_peft_model(codebert_stage2, lora_config)
    
    label_mapping = json.loads((models_dir / "label_mapping.json").read_text())
    idx_to_label = {int(k): v for k, v in label_mapping["idx_to_label"].items()}
    n_classes = len(idx_to_label)
    
    stage2_model = CWEClassifier(codebert_stage2, n_classes, HIDDEN_DIM, DROPOUT).to(device)
    stage2_model.load_state_dict(torch.load(models_dir / "cwe_classifier.pt", map_location=device))
    stage2_model.eval()
    
    print("  Models loaded successfully.", file=sys.stderr)
    return tokenizer, codebert_stage1, lr_model, stage2_model, idx_to_label


def tokenize_code(code: str, tokenizer):
    encoded = tokenizer(code, max_length=MAX_LENGTH, truncation=True,
                       padding="max_length", return_tensors="pt")
    return encoded["input_ids"], encoded["attention_mask"]


def stage1_inference(input_ids, attention_mask, codebert, lr_model, device):
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    with torch.no_grad():
        outputs = codebert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    proba = lr_model.predict_proba(cls_emb)[0, 1]
    return float(proba)


def stage2_inference(input_ids, attention_mask, model, idx_to_label, device):
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)
        pred_idx = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred_idx].item()
    return idx_to_label[pred_idx], float(confidence)


def analyze_function(code: str, file_name: str, tokenizer, codebert, lr_model,
                     stage2_model, idx_to_label, cwe_data, cwe_to_domain,
                     domain_data, device, threshold=0.5):
    """Run the full two-stage pipeline."""
    input_ids, attention_mask = tokenize_code(code, tokenizer)
    
    vuln_proba = stage1_inference(input_ids, attention_mask, codebert, lr_model, device)
    
    result = {
        "file_name": file_name,
        "stage1": {
            "vulnerability_probability": round(vuln_proba, 4),
            "decision":                  "vulnerable" if vuln_proba > threshold else "safe",
            "threshold":                 threshold,
        },
        "stage2":              None,
        "csslp_primary":       None,
        "csslp_primary_name":  None,
        "csslp_secondary":     None,
        "csslp_secondary_names": None,
        "phase_source":        None,
        "rationale":           None,
        "remediation_hint":    None,
        "mitigation_strategy": None,
    }
    
    if vuln_proba > threshold:
        predicted_cwe, confidence = stage2_inference(
            input_ids, attention_mask, stage2_model, idx_to_label, device
        )
        cwe_info = get_cwe_info(predicted_cwe, cwe_data, cwe_to_domain, domain_data)
        
        result["stage2"] = {
            "predicted_cwe":     cwe_info["cwe_id"],
            "cwe_name":          cwe_info["name"],
            "cwe_full_name":     cwe_info["full_name"],
            "confidence":        round(confidence, 4),
        }
        result["csslp_primary"]          = cwe_info["primary_code"]
        result["csslp_primary_name"]     = cwe_info["primary_name"]
        result["csslp_secondary"]        = cwe_info["secondary_codes"]
        result["csslp_secondary_names"]  = cwe_info["secondary_names"]
        result["phase_source"]           = cwe_info["phase_source"]
        result["rationale"]              = cwe_info["rationale"]
        result["remediation_hint"]       = cwe_info["remediation"]
        result["mitigation_strategy"]    = cwe_info["mitigation_strategy"]
    
    return result


def wrap_text(text: str, indent: str = "     ", width: int = 65) -> str:
    """Wrap long text for readable output."""
    if not text:
        return f"{indent}(none)"
    return textwrap.fill(text, width=width,
                         initial_indent=indent,
                         subsequent_indent=indent)


def section_line(title: str) -> str:
    return f"\n{title}\n" + "─" * 65


def render_human_report(result: dict) -> str:
    """Render the analysis result as a human-readable report (5.A style)."""
    lines = []
    file_name = result.get("file_name", "<stdin>")
    
    # Header (file name instead of EXAMPLE)
    lines.append("╔" + "═" * 65 + "╗")
    lines.append(f"║  📄 {file_name:<60} ║")
    lines.append("╚" + "═" * 65 + "╝")
    
    # INPUT
    lines.append(section_line("📋 INPUT (Function from Developer)"))
    lines.append(f"   File:           {file_name}")
    lines.append(f"   Analyzed by:    Two-Stage CWE Detection Pipeline")
    
    # STAGE 1 — Anomaly Detection
    stage1 = result["stage1"]
    decision = stage1["decision"].upper()
    proba    = stage1["vulnerability_probability"]
    threshold = stage1["threshold"]
    icon = "⚠️ " if decision == "VULNERABLE" else "✅"
    
    lines.append(section_line("🔍 STAGE 1 — ANOMALY DETECTION"))
    lines.append(f"   Probability:    {proba:.4f}")
    lines.append(f"   Threshold:      {threshold}")
    lines.append(f"   Decision:       {decision} {icon}")
    
    # If safe → stop here
    if decision == "SAFE":
        lines.append(section_line("✅ VERDICT"))
        lines.append("   No vulnerability detected.")
        lines.append("   Stage 2 (CWE Classification) was not invoked.")
        lines.append("")
        return "\n".join(lines)
    
    # STAGE 2 — CWE Classification
    stage2 = result["stage2"]
    lines.append(section_line("🏷️  CWE CLASSIFICATION (from cwe_top25.json)"))
    lines.append(f"   CWE ID:         {stage2['predicted_cwe']}")
    lines.append(f"   Name:           {stage2['cwe_name']}")
    lines.append(f"   Full Name:      {stage2['cwe_full_name']}")
    lines.append(f"   Confidence:     {stage2['confidence'] * 100:.2f}%")
    
    # CSSLP Domain
    lines.append(section_line("🎯 CSSLP DOMAIN OWNERSHIP (from cwe_csslp_mapping.json)"))
    lines.append(f"   Primary:        {result['csslp_primary']}")
    lines.append(f"   Domain Name:    {result['csslp_primary_name']}")
    
    secondary_codes = result.get("csslp_secondary") or []
    secondary_names = result.get("csslp_secondary_names") or []
    if secondary_codes:
        sec_pairs = [f"{c} ({n})" for c, n in zip(secondary_codes, secondary_names)]
        lines.append(f"   Secondary:      {', '.join(sec_pairs)}")
    else:
        lines.append(f"   Secondary:      []")
    
    lines.append(f"   Phase Source:   {result.get('phase_source', 'n/a')}")
    lines.append("")
    lines.append("   Rationale:")
    lines.append(wrap_text(result.get("rationale", ""), indent="     "))
    
    # Fix Recommendation
    lines.append(section_line("💡 FIX RECOMMENDATION (from cwe_top25.json mitigations)"))
    strategies = result.get("mitigation_strategy") or []
    if strategies:
        lines.append("   MITRE Strategies:")
        for s in strategies:
            lines.append(f"     • {s}")
    else:
        lines.append("   MITRE Strategies:  (none specified)")
    
    lines.append("")
    lines.append("   Guidance:")
    lines.append(wrap_text(result.get("remediation_hint", ""), indent="     "))
    
    # Traceability
    lines.append(section_line("✅ TRACEABILITY"))
    lines.append("   CWE source:     MITRE CWE XML (View 1430)")
    lines.append("   Domain source:  ISC² CBK 2023 Refresh")
    lines.append("   Mapping rule:   Phase → Domain (introduction_phase)")
    lines.append("   ML Model:       Two-Stage Pipeline (LR + CodeBERT-LoRA)")
    lines.append("")
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-file",  type=Path, help="Path to source file")
    parser.add_argument("--stdin",      action="store_true", help="Read code from stdin")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--kb-dir",     type=Path, default=Path("kb"))
    parser.add_argument("--threshold",  type=float, default=0.5)
    parser.add_argument("--format",     choices=["human", "json"], default="human",
                        help="Output format (default: human)")
    parser.add_argument("--pretty",     action="store_true",
                        help="Pretty-print JSON (only with --format json)")
    args = parser.parse_args()
    
    # Get code + file name
    if args.code_file:
        code = args.code_file.read_text()
        file_name = args.code_file.name
    elif args.stdin:
        code = sys.stdin.read()
        file_name = "<stdin>"
    else:
        print("ERROR: Provide --code-file or --stdin", file=sys.stderr)
        sys.exit(1)
    
    if not code.strip():
        print("ERROR: Empty input", file=sys.stderr)
        sys.exit(1)
    
    device = select_device()
    print(f"  Device: {device}", file=sys.stderr)
    
    cwe_data, cwe_to_domain, domain_data = load_knowledge_base(args.kb_dir)
    tokenizer, codebert, lr_model, stage2_model, idx_to_label = load_models(
        args.models_dir, device
    )
    
    result = analyze_function(
        code, file_name, tokenizer, codebert, lr_model, stage2_model,
        idx_to_label, cwe_data, cwe_to_domain, domain_data,
        device, threshold=args.threshold
    )
    
    # Output
    if args.format == "human":
        print(render_human_report(result))
    else:  # json
        if args.pretty:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()