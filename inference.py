"""
Two-Stage Inference Pipeline for CWE Vulnerability Detection.

Accepts a full source file, extracts its functions (tree-sitter),
cleans each one, and runs the two-stage pipeline per function.

Reads CWE descriptions, CSSLP mapping, and remediation hints
from the Knowledge Base files (single source of truth).

Usage:
    python inference.py --code-file file.go
    python inference.py --code-file file.py --format json
    cat file.go | python inference.py --stdin
"""
from __future__ import annotations

import argparse
import json
import re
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


# ============================================================
# Function Extraction config (mirrors extract_functions.py)
# ============================================================
LANGUAGE_CONFIG = {
    ".go":    ("go",         {"function_declaration", "method_declaration"}),
    ".java":  ("java",       {"method_declaration", "constructor_declaration"}),
    ".py":    ("python",     {"function_definition"}),
    ".ts":    ("typescript", {"function_declaration", "method_definition", "arrow_function"}),
    ".tsx":   ("tsx",        {"function_declaration", "method_definition", "arrow_function"}),
    ".js":    ("javascript", {"function_declaration", "method_definition", "arrow_function"}),
    ".jsx":   ("javascript", {"function_declaration", "method_definition", "arrow_function"}),
    ".rs":    ("rust",       {"function_item"}),
    ".cpp":   ("cpp",        {"function_definition"}),
    ".cc":    ("cpp",        {"function_definition"}),
    ".cxx":   ("cpp",        {"function_definition"}),
    ".hpp":   ("cpp",        {"function_definition"}),
    ".h":     ("cpp",        {"function_definition"}),
    ".cs":    ("csharp",     {"method_declaration", "constructor_declaration"}),
    ".php":   ("php",        {"function_definition", "method_declaration"}),
    ".rb":    ("ruby",       {"method", "singleton_method"}),
    ".ex":    ("elixir",     {"call"}),
    ".exs":   ("elixir",     {"call"}),
}

C_STYLE_LANGS   = {"go", "java", "javascript", "typescript", "tsx",
                   "cpp", "csharp", "rust", "php"}
HASH_STYLE_LANGS = {"python", "ruby", "elixir"}


# ============================================================
# Cleaning (mirrors clean_functions.py)
# ============================================================
def clean_code(code: str, language: str) -> str:
    """Remove comments and normalize whitespace (language-aware)."""
    if language in C_STYLE_LANGS:
        code = re.sub(r"/\*[\s\S]*?\*/", "", code)
        code = re.sub(r"//.*", "", code)
    elif language in HASH_STYLE_LANGS:
        code = re.sub(r'"""[\s\S]*?"""', "", code)
        code = re.sub(r"'''[\s\S]*?'''", "", code)
        code = re.sub(r"#.*", "", code)
    # normalize whitespace
    lines = [ln.rstrip() for ln in code.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    cleaned, prev_blank = [], False
    for ln in lines:
        is_blank = not ln.strip()
        if is_blank and prev_blank:
            continue
        cleaned.append(ln)
        prev_blank = is_blank
    return "\n".join(cleaned)


# ============================================================
# Function Extraction (mirrors extract_functions.py)
# ============================================================
_parser_cache = {}


def get_cached_parser(language: str):
    if language not in _parser_cache:
        try:
            from tree_sitter_language_pack import get_parser
            _parser_cache[language] = get_parser(language)
        except Exception as e:
            print(f"  [warn] no parser for {language}: {e}", file=sys.stderr)
            _parser_cache[language] = None
    return _parser_cache[language]


def _extract_name(node, source_bytes: bytes) -> str:
    for child in node.children:
        if child.type in {"identifier", "name", "field_identifier",
                           "property_identifier"}:
            return source_bytes[child.start_byte:child.end_byte].decode(
                "utf-8", errors="replace")
    for child in node.children:
        for sub in child.children:
            if sub.type in {"identifier", "name"}:
                return source_bytes[sub.start_byte:sub.end_byte].decode(
                    "utf-8", errors="replace")
    return "<anonymous>"


def _walk(node, source_bytes, function_types):
    if node.type in function_types:
        code = source_bytes[node.start_byte:node.end_byte].decode(
            "utf-8", errors="replace")
        name = _extract_name(node, source_bytes)
        yield name, code
    for child in node.children:
        yield from _walk(child, source_bytes, function_types)


def extract_functions(code: str, ext: str):
    """Extract (name, code, language) tuples from a source file.

    Returns an empty list if the language is unsupported or no
    function is found, signalling the caller to fall back to
    whole-file analysis.
    """
    ext = ext.lower()
    if ext not in LANGUAGE_CONFIG:
        return []
    language, function_types = LANGUAGE_CONFIG[ext]
    parser = get_cached_parser(language)
    if parser is None:
        return []
    try:
        source_bytes = code.encode("utf-8")
        tree = parser.parse(source_bytes)
    except Exception:
        return []
    funcs = []
    for name, fcode in _walk(tree.root_node, source_bytes, function_types):
        funcs.append({"name": name, "code": fcode, "language": language})
    return funcs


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


def get_cwe_info(cwe_id, cwe_data, cwe_to_domain, domain_data):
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
        "cwe_id": cwe_id, "name": name, "full_name": full_name,
        "primary_code": primary_code, "primary_name": primary_name,
        "secondary_codes": secondary_codes, "secondary_names": secondary_names,
        "rationale": rationale, "phase_source": phase_source,
        "remediation": remediation,
        "mitigation_strategy": cwe_entry.get("mitigation_strategy", []),
    }


def load_models(models_dir: Path, device):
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


def tokenize_code(code, tokenizer):
    encoded = tokenizer(code, max_length=MAX_LENGTH, truncation=True,
                       padding="max_length", return_tensors="pt")
    return encoded["input_ids"], encoded["attention_mask"]


def stage1_inference(input_ids, attention_mask, codebert, lr_model, device):
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    with torch.no_grad():
        outputs = codebert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    return float(lr_model.predict_proba(cls_emb)[0, 1])


def stage2_inference(input_ids, attention_mask, model, idx_to_label, device):
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)
        pred_idx = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred_idx].item()
    return idx_to_label[pred_idx], float(confidence)


def analyze_function(code, file_name, func_name, tokenizer, codebert, lr_model,
                     stage2_model, idx_to_label, cwe_data, cwe_to_domain,
                     domain_data, device, threshold=0.5):
    """Run the full two-stage pipeline on a single function."""
    input_ids, attention_mask = tokenize_code(code, tokenizer)
    vuln_proba = stage1_inference(input_ids, attention_mask, codebert, lr_model, device)
    result = {
        "file_name":     file_name,
        "function_name": func_name,
        "stage1": {
            "vulnerability_probability": round(vuln_proba, 4),
            "decision":  "vulnerable" if vuln_proba > threshold else "safe",
            "threshold": threshold,
        },
        "stage2": None, "csslp_primary": None, "csslp_primary_name": None,
        "csslp_secondary": None, "csslp_secondary_names": None,
        "phase_source": None, "rationale": None,
        "remediation_hint": None, "mitigation_strategy": None,
    }
    if vuln_proba > threshold:
        predicted_cwe, confidence = stage2_inference(
            input_ids, attention_mask, stage2_model, idx_to_label, device)
        cwe_info = get_cwe_info(predicted_cwe, cwe_data, cwe_to_domain, domain_data)
        result["stage2"] = {
            "predicted_cwe": cwe_info["cwe_id"],
            "cwe_name":      cwe_info["name"],
            "cwe_full_name": cwe_info["full_name"],
            "confidence":    round(confidence, 4),
        }
        result["csslp_primary"]         = cwe_info["primary_code"]
        result["csslp_primary_name"]    = cwe_info["primary_name"]
        result["csslp_secondary"]       = cwe_info["secondary_codes"]
        result["csslp_secondary_names"] = cwe_info["secondary_names"]
        result["phase_source"]          = cwe_info["phase_source"]
        result["rationale"]             = cwe_info["rationale"]
        result["remediation_hint"]      = cwe_info["remediation"]
        result["mitigation_strategy"]   = cwe_info["mitigation_strategy"]
    return result


def wrap_text(text, indent="     ", width=65):
    if not text:
        return f"{indent}(none)"
    return textwrap.fill(text, width=width,
                         initial_indent=indent, subsequent_indent=indent)


def section_line(title):
    return f"\n{title}\n" + "─" * 65


def render_human_report(result):
    """Render one function's analysis as a human-readable report."""
    lines = []
    file_name = result.get("file_name", "<stdin>")
    func_name = result.get("function_name") or "<file>"

    lines.append("╔" + "═" * 65 + "╗")
    header = f"📄 {file_name}  ▸  {func_name}"
    lines.append(f"║  {header:<62} ║")
    lines.append("╚" + "═" * 65 + "╝")

    lines.append(section_line("📋 INPUT (Function from Developer)"))
    lines.append(f"   File:           {file_name}")
    lines.append(f"   Function:       {func_name}")
    lines.append(f"   Analyzed by:    Two-Stage CWE Detection Pipeline")

    stage1 = result["stage1"]
    decision = stage1["decision"].upper()
    proba = stage1["vulnerability_probability"]
    threshold = stage1["threshold"]
    icon = "⚠️ " if decision == "VULNERABLE" else "✅"

    lines.append(section_line("🔍 STAGE 1 — ANOMALY DETECTION"))
    lines.append(f"   Probability:    {proba:.4f}")
    lines.append(f"   Threshold:      {threshold}")
    lines.append(f"   Decision:       {decision} {icon}")

    if decision == "SAFE":
        lines.append(section_line("✅ VERDICT"))
        lines.append("   No vulnerability detected.")
        lines.append("   Stage 2 (CWE Classification) was not invoked.")
        lines.append("")
        return "\n".join(lines)

    stage2 = result["stage2"]
    lines.append(section_line("🏷️  CWE CLASSIFICATION (from cwe_top25.json)"))
    lines.append(f"   CWE ID:         {stage2['predicted_cwe']}")
    lines.append(f"   Name:           {stage2['cwe_name']}")
    lines.append(f"   Full Name:      {stage2['cwe_full_name']}")
    lines.append(f"   Confidence:     {stage2['confidence'] * 100:.2f}%")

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
    parser.add_argument("--ext",        type=str, default=None,
                        help="File extension hint when using --stdin (e.g. .go)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--kb-dir",     type=Path, default=Path("kb"))
    parser.add_argument("--threshold",  type=float, default=0.5)
    parser.add_argument("--format",     choices=["human", "json"], default="human")
    parser.add_argument("--pretty",     action="store_true")
    args = parser.parse_args()

    if args.code_file:
        code = args.code_file.read_text()
        file_name = args.code_file.name
        ext = args.ext or args.code_file.suffix
    elif args.stdin:
        code = sys.stdin.read()
        file_name = "<stdin>"
        ext = args.ext or ""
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
        args.models_dir, device)

    # --- Function extraction ---
    functions = extract_functions(code, ext)
    if functions:
        print(f"  Extracted {len(functions)} function(s) from {file_name}",
              file=sys.stderr)
        units = [
            {"name": f["name"], "code": clean_code(f["code"], f["language"])}
            for f in functions
        ]
    else:
        # Fallback: analyze the whole input as a single unit
        print("  No functions extracted; analyzing whole input.",
              file=sys.stderr)
        units = [{"name": None, "code": code}]

    # --- Analyze each function ---
    results = []
    for unit in units:
        if not unit["code"].strip():
            continue
        results.append(analyze_function(
            unit["code"], file_name, unit["name"], tokenizer, codebert,
            lr_model, stage2_model, idx_to_label, cwe_data, cwe_to_domain,
            domain_data, device, threshold=args.threshold))

    vuln_results = [r for r in results if r["stage1"]["decision"] == "vulnerable"]

    # --- Output ---
    if args.format == "human":
        for r in vuln_results:
            print(render_human_report(r))
        safe_count = len(results) - len(vuln_results)
        print(f"\n  Summary: {len(results)} function(s) analyzed, "
              f"{len(vuln_results)} vulnerable, {safe_count} safe.\n")
    else:  # json
        payload = {
            "file_name":          file_name,
            "functions_analyzed": len(results),
            "vulnerable_count":   len(vuln_results),
            "results":            results,
        }
        if args.pretty:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
