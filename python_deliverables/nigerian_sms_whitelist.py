"""
================================================================================
Nigerian Domain-Specific Whitelist & Regex Rule-Based Filter
================================================================================
Designed as a pre-filter / hybrid guardrail alongside TF-IDF + SVM / NB /
Logistic Regression classifiers for SMS spam detection in Nigeria.

Purpose:
  Reduces false positives on legitimate Nigerian transactional SMS messages:
    1. Commercial Bank & Fintech Alerts (Access, GTBank, Zenith, FirstBank, UBA,
       Fidelity, FCMB, Stanbic IBTC, Sterling, Union, Wema/ALAT, Kuda, OPay,
       PalmPay, Moniepoint).
    2. Nigerian Bank & Telco USSD Shortcodes (*901#, *737#, *966#, *894#,
       *919#, *945#, *310#, *311#, *312#, *323#, *777#, etc.).
    3. Nigerian Mobile Network Operators (MTN, Airtel, Glo, 9mobile) airtime
       recharge, data balance, and bundle subscription notifications.

Security Note (Anti-Spoofing Guardrail):
  Before whitelisting an SMS as safe ("Ham"), the filter checks for explicit
  phishing/lottery indicators (suspicious external links, prize claim wording,
  or requests to click links to unlock suspended accounts). Messages containing
  those indicators are NOT whitelisted and are routed to the ML classifier.
"""

import re
from typing import Any, Dict, List, Tuple

# ------------------------------------------------------------------------------
# 1. Nigerian Commercial Banks & Fintech Whitelist
# ------------------------------------------------------------------------------
NIGERIAN_BANK_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\baccess\s*bank\b", re.IGNORECASE),
    re.compile(r"\b(?:gtbank|gtb|guaranty\s*trust(?:\s*bank)?)\b", re.IGNORECASE),
    re.compile(r"\bzenith(?:\s*bank)?\b", re.IGNORECASE),
    re.compile(r"\bfirst\s*bank(?:\s*of\s*nigeria)?\b|\bfbn\b", re.IGNORECASE),
    re.compile(r"\buba\b|\bunited\s*bank\s*for\s*africa\b", re.IGNORECASE),
    re.compile(r"\bfidelity(?:\s*bank)?\b", re.IGNORECASE),
    re.compile(r"\bfcmb\b|\bfirst\s*city\s*monument\s*bank\b", re.IGNORECASE),
    re.compile(r"\bstanbic(?:\s*ibtc)?\b", re.IGNORECASE),
    re.compile(r"\bsterling(?:\s*bank)?\b", re.IGNORECASE),
    re.compile(r"\bunion\s*bank\b", re.IGNORECASE),
    re.compile(r"\bwema(?:\s*bank)?\b|\balat(?:\s*by\s*wema)?\b", re.IGNORECASE),
    re.compile(r"\bkuda(?:\s*bank|\s*mfb)?\b", re.IGNORECASE),
    re.compile(r"\bopay\b", re.IGNORECASE),
    re.compile(r"\bpalmpay\b", re.IGNORECASE),
    re.compile(r"\bmoniepoint\b", re.IGNORECASE),
]

# Common Nigerian bank SMS alert headers, currency markers, and transaction triggers
BANK_TRIGGER_REGEX = re.compile(
    r"\b(?:alert|cr|dr|acct|account|nuban|available\s+balance|avail\.?\s*bal|"
    r"ledger(?:\s+bal(?:ance)?)?|otp|one[- ]time\s+password|token|amt|ngn|bal)\b|"
    r"(?:\u20a6|ngn\s*[\d,]+(?:\.\d{2})?)",
    re.IGNORECASE,
)

# Structural Nigerian NUBAN / masked account pattern (e.g., 012***6789, XXXX4321, Acct: 0012345678)
ACCOUNT_MASK_REGEX = re.compile(
    r"(?:\b(?:acct|account|nuban)\s*[:#-]?\s*(?:[x*\d]{4,10}|\d{10})\b)|"
    r"(?:\b\d{2,4}[x*]{3,6}\d{2,4}\b)",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------------
# 2. Nigerian Bank & Telco USSD Shortcode Patterns
# ------------------------------------------------------------------------------
# Bank codes: *901# (Access), *737# (GTBank), *966# (Zenith), *894# (FirstBank),
# *919# (UBA), *945# (Wema), *770# (Fidelity), *329# (FCMB), *822# (Sterling),
# *826# (Union), *909# (Stanbic), *955# (OPay), *861# (PalmPay), *5573# (Moniepoint)
# Telco NCC harmonized codes: *310#, *311#, *312#, *323#, *777#, *300#, *301#, *303#, *305#, *321#
NIGERIAN_USSD_REGEX = re.compile(
    r"\*(?:901|737|966|894|919|945|770|329|822|826|909|955|861|5573|"
    r"310|311|312|323|777|300|301|303|305|321)(?:\*[\d]+)*#",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------------
# 3. Nigerian Mobile Network Operators (MNOs) & Transactional Telco Context
# ------------------------------------------------------------------------------
MNO_OPERATOR_REGEX = re.compile(
    r"\b(?:mtn(?:\s*ng|\s*nigeria)?|airtel(?:\s*nigeria)?|glo(?:\s*world|\s*ng)?|9mobile)\b",
    re.IGNORECASE,
)

MNO_TRANSACTION_REGEX = re.compile(
    r"\b(?:airtime|recharge(?:d)?|top[- ]?up|data\s*balance|data\s*plan|"
    r"data\s*bundle|remaining\s*data|tariff\s*plan|subscription|auto[- ]?renew|"
    r"expires?\s+on|valid\s+(?:till|until)|bonus\s+balance|mb|gb)\b",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------------
# 4. Anti-Spoofing / Phishing Disqualifiers
# ------------------------------------------------------------------------------
# Prevents attackers from bypassing the classifier simply by prefixing "GTBank"
# or "*737#" onto a lottery scam or external phishing URL.
PHISHING_DISQUALIFIER_REGEX = re.compile(
    r"(?:https?://[^\s]+)|"
    r"\b(?:won\s+(?:a\s+)?(?:prize|cash|lottery|iphone|macbook)|"
    r"claim\s+(?:your\s+)?(?:reward|prize|bonus|winnings)|"
    r"click\s+(?:here|link|this\s+link)|"
    r"verify\s+(?:your\s+)?(?:bvn|nin|pin|atm\s+card)\s+(?:at|via|here)|"
    r"double\s+your\s+(?:bitcoin|money|investment)|"
    r"congratulations[!,\s]+you\s+(?:have\s+)?won)\b",
    re.IGNORECASE,
)


def is_trusted_transaction(text: str) -> Tuple[bool, Dict[str, Any]]:
    """
    Evaluates an incoming SMS against Nigerian banking, USSD, and MNO whitelist
    patterns before/alongside the ML model.

    Returns:
        (is_trusted, metadata_dict)
        - is_trusted (bool): True if message matches legitimate Nigerian transactional
          patterns and passes anti-spoofing checks -> safe to classify as "Ham".
        - metadata_dict (dict): Diagnostic info including rule category, matched
          tokens/patterns, and disqualifier status.
    """
    if not isinstance(text, str) or not text.strip():
        return False, {
            "category": "none",
            "reason": "Empty input",
            "matched_patterns": [],
            "disqualified_by_phishing_check": False,
        }

    # Step 0: Anti-spoofing check for phishing links / lottery claims
    phishing_match = PHISHING_DISQUALIFIER_REGEX.search(text)
    if phishing_match:
        return False, {
            "category": "disqualified",
            "reason": f"Phishing/scam indicator detected ('{phishing_match.group(0)}'); routed to ML classifier.",
            "matched_patterns": [phishing_match.group(0)],
            "disqualified_by_phishing_check": True,
        }

    matched_patterns: List[str] = []

    # Step 1: Check Nigerian Bank / Fintech name + Financial Alert Trigger
    bank_hits = [p.search(text).group(0) for p in NIGERIAN_BANK_PATTERNS if p.search(text)]
    trigger_hits = BANK_TRIGGER_REGEX.findall(text)
    acct_mask_hit = ACCOUNT_MASK_REGEX.search(text)

    if bank_hits and (trigger_hits or acct_mask_hit):
        matched_patterns.extend(bank_hits)
        matched_patterns.extend(list(dict.fromkeys(trigger_hits))[:5])
        if acct_mask_hit:
            matched_patterns.append(acct_mask_hit.group(0))
        return True, {
            "category": "Nigerian Bank / Fintech Alert",
            "reason": f"Matched Nigerian financial institution ({', '.join(bank_hits)}) with transactional trigger terms.",
            "matched_patterns": matched_patterns,
            "disqualified_by_phishing_check": False,
        }

    # Generic structured bank debit/credit SMS (e.g., "CR Amt: NGN5,000.00 Acct: 012***890 Avail Bal: NGN42,100.00")
    unique_triggers = list(dict.fromkeys(t.lower() for t in trigger_hits))
    if len(unique_triggers) >= 3 and acct_mask_hit:
        matched_patterns.extend(unique_triggers[:5])
        matched_patterns.append(acct_mask_hit.group(0))
        return True, {
            "category": "Nigerian Banking Transaction Structure",
            "reason": "Matched structured NUBAN/masked account debit-credit alert format.",
            "matched_patterns": matched_patterns,
            "disqualified_by_phishing_check": False,
        }

    # Step 2: Check Nigerian Bank & Telco USSD Shortcodes (*901#, *737#, *312#, etc.)
    ussd_hits = NIGERIAN_USSD_REGEX.findall(text)
    if ussd_hits:
        matched_patterns.extend(list(dict.fromkeys(ussd_hits)))
        return True, {
            "category": "Nigerian USSD Shortcode",
            "reason": f"Matched whitelisted Nigerian bank/telco USSD shortcode ({', '.join(matched_patterns)}).",
            "matched_patterns": matched_patterns,
            "disqualified_by_phishing_check": False,
        }

    # Step 3: Check Nigerian MNOs (MTN, Airtel, Glo, 9mobile) + Telecom Notification Context
    mno_hits = MNO_OPERATOR_REGEX.findall(text)
    mno_ctx_hits = MNO_TRANSACTION_REGEX.findall(text)
    if mno_hits and mno_ctx_hits:
        matched_patterns.extend(list(dict.fromkeys(mno_hits)))
        matched_patterns.extend(list(dict.fromkeys(mno_ctx_hits))[:4])
        return True, {
            "category": "Nigerian MNO Notification",
            "reason": f"Matched Nigerian telecom operator ({', '.join(dict.fromkeys(mno_hits))}) airtime/data/subscription notice.",
            "matched_patterns": matched_patterns,
            "disqualified_by_phishing_check": False,
        }

    return False, {
        "category": "none",
        "reason": "No trusted Nigerian transactional pattern matched; delegating to ML classifier.",
        "matched_patterns": [],
        "disqualified_by_phishing_check": False,
    }


def classify_sms_hybrid(text: str, vectorizer: Any, classifier: Any, preprocess_fn: Any) -> Dict[str, Any]:
    """
    Hybrid Inference Pipeline combining the Nigerian Whitelist Pre-Filter with
    the trained TF-IDF / SVM (or NB / Logistic Regression) ML model.
    """
    trusted, meta = is_trusted_transaction(text)
    if trusted:
        return {
            "label": "ham",
            "source": "whitelist_rule",
            "confidence": 1.0,
            "rule_metadata": meta,
            "preprocessed_text": preprocess_fn(text),
        }

    cleaned = preprocess_fn(text)
    features = vectorizer.transform([cleaned])
    pred = classifier.predict(features)[0]
    label = "spam" if pred == 1 else "ham"

    confidence = 1.0
    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(features)[0]
        confidence = float(probs[1] if label == "spam" else probs[0])
    elif hasattr(classifier, "decision_function"):
        import math
        margin = float(classifier.decision_function(features)[0])
        spam_prob = 1.0 / (1.0 + math.exp(-margin))
        confidence = spam_prob if label == "spam" else (1.0 - spam_prob)

    return {
        "label": label,
        "source": "ml_classifier",
        "confidence": round(confidence, 4),
        "rule_metadata": meta,
        "preprocessed_text": cleaned,
    }


if __name__ == "__main__":
    # Quick verification examples
    samples = [
        "GTBank Alert: DR Amt: NGN15,000.00 Acct: 012***8901 Avail Bal: NGN142,300.50",
        "Access Bank OTP: Your one-time password for transaction is 492810. Do not share.",
        "Dial *737*50*1000# on your GTBank line or *901# on Access Bank to transfer funds.",
        "Yello! Your MTN data balance is 2.45GB valid till 2026-12-01. Dial *323# to check.",
        "CONGRATULATIONS! You WON a GTBank 1,000,000 cash prize! Click http://claim-gtb.biz now!",
    ]
    for msg in samples:
        matched, info = is_trusted_transaction(msg)
        print(f"Matched={matched} | Category={info['category']} | Reason={info['reason']}")
