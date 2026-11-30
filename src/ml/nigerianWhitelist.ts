export interface WhitelistEvaluation {
  isTrusted: boolean;
  category: string;
  reason: string;
  matchedPatterns: string[];
  disqualifiedByPhishingCheck: boolean;
}

const NIGERIAN_BANK_PATTERNS: RegExp[] = [
  /\baccess\s*bank\b/i,
  /\b(?:gtbank|gtb|guaranty\s*trust(?:\s*bank)?)\b/i,
  /\bzenith(?:\s*bank)?\b/i,
  /\bfirst\s*bank(?:\s*of\s*nigeria)?\b|\bfbn\b/i,
  /\buba\b|\bunited\s*bank\s*for\s*africa\b/i,
  /\bfidelity(?:\s*bank)?\b/i,
  /\bfcmb\b|\bfirst\s*city\s*monument\s*bank\b/i,
  /\bstanbic(?:\s*ibtc)?\b/i,
  /\bsterling(?:\s*bank)?\b/i,
  /\bunion\s*bank\b/i,
  /\bwema(?:\s*bank)?\b|\balat(?:\s*by\s*wema)?\b/i,
  /\bkuda(?:\s*bank|\s*mfb)?\b/i,
  /\bopay\b/i,
  /\bpalmpay\b/i,
  /\bmoniepoint\b/i,
];

const BANK_TRIGGER_REGEX =
  /\b(?:alert|cr|dr|acct|account|nuban|available\s+balance|avail\.?\s*bal|ledger(?:\s+bal(?:ance)?)?|otp|one[- ]time\s+password|token|amt|ngn|bal)\b|\u20a6|ngn\s*[\d,]+(?:\.\d{2})?/gi;

const ACCOUNT_MASK_REGEX =
  /(?:\b(?:acct|account|nuban)\s*[:#-]?\s*(?:[x*\d]{4,10}|\d{10})\b)|(?:\b\d{2,4}[x*]{3,6}\d{2,4}\b)/i;

const NIGERIAN_USSD_REGEX =
  /\*(?:901|737|966|894|919|945|770|329|822|826|909|955|861|5573|310|311|312|323|777|300|301|303|305|321)(?:\*\d+)*#/gi;

const MNO_OPERATOR_REGEX =
  /\b(?:mtn(?:\s*ng|\s*nigeria)?|airtel(?:\s*nigeria)?|glo(?:\s*world|\s*ng)?|9mobile)\b/gi;

const MNO_TRANSACTION_REGEX =
  /\b(?:airtime|recharge(?:d)?|top[- ]?up|data\s*balance|data\s*plan|data\s*bundle|remaining\s*data|tariff\s*plan|subscription|auto[- ]?renew|expires?\s+on|valid\s+(?:till|until)|bonus\s+balance|mb|gb)\b/gi;

const PHISHING_DISQUALIFIER_REGEX =
  /(?:https?:\/\/\S+)|\b(?:won\s+(?:a\s+)?(?:prize|cash|lottery|iphone|macbook)|claim\s+(?:your\s+)?(?:reward|prize|bonus|winnings)|click\s+(?:here|link|this\s+link)|verify\s+(?:your\s+)?(?:bvn|nin|pin|atm\s+card)\s+(?:at|via|here)|double\s+your\s+(?:bitcoin|money|investment)|congratulations[!,\s]+you\s+(?:have\s+)?won)\b/i;

function dedupe(items: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    const key = item.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(item);
    }
  }
  return out;
}

/**
 * Domain-specific pre-filter mirroring Python `is_trusted_transaction(text)`.
 * Catches legitimate Nigerian bank alerts, USSD notifications, and MNO
 * airtime/data balance messages while rejecting phishing/prize-scam spoofs.
 */
export function isTrustedNigerianTransaction(text: string): WhitelistEvaluation {
  if (!text || !text.trim()) {
    return {
      isTrusted: false,
      category: 'none',
      reason: 'Empty input',
      matchedPatterns: [],
      disqualifiedByPhishingCheck: false,
    };
  }

  // Step 0: Anti-spoofing phishing disqualifier
  const phishingMatch = text.match(PHISHING_DISQUALIFIER_REGEX);
  if (phishingMatch) {
    return {
      isTrusted: false,
      category: 'disqualified',
      reason: `Phishing/scam indicator detected ("${phishingMatch[0]}"); routed to ML classifier.`,
      matchedPatterns: [phishingMatch[0]],
      disqualifiedByPhishingCheck: true,
    };
  }

  // Step 1: Nigerian Bank / Fintech + Financial Alert Trigger
  const bankHits: string[] = [];
  for (const rx of NIGERIAN_BANK_PATTERNS) {
    const m = text.match(rx);
    if (m) bankHits.push(m[0]);
  }
  const triggerHits = text.match(BANK_TRIGGER_REGEX) ?? [];
  const acctMaskHit = text.match(ACCOUNT_MASK_REGEX);

  if (bankHits.length > 0 && (triggerHits.length > 0 || acctMaskHit)) {
    const matchedPatterns = dedupe([
      ...bankHits,
      ...triggerHits.slice(0, 5),
      ...(acctMaskHit ? [acctMaskHit[0]] : []),
    ]);
    return {
      isTrusted: true,
      category: 'Nigerian Bank / Fintech Alert',
      reason: `Matched Nigerian financial institution (${bankHits.join(', ')}) with transactional trigger terms.`,
      matchedPatterns,
      disqualifiedByPhishingCheck: false,
    };
  }

  // Structured debit/credit NUBAN alert without explicit bank name in body
  const uniqueTriggers = dedupe(triggerHits);
  if (uniqueTriggers.length >= 3 && acctMaskHit) {
    return {
      isTrusted: true,
      category: 'Nigerian Banking Transaction Structure',
      reason: 'Matched structured NUBAN/masked account debit-credit alert format.',
      matchedPatterns: dedupe([...uniqueTriggers.slice(0, 5), acctMaskHit[0]]),
      disqualifiedByPhishingCheck: false,
    };
  }

  // Step 2: Nigerian Bank & Telco USSD Shortcodes
  const ussdHits = text.match(NIGERIAN_USSD_REGEX) ?? [];
  if (ussdHits.length > 0) {
    const uniqueUssd = dedupe(ussdHits);
    return {
      isTrusted: true,
      category: 'Nigerian USSD Shortcode',
      reason: `Matched whitelisted Nigerian bank/telco USSD shortcode (${uniqueUssd.join(', ')}).`,
      matchedPatterns: uniqueUssd,
      disqualifiedByPhishingCheck: false,
    };
  }

  // Step 3: Nigerian MNOs (MTN, Airtel, Glo, 9mobile) + Telecom Notification Context
  const mnoHits = text.match(MNO_OPERATOR_REGEX) ?? [];
  const mnoCtxHits = text.match(MNO_TRANSACTION_REGEX) ?? [];
  if (mnoHits.length > 0 && mnoCtxHits.length > 0) {
    const uniqueMno = dedupe(mnoHits);
    return {
      isTrusted: true,
      category: 'Nigerian MNO Notification',
      reason: `Matched Nigerian telecom operator (${uniqueMno.join(', ')}) airtime/data/subscription notice.`,
      matchedPatterns: dedupe([...uniqueMno, ...mnoCtxHits.slice(0, 4)]),
      disqualifiedByPhishingCheck: false,
    };
  }

  return {
    isTrusted: false,
    category: 'none',
    reason: 'No trusted Nigerian transactional pattern matched; delegating to ML classifier.',
    matchedPatterns: [],
    disqualifiedByPhishingCheck: false,
  };
}
