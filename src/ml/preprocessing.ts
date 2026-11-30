import type { PreprocessingTrace } from '../types/ml.ts';

// Standard NLTK English stop-word corpus (curated complete set)
export const ENGLISH_STOPWORDS = new Set<string>([
  'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've",
  "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
  'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them',
  'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll",
  'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
  'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or',
  'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
  'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
  'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once',
  'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more',
  'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
  'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've",
  'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
  'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
  "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn',
  "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't",
  'won', "won't", 'wouldn', "wouldn't"
]);

// Irregular English lemmatization dictionary aligned with WordNet Lemmatizer
const IRREGULAR_LEMMAS: Record<string, string> = {
  won: 'win',
  winning: 'win',
  wins: 'win',
  sent: 'send',
  sending: 'send',
  sends: 'send',
  paid: 'pay',
  paying: 'pay',
  pays: 'pay',
  bought: 'buy',
  buying: 'buy',
  buys: 'buy',
  got: 'get',
  gotten: 'get',
  getting: 'get',
  gets: 'get',
  made: 'make',
  making: 'make',
  makes: 'make',
  said: 'say',
  saying: 'say',
  says: 'say',
  told: 'tell',
  telling: 'tell',
  tells: 'tell',
  found: 'find',
  finding: 'find',
  finds: 'find',
  went: 'go',
  going: 'go',
  goes: 'go',
  gone: 'go',
  came: 'come',
  coming: 'come',
  comes: 'come',
  took: 'take',
  taken: 'take',
  taking: 'take',
  takes: 'take',
  saw: 'see',
  seen: 'see',
  seeing: 'see',
  sees: 'see',
  knew: 'know',
  known: 'know',
  knowing: 'know',
  knows: 'know',
  left: 'leave',
  leaving: 'leave',
  leaves: 'leave',
  kept: 'keep',
  keeping: 'keep',
  keeps: 'keep',
  held: 'hold',
  holding: 'hold',
  holds: 'hold',
  ran: 'run',
  running: 'run',
  runs: 'run',
  messages: 'message',
  messaging: 'message',
  messaged: 'message',
  texts: 'text',
  texting: 'text',
  texted: 'text',
  prizes: 'prize',
  rewards: 'reward',
  rewarded: 'reward',
  claims: 'claim',
  claimed: 'claim',
  claiming: 'claim',
  calls: 'call',
  called: 'call',
  calling: 'call',
  rings: 'ring',
  ringtones: 'ringtone',
  minutes: 'minute',
  mins: 'min',
  accounts: 'account',
  suspended: 'suspend',
  verifying: 'verify',
  verified: 'verify',
  verifies: 'verify',
  clicking: 'click',
  clicked: 'click',
  clicks: 'click',
  offers: 'offer',
  offered: 'offer',
  offering: 'offer',
  winners: 'winner',
  selected: 'select',
  selecting: 'select',
  charges: 'charge',
  charged: 'charge',
  charging: 'charge',
  deliveries: 'delivery',
  delivered: 'deliver',
  delivering: 'deliver',
  packages: 'package',
  updates: 'update',
  updated: 'update',
  updating: 'update',
  waiting: 'wait',
  waited: 'wait',
  waits: 'wait',
  meeting: 'meet',
  meetings: 'meeting',
  meets: 'meet',
  classes: 'class',
  studies: 'study',
  studying: 'study',
  studied: 'study',
  friends: 'friend',
  numbers: 'number',
  services: 'service',
  customers: 'customer',
  vouchers: 'voucher',
  tickets: 'ticket',
  loans: 'loan',
  approved: 'approve',
  approving: 'approve',
  expires: 'expire',
  expired: 'expire',
  expiring: 'expire',
  confirmed: 'confirm',
  confirming: 'confirm',
  replies: 'reply',
  replied: 'reply',
  replying: 'reply',
  stopped: 'stop',
  stopping: 'stop',
  stops: 'stop',
  entries: 'entry',
  chances: 'chance',
  dollars: 'dollar',
  pounds: 'pound',
  credits: 'credit',
  credited: 'credit',
  debited: 'debit',
  blocked: 'block',
  blocking: 'block',
  locked: 'lock',
  locking: 'lock',
  urgently: 'urgent',
  immediately: 'immediate',
  guarantee: 'guarantee',
  guaranteed: 'guarantee',
  congratulations: 'congratulation',
  applying: 'apply',
  applied: 'apply',
  applies: 'apply',
};

const DO_NOT_STRIP_S = new Set([
  'sms', 'this', 'his', 'is', 'was', 'as', 'us', 'yes', 'bus', 'plus', 'status',
  'bonus', 'access', 'address', 'pass', 'class', 'miss', 'loss', 'express',
  'process', 'success', 'christmas', 'campus', 'thanks', 'news', 'less', 'free',
]);

export function lemmatizeToken(token: string): string {
  if (token.length <= 2) return token;
  if (IRREGULAR_LEMMAS[token]) return IRREGULAR_LEMMAS[token];

  // Morphological rules approximating WordNet verb/noun lemmatization
  if (token.endsWith('ies') && token.length > 4) {
    return token.slice(0, -3) + 'y';
  }
  if (token.endsWith('ied') && token.length > 4) {
    return token.slice(0, -3) + 'y';
  }
  if (token.endsWith('ing') && token.length > 5) {
    const stem = token.slice(0, -3);
    if (stem.length >= 3 && stem[stem.length - 1] === stem[stem.length - 2]) {
      return stem.slice(0, -1);
    }
    return stem;
  }
  if (token.endsWith('ed') && token.length > 4) {
    const stem = token.slice(0, -2);
    if (stem.length >= 3 && stem[stem.length - 1] === stem[stem.length - 2]) {
      return stem.slice(0, -1);
    }
    return stem;
  }
  if (token.endsWith('es') && token.length > 4 && /(?:sh|ch|x|z|s)es$/.test(token)) {
    return token.slice(0, -2);
  }
  if (token.endsWith('s') && !token.endsWith('ss') && !DO_NOT_STRIP_S.has(token) && token.length > 3) {
    return token.slice(0, -1);
  }

  return token;
}

/**
 * Full preprocessing pipeline:
 * 1. Convert text to lowercase
 * 2. Remove punctuation and numbers (retaining alphabetic spaces)
 * 3. Tokenize on whitespace
 * 4. Strip English stop words
 * 5. Apply lemmatization
 */
export function preprocessText(text: string): PreprocessingTrace {
  const lowercased = text.toLowerCase();
  const punctuationAndNumbersRemoved = lowercased
    .replace(/[^a-z\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  const tokens = punctuationAndNumbersRemoved.length > 0
    ? punctuationAndNumbersRemoved.split(' ')
    : [];

  const stopwordsRemoved = tokens.filter(
    (tok) => tok.length > 1 && !ENGLISH_STOPWORDS.has(tok)
  );

  const lemmatizedTokens = stopwordsRemoved.map(lemmatizeToken);
  const cleanedText = lemmatizedTokens.join(' ');

  return {
    original: text,
    lowercased,
    punctuationAndNumbersRemoved,
    tokens,
    stopwordsRemoved,
    lemmatizedTokens,
    cleanedText,
  };
}
