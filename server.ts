import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import { createServer as createViteServer } from 'vite';
import { benchmarkEngine } from './src/ml/benchmark.ts';
import { SMS_DATASET } from './src/ml/dataset.ts';
import type {
  AdminFeedbackEntry,
  ClassificationLogEntry,
  ClassifierId,
  DeliverableFileMeta,
  FeatureExtractorId,
  SmsLabel,
} from './src/types/ml.ts';

const DELIVERABLES_DIR = path.resolve(process.cwd(), 'python_deliverables');
const FEEDBACK_CSV_PATH = path.resolve(process.cwd(), 'feedback_dataset.csv');
const CLASSIFICATION_LOGS_PATH = path.resolve(process.cwd(), 'classification_logs.csv');
const RAW_ADMIN_EMAIL_ENV = (process.env.THESIS_ADMIN_EMAIL || '').trim();
const ADMIN_EMAIL = (RAW_ADMIN_EMAIL_ENV || 'princessolaxy@gmail.com').toLowerCase();
const ADMIN_EMAIL_DIGEST = crypto.createHash('sha256').update(ADMIN_EMAIL).digest();
const RAW_ADMIN_ENV = (process.env.THESIS_ADMIN_PASSWORD || '').trim();
const ADMIN_PASSWORD = RAW_ADMIN_ENV || '240591289';
const ADMIN_PASSWORD_DIGEST = crypto.createHash('sha256').update(ADMIN_PASSWORD).digest();
const activeAdminSessions = new Set<string>();
let pendingBulkCount = 0;

const DELIVERABLE_CATALOG: Omit<DeliverableFileMeta, 'sizeBytes'>[] = [
  {
    filename: 'sms_spam_comparative_analysis.py',
    title: 'Standalone Python Benchmark Script',
    language: 'python',
    description:
      'Complete pandas, NLTK, scikit-learn, and matplotlib pipeline running 80/20 split, all 9 models, runtime profiling, and CLI inference.',
  },
  {
    filename: 'SMS_Spam_Comparative_Analysis.ipynb',
    title: 'Jupyter Notebook (300-Level Mock Project)',
    language: 'json',
    description:
      'Structured academic notebook with dataset EDA, preprocessing trace, 3x3 comparative benchmark, Seaborn confusion matrix, and live test cell.',
  },
  {
    filename: 'nigerian_sms_whitelist.py',
    title: 'Nigerian Bank, USSD & MNO Whitelist Filter',
    language: 'python',
    description:
      'Domain-specific regex & keyword filter (is_trusted_transaction) whitelisting Nigerian banks, fintechs, USSD codes, and MNO notices with anti-phishing checks.',
  },
  {
    filename: 'streamlit_app.py',
    title: 'Streamlit Interactive Web App',
    language: 'python',
    description:
      'Multi-tab Streamlit interface with RBAC admin panel, Nigerian whitelist toggle, real-time Ham/Spam classifier, and benchmark charts.',
  },
  {
    filename: 'gradio_app.py',
    title: 'Gradio Real-Time Inference Demo',
    language: 'python',
    description:
      'Clean Gradio web UI serving the best-performing trained pipeline with class probabilities and preprocessing output.',
  },
  {
    filename: 'requirements.txt',
    title: 'Python Dependencies',
    language: 'text',
    description: 'Pinned minimum compatible versions for pandas, scikit-learn, nltk, matplotlib, streamlit, and gradio.',
  },
  {
    filename: 'README.md',
    title: 'Execution & Setup Guide',
    language: 'markdown',
    description: 'Instructions for running the Python script, Jupyter Notebook, Streamlit app, and Gradio demo locally.',
  },
  {
    filename: 'sms_spam_collection.csv',
    title: 'Curated SMS Dataset (CSV, v1/v2)',
    language: 'csv',
    description: '400-message UCI-formatted CSV export with v1 (ham/spam) and v2 (message) columns ready for pandas.',
  },
];

function buildDatasetCsv(): string {
  const header = 'v1,v2';
  const rows = benchmarkEngine.getActiveDataset().map((r) => {
    const escaped = r.v2.replace(/"/g, '""');
    return `${r.v1},"${escaped}"`;
  });
  return [header, ...rows].join('\n');
}

function escapeCsvField(value: string): string {
  const escaped = value.replace(/"/g, '""');
  return `"${escaped}"`;
}

function parseCsvLine(line: string): string[] {
  const fields: string[] = [];
  let current = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"' && line[i + 1] === '"') {
        current += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      fields.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  fields.push(current);
  return fields;
}

function readFeedbackCsv(): AdminFeedbackEntry[] {
  if (!fs.existsSync(FEEDBACK_CSV_PATH)) {
    return [];
  }
  const raw = fs.readFileSync(FEEDBACK_CSV_PATH, 'utf8').trim();
  if (!raw) return [];
  const lines = raw.split(/\r?\n/);
  if (lines.length <= 1) return [];

  const entries: AdminFeedbackEntry[] = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const cols = parseCsvLine(lines[i]);
    const labelRaw = (cols[1] || '').trim().toLowerCase();
    const v1: SmsLabel = labelRaw === 'spam' ? 'spam' : 'ham';
    const prevRaw = (cols[3] || '').trim().toLowerCase();
    const previousPrediction: SmsLabel | 'unknown' =
      prevRaw === 'spam' || prevRaw === 'ham' ? prevRaw : 'unknown';

    entries.push({
      timestamp: cols[0] || '',
      v1,
      v2: cols[2] || '',
      previousPrediction,
      adminNote: cols[4] || '',
    });
  }
  return entries;
}

function appendFeedbackCsv(entry: AdminFeedbackEntry): void {
  const header = 'timestamp,v1,v2,previous_prediction,admin_note\n';
  if (!fs.existsSync(FEEDBACK_CSV_PATH)) {
    fs.writeFileSync(FEEDBACK_CSV_PATH, header, 'utf8');
  }
  const row = [
    escapeCsvField(entry.timestamp),
    escapeCsvField(entry.v1),
    escapeCsvField(entry.v2),
    escapeCsvField(entry.previousPrediction),
    escapeCsvField(entry.adminNote),
  ].join(',');
  fs.appendFileSync(FEEDBACK_CSV_PATH, `${row}\n`, 'utf8');
}

function readClassificationLogsCsv(): ClassificationLogEntry[] {
  if (!fs.existsSync(CLASSIFICATION_LOGS_PATH)) {
    return [];
  }
  const raw = fs.readFileSync(CLASSIFICATION_LOGS_PATH, 'utf8').trim();
  if (!raw) return [];
  const lines = raw.split(/\r?\n/);
  if (lines.length <= 1) return [];

  const logs: ClassificationLogEntry[] = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const cols = parseCsvLine(lines[i]);
    const labelRaw = (cols[2] || '').trim().toLowerCase();
    const predictedLabel: SmsLabel = labelRaw === 'spam' ? 'spam' : 'ham';
    const conf = Number(cols[3]);

    logs.push({
      timestamp: cols[0] || '',
      message: cols[1] || '',
      predictedLabel,
      confidence: Number.isFinite(conf) ? conf : 0.5,
      featureExtractor: cols[4] || '',
      classifier: cols[5] || '',
      pipelineId: cols[6] || '',
    });
  }
  return logs;
}

function appendClassificationLogCsv(entry: ClassificationLogEntry): void {
  const header = 'timestamp,message,predicted_label,confidence,feature_extractor,classifier,pipeline_id\n';
  if (!fs.existsSync(CLASSIFICATION_LOGS_PATH)) {
    fs.writeFileSync(CLASSIFICATION_LOGS_PATH, header, 'utf8');
  }
  const row = [
    escapeCsvField(entry.timestamp),
    escapeCsvField(entry.message),
    escapeCsvField(entry.predictedLabel),
    escapeCsvField(entry.confidence.toFixed(4)),
    escapeCsvField(entry.featureExtractor),
    escapeCsvField(entry.classifier),
    escapeCsvField(entry.pipelineId),
  ].join(',');
  fs.appendFileSync(CLASSIFICATION_LOGS_PATH, `${row}\n`, 'utf8');
}

function extractAdminToken(req: express.Request): string | null {
  const headerToken = req.header('x-admin-token');
  if (headerToken && activeAdminSessions.has(headerToken)) {
    return headerToken;
  }
  const cookieHeader = req.header('cookie') || '';
  for (const part of cookieHeader.split(';')) {
    const [k, v] = part.trim().split('=');
    if (k === 'sms_admin_session' && v && activeAdminSessions.has(v)) {
      return v;
    }
  }
  return null;
}

function requireAdmin(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const token = extractAdminToken(req);
  if (!token) {
    res.status(401).json({ error: 'Administrator authentication required.' });
    return;
  }
  next();
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  // 1. Get latest benchmark summary
  app.get('/api/benchmark', (_req, res) => {
    res.json(benchmarkEngine.getSummary());
  });

  // 2. Re-run 80/20 (or custom) stratified split & 9-pipeline benchmark
  app.post('/api/benchmark', (req, res) => {
    const rawSeed = Number(req.body?.seed ?? 42);
    const rawRatio = Number(req.body?.testRatio ?? 0.2);
    const seed = Number.isFinite(rawSeed) ? Math.floor(rawSeed) : 42;
    const testRatio = Number.isFinite(rawRatio) ? rawRatio : 0.2;
    const summary = benchmarkEngine.runBenchmark(seed, testRatio);
    res.json(summary);
  });

  // 3. Real-time SMS classification (supports user-chosen feature extractor & classifier)
  app.post('/api/classify', (req, res) => {
    const message = typeof req.body?.message === 'string' ? req.body.message.trim() : '';
    if (!message) {
      res.status(400).json({ error: 'Please provide a non-empty SMS message to classify.' });
      return;
    }

    const validExtractors = new Set<FeatureExtractorId>(['bow', 'tfidf', 'ngrams']);
    const validClassifiers = new Set<ClassifierId>(['mnb', 'svc', 'logreg']);
    const featureExtractorId = validExtractors.has(req.body?.featureExtractorId)
      ? (req.body.featureExtractorId as FeatureExtractorId)
      : undefined;
    const classifierId = validClassifiers.has(req.body?.classifierId)
      ? (req.body.classifierId as ClassifierId)
      : undefined;
    const skipLog = Boolean(req.body?.skipLog);
    const useNigerianWhitelist =
      req.body?.useNigerianWhitelist === undefined
        ? true
        : Boolean(req.body.useNigerianWhitelist);

    const result = benchmarkEngine.classify(
      message,
      featureExtractorId,
      classifierId,
      useNigerianWhitelist
    );

    if (!skipLog) {
      appendClassificationLogCsv({
        timestamp: new Date().toISOString(),
        message,
        predictedLabel: result.finalPrediction,
        confidence: result.finalConfidence,
        featureExtractor:
          result.decisionSource === 'whitelist_rule'
            ? `Whitelist Guard (${result.whitelistEvaluation.category})`
            : result.selectedModel.featureExtractorName,
        classifier:
          result.decisionSource === 'whitelist_rule'
            ? 'Nigerian Regex Rule Filter'
            : result.selectedModel.classifierName,
        pipelineId:
          result.decisionSource === 'whitelist_rule'
            ? `whitelist_${result.selectedModel.pipelineId}`
            : result.selectedModel.pipelineId,
      });
    }

    res.json(result);
  });

  // 4. Dataset Explorer endpoint (reflects active corpus + feedback updates)
  app.get('/api/dataset', (req, res) => {
    const labelFilter = typeof req.query.label === 'string' ? req.query.label : 'all';
    const search = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
    const activeRecords = benchmarkEngine.getActiveDataset();

    let filtered = activeRecords;
    if (labelFilter === 'ham' || labelFilter === 'spam') {
      filtered = filtered.filter((r) => r.v1 === labelFilter);
    }
    if (search) {
      filtered = filtered.filter((r) => r.v2.toLowerCase().includes(search));
    }

    const hamCount = activeRecords.filter((r) => r.v1 === 'ham').length;
    const spamCount = activeRecords.length - hamCount;
    const avgHamLen = Math.round(
      activeRecords.filter((r) => r.v1 === 'ham').reduce((acc, r) => acc + r.v2.length, 0) /
        Math.max(hamCount, 1)
    );
    const avgSpamLen = Math.round(
      activeRecords.filter((r) => r.v1 === 'spam').reduce((acc, r) => acc + r.v2.length, 0) /
        Math.max(spamCount, 1)
    );

    res.json({
      total: activeRecords.length,
      hamCount,
      spamCount,
      avgHamLen,
      avgSpamLen,
      filteredCount: filtered.length,
      records: filtered,
    });
  });

  // 4b. Admin Authentication & Feedback Training Endpoints
  app.get('/api/admin/status', (req, res) => {
    const authenticated = extractAdminToken(req) !== null;
    const entries = readFeedbackCsv();
    const logs = readClassificationLogsCsv();
    res.json({
      authenticated,
      adminEmail: authenticated ? ADMIN_EMAIL : null,
      feedbackCount: entries.length,
      pendingBulkCount,
      classificationLogCount: logs.length,
    });
  });

  app.post('/api/admin/login', (req, res) => {
    const candidateEmail =
      typeof req.body?.email === 'string' ? req.body.email.trim().toLowerCase() : '';
    const candidatePassword =
      typeof req.body?.password === 'string' ? req.body.password : '';

    const emailDigest = crypto.createHash('sha256').update(candidateEmail).digest();
    const passwordDigest = crypto.createHash('sha256').update(candidatePassword).digest();
    const isEmailValid = crypto.timingSafeEqual(emailDigest, ADMIN_EMAIL_DIGEST);
    const isPasswordValid = crypto.timingSafeEqual(passwordDigest, ADMIN_PASSWORD_DIGEST);

    if (!isEmailValid || !isPasswordValid) {
      res.status(401).json({ error: 'Invalid administrator email or password.' });
      return;
    }

    const token = crypto.randomBytes(24).toString('hex');
    activeAdminSessions.add(token);
    res.setHeader(
      'Set-Cookie',
      `sms_admin_session=${token}; HttpOnly; SameSite=Lax; Path=/; Max-Age=86400`
    );
    const entries = readFeedbackCsv();
    const logs = readClassificationLogsCsv();
    res.json({
      authenticated: true,
      adminEmail: ADMIN_EMAIL,
      token,
      feedbackCount: entries.length,
      pendingBulkCount,
      classificationLogCount: logs.length,
    });
  });

  app.post('/api/admin/logout', (req, res) => {
    const token = extractAdminToken(req);
    if (token) {
      activeAdminSessions.delete(token);
    }
    res.setHeader(
      'Set-Cookie',
      'sms_admin_session=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0'
    );
    res.json({ authenticated: false });
  });

  app.get('/api/admin/logs', requireAdmin, (_req, res) => {
    const logs = readClassificationLogsCsv();
    res.json({
      logs: [...logs].reverse().slice(0, 100),
      totalLogs: logs.length,
    });
  });

  app.get('/api/admin/feedback', requireAdmin, (_req, res) => {
    const entries = readFeedbackCsv();
    res.json({
      entries: [...entries].reverse(),
      feedbackCount: entries.length,
      pendingBulkCount,
    });
  });

  app.get('/api/admin/feedback/download', requireAdmin, (_req, res) => {
    const content = fs.existsSync(FEEDBACK_CSV_PATH)
      ? fs.readFileSync(FEEDBACK_CSV_PATH, 'utf8')
      : 'timestamp,v1,v2,previous_prediction,admin_note\n';
    res.setHeader('Content-Disposition', 'attachment; filename="feedback_dataset.csv"');
    res.setHeader('Content-Type', 'text/csv;charset=utf-8');
    res.send(content);
  });

  app.post('/api/admin/feedback', requireAdmin, (req, res) => {
    const message = typeof req.body?.message === 'string' ? req.body.message.trim() : '';
    const correctedLabel = req.body?.correctedLabel === 'spam' ? 'spam' : 'ham';
    const adminNote = typeof req.body?.adminNote === 'string' ? req.body.adminNote.trim() : '';
    const retrainImmediately = Boolean(req.body?.retrainImmediately);

    if (!message) {
      res.status(400).json({ error: 'Please provide the misclassified SMS message.' });
      return;
    }

    const currentClassification = benchmarkEngine.classify(message);
    const entry: AdminFeedbackEntry = {
      timestamp: new Date().toISOString(),
      v1: correctedLabel,
      v2: message,
      previousPrediction: currentClassification.bestModel.prediction,
      adminNote,
    };

    appendFeedbackCsv(entry);

    const allFeedback = readFeedbackCsv();
    let updatedBenchmark;
    if (retrainImmediately) {
      updatedBenchmark = benchmarkEngine.retrainWithFeedback(allFeedback);
      pendingBulkCount = 0;
    } else {
      pendingBulkCount += 1;
    }

    res.json({
      entry,
      retrained: retrainImmediately,
      benchmark: updatedBenchmark,
      feedbackCount: allFeedback.length,
      pendingBulkCount,
    });
  });

  app.post('/api/admin/retrain', requireAdmin, (_req, res) => {
    const allFeedback = readFeedbackCsv();
    const updatedBenchmark = benchmarkEngine.retrainWithFeedback(allFeedback);
    pendingBulkCount = 0;
    res.json({
      benchmark: updatedBenchmark,
      feedbackCount: allFeedback.length,
      pendingBulkCount,
    });
  });

  // 5. List Python & CSV deliverables
  app.get('/api/deliverables', (_req, res) => {
    const csvContent = buildDatasetCsv();
    const list: DeliverableFileMeta[] = DELIVERABLE_CATALOG.map((item) => {
      if (item.filename === 'sms_spam_collection.csv') {
        return { ...item, sizeBytes: Buffer.byteLength(csvContent, 'utf8') };
      }
      const filePath = path.join(DELIVERABLES_DIR, item.filename);
      let sizeBytes = 0;
      try {
        sizeBytes = fs.statSync(filePath).size;
      } catch {
        sizeBytes = 0;
      }
      return { ...item, sizeBytes };
    });
    res.json({ files: list });
  });

  // 6. Fetch or download individual deliverable file
  app.get('/api/deliverables/:filename', (req, res) => {
    const filename = path.basename(req.params.filename);
    const meta = DELIVERABLE_CATALOG.find((item) => item.filename === filename);
    if (!meta) {
      res.status(404).json({ error: 'Deliverable file not found.' });
      return;
    }

    const download = req.query.download === '1';
    let content = '';
    if (filename === 'sms_spam_collection.csv') {
      content = buildDatasetCsv();
    } else {
      const filePath = path.join(DELIVERABLES_DIR, filename);
      if (!fs.existsSync(filePath)) {
        res.status(404).json({ error: 'File missing on disk.' });
        return;
      }
      content = fs.readFileSync(filePath, 'utf8');
    }

    if (download) {
      res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.send(content);
      return;
    }

    res.json({ meta, content });
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const PORT = 3000;
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`SMS Spam Feature Extraction Lab running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
