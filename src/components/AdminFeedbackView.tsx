import React, { useEffect, useState } from 'react';
import {
  Download,
  LogOut,
  RefreshCw,
  Save,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import type {
  AdminFeedbackEntry,
  AdminFeedbackSubmitResponse,
  AdminStatusResponse,
  BenchmarkSummary,
  ClassificationLogEntry,
  ClassificationResponse,
  SmsLabel,
} from '../types/ml.ts';

interface AdminFeedbackViewProps {
  adminEmail: string | null;
  adminToken: string | null;
  benchmark: BenchmarkSummary | null;
  onBenchmarkUpdated: (updated: BenchmarkSummary) => void;
  onLogout: () => Promise<void> | void;
}

const SERVICE_ALERT_REGEX =
  /\b(?:otp|token|pin|alert|acct|account|nuban|balance|bal|gtbank|access|zenith|first\s*bank|uba|opay|palmpay|kuda|moniepoint|mtn|airtel|glo|9mobile|delivery|parcel|shipment|courier)\b/i;

const FALSE_POSITIVE_PRESETS: Array<{ label: string; text: string; suggested: SmsLabel }> = [
  {
    label: 'Bank OTP Alert',
    text: 'GTBank OTP: Your one-time password for NGN25,000 transfer on Acct 012***8901 is 483920. Valid for 5 mins. Do not share.',
    suggested: 'ham',
  },
  {
    label: 'Delivery Notification',
    text: 'Courier Update: Your package #NG-88412 is out for delivery today between 12:00 and 15:00. Call dispatcher on arrival.',
    suggested: 'ham',
  },
  {
    label: 'Data Balance Notice',
    text: 'Dear customer, your Airtel 15GB monthly data plan balance is 2.80GB valid until 2026-12-01. Dial *323# to check.',
    suggested: 'ham',
  },
  {
    label: 'Missed Phishing Variant',
    text: 'Notice: Verify your parcel tax clearance of 1.99 GBP today via fast-track-post.info to avoid return.',
    suggested: 'spam',
  },
];

export const AdminFeedbackView: React.FC<AdminFeedbackViewProps> = ({
  adminEmail,
  adminToken,
  benchmark,
  onBenchmarkUpdated,
  onLogout,
}) => {
  const [feedbackEntries, setFeedbackEntries] = useState<AdminFeedbackEntry[]>([]);
  const [classificationLogs, setClassificationLogs] = useState<ClassificationLogEntry[]>([]);
  const [logFilter, setLogFilter] = useState<'all' | 'spam' | 'alerts' | 'lowconf'>('all');
  const [feedbackCount, setFeedbackCount] = useState<number>(0);
  const [pendingBulkCount, setPendingBulkCount] = useState<number>(0);
  const [classificationLogCount, setClassificationLogCount] = useState<number>(0);

  const [messageInput, setMessageInput] = useState<string>(FALSE_POSITIVE_PRESETS[0].text);
  const [correctedLabel, setCorrectedLabel] = useState<SmsLabel>('ham');
  const [adminNote, setAdminNote] = useState<string>(
    'False positive on legitimate bank OTP / service alert'
  );
  const [retrainImmediately, setRetrainImmediately] = useState<boolean>(true);

  const [currentPreview, setCurrentPreview] = useState<ClassificationResponse | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isRetraining, setIsRetraining] = useState<boolean>(false);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const buildAuthHeaders = (): Record<string, string> => {
    return adminToken ? { 'x-admin-token': adminToken } : {};
  };

  const fetchAdminData = async () => {
    const headers = buildAuthHeaders();
    const [statusRes, fbRes, logRes] = await Promise.all([
      fetch('/api/admin/status', { headers }),
      fetch('/api/admin/feedback', { headers }),
      fetch('/api/admin/logs', { headers }),
    ]);

    if (statusRes.status === 401 || fbRes.status === 401 || logRes.status === 401) {
      await onLogout();
      return;
    }

    if (statusRes.ok) {
      const st: AdminStatusResponse = await statusRes.json();
      setFeedbackCount(st.feedbackCount);
      setPendingBulkCount(st.pendingBulkCount);
      setClassificationLogCount(st.classificationLogCount);
    }

    if (fbRes.ok) {
      const data: {
        entries: AdminFeedbackEntry[];
        feedbackCount: number;
        pendingBulkCount: number;
      } = await fbRes.json();
      setFeedbackEntries(data.entries);
      setFeedbackCount(data.feedbackCount);
      setPendingBulkCount(data.pendingBulkCount);
    }

    if (logRes.ok) {
      const logData: { logs: ClassificationLogEntry[]; totalLogs: number } =
        await logRes.json();
      setClassificationLogs(logData.logs);
      setClassificationLogCount(logData.totalLogs);
    }
  };

  useEffect(() => {
    fetchAdminData();
  }, [adminToken]);

  // Live preview of current raw ML model prediction (skipLog=true and whitelist bypassed so admin inspects ML behavior)
  useEffect(() => {
    if (!messageInput.trim()) {
      setCurrentPreview(null);
      return;
    }
    const timer = setTimeout(() => {
      fetch('/api/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: messageInput.trim(),
          useNigerianWhitelist: false,
          skipLog: true,
        }),
      })
        .then((res) => (res.ok ? res.json() : null))
        .then((data: ClassificationResponse | null) => {
          if (data) setCurrentPreview(data);
        })
        .catch(() => {});
    }, 180);

    return () => clearTimeout(timer);
  }, [messageInput, benchmark?.executedAt]);

  const handleSubmitFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!messageInput.trim()) {
      setActionError('Enter the misclassified SMS text before submitting.');
      return;
    }
    setIsSubmitting(true);
    setActionError(null);
    setActionMessage(null);

    try {
      const res = await fetch('/api/admin/feedback', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...buildAuthHeaders(),
        },
        body: JSON.stringify({
          message: messageInput.trim(),
          correctedLabel,
          adminNote: adminNote.trim(),
          retrainImmediately,
        }),
      });
      if (res.status === 401) {
        await onLogout();
        return;
      }
      const data: AdminFeedbackSubmitResponse & { error?: string } = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to save feedback.');
      }

      setFeedbackCount(data.feedbackCount);
      setPendingBulkCount(data.pendingBulkCount);
      if (data.benchmark) {
        onBenchmarkUpdated(data.benchmark);
      }
      await fetchAdminData();
      setActionMessage(
        data.retrained
          ? `Corrected sample appended to feedback_dataset.csv and all 9 pipelines retrained (${data.benchmark?.totalSamples ?? 0} total records).`
          : 'Corrected sample securely appended to feedback_dataset.csv and queued for bulk retraining.'
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Unable to submit correction.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleBulkRetrain = async () => {
    setIsRetraining(true);
    setActionError(null);
    setActionMessage(null);
    try {
      const res = await fetch('/api/admin/retrain', {
        method: 'POST',
        headers: buildAuthHeaders(),
      });
      if (res.status === 401) {
        await onLogout();
        return;
      }
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Bulk retrain failed.');
      }
      onBenchmarkUpdated(data.benchmark);
      setFeedbackCount(data.feedbackCount);
      setPendingBulkCount(data.pendingBulkCount);
      setActionMessage(
        `Bulk retrain complete on ${data.benchmark.totalSamples} total samples. Active best pipeline: ${data.benchmark.bestPipelineName}.`
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Bulk retrain error.');
    } finally {
      setIsRetraining(false);
    }
  };

  const previewIsSpam = currentPreview?.bestModel.prediction === 'spam';
  const filteredLogs = classificationLogs.filter((log) => {
    if (logFilter === 'spam') return log.predictedLabel === 'spam';
    if (logFilter === 'alerts') return SERVICE_ALERT_REGEX.test(log.message);
    if (logFilter === 'lowconf') return log.confidence < 0.85;
    return true;
  });

  return (
    <div className="space-y-8">
      {/* Restricted Admin Dashboard Header & Corpus Telemetry */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <div className="text-xs font-medium text-emerald-700">
              Authenticated Administrator · {adminEmail ?? 'princessolaxy@gmail.com'}
            </div>
            <h2 className="text-xl font-bold text-[#0F294A] mt-0.5">
              Model Training &amp; False Positive Management
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <a
              href="/api/admin/feedback/download"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export feedback_dataset.csv</span>
            </a>
            <button
              type="button"
              onClick={() => onLogout()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-[#0F294A] hover:bg-[#163864] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Logout</span>
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div>
            <div className="text-xs text-slate-500">Active Training Corpus</div>
            <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
              {benchmark?.totalSamples ?? 400}
              <span className="text-xs font-normal text-slate-500 ml-1.5">SMS</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Public Inference Logs</div>
            <div className="text-2xl font-mono font-semibold text-slate-900 tabular-nums mt-1">
              {classificationLogCount}
              <span className="text-xs font-normal text-slate-500 ml-1.5">events</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Verified Corrections</div>
            <div className="text-2xl font-mono font-semibold text-[#0F294A] tabular-nums mt-1">
              {feedbackCount}
              <span className="text-xs font-normal text-slate-500 ml-1.5">rows</span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Pending Bulk Update</div>
            <div className="text-2xl font-mono font-semibold text-amber-700 tabular-nums mt-1">
              {pendingBulkCount}
              <span className="text-xs font-normal text-slate-500 ml-1.5">queued</span>
            </div>
          </div>
        </div>
      </section>

      {/* Misclassified Service Alert Review Log */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              1. Review Log of Misclassified Service Alerts
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Inspect public inference logs for false positives on bank OTPs, transaction alerts, and delivery notifications before loading them for re-labeling.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(
              [
                ['all', 'All Logs'],
                ['alerts', 'Service Alerts (OTP / Delivery)'],
                ['spam', 'Predicted Spam'],
                ['lowconf', 'Low Confidence (< 85%)'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setLogFilter(val)}
                className={`px-3 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  logFilter === val
                    ? 'bg-[#0F294A] text-white'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="border border-slate-200 rounded-md overflow-hidden">
          <div className="max-h-[300px] overflow-y-auto overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <tr>
                  <th className="py-2.5 px-4">Timestamp</th>
                  <th className="py-2.5 px-4">Pipeline</th>
                  <th className="py-2.5 px-4">Prediction</th>
                  <th className="py-2.5 px-4 text-right">Confidence</th>
                  <th className="py-2.5 px-4">SMS Message</th>
                  <th className="py-2.5 px-4 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {filteredLogs.slice(0, 35).map((log, idx) => (
                  <tr key={`${log.timestamp}-${idx}`} className="hover:bg-slate-50/80">
                    <td className="py-2.5 px-4 font-mono text-slate-500 whitespace-nowrap tabular-nums">
                      {log.timestamp.replace('T', ' ').slice(0, 19)}
                    </td>
                    <td className="py-2.5 px-4 text-slate-600 whitespace-nowrap">
                      {log.featureExtractor} · {log.classifier}
                    </td>
                    <td className="py-2.5 px-4 font-mono font-semibold whitespace-nowrap">
                      <span
                        className={
                          log.predictedLabel === 'spam'
                            ? 'text-rose-700'
                            : 'text-emerald-700'
                        }
                      >
                        {log.predictedLabel.toUpperCase()}
                      </span>
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono text-slate-700 tabular-nums whitespace-nowrap">
                      {(log.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-4 text-slate-800 max-w-md truncate">
                      {log.message}
                    </td>
                    <td className="py-2.5 px-4 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => {
                          setMessageInput(log.message);
                          setCorrectedLabel(log.predictedLabel === 'spam' ? 'ham' : 'spam');
                          setAdminNote(
                            `Reviewed from service alert log (was ${log.predictedLabel.toUpperCase()})`
                          );
                        }}
                        className="px-2.5 py-1 text-xs font-medium text-[#0F294A] bg-slate-100 hover:bg-slate-200 rounded transition-colors cursor-pointer"
                      >
                        Load to Re-label
                      </button>
                    </td>
                  </tr>
                ))}
                {filteredLogs.length === 0 && (
                  <tr>
                    <td colSpan={6} className="py-8 text-center text-sm text-slate-500">
                      No matching public inference logs yet. Test messages on the SMS Spam Detector tab to inspect them here.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Secure Re-labeling Form + Raw ML Model Preview */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              2. Re-Label Data &amp; Append to Training Set
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Assign verified ground-truth labels and append them exclusively behind administrator authentication so public users cannot poison the training corpus.
            </p>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-medium text-slate-500">
              Service Alert Edge-Case Presets
            </div>
            <div className="flex flex-wrap gap-2">
              {FALSE_POSITIVE_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => {
                    setMessageInput(preset.text);
                    setCorrectedLabel(preset.suggested);
                  }}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    messageInput === preset.text
                      ? 'bg-[#0F294A] text-white border-[#0F294A]'
                      : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <form onSubmit={handleSubmitFeedback} className="space-y-4">
            <div className="space-y-1.5">
              <label
                htmlFor="admin-sms-textarea"
                className="block text-xs font-medium text-slate-700"
              >
                Misclassified SMS Text
              </label>
              <textarea
                id="admin-sms-textarea"
                rows={3}
                value={messageInput}
                onChange={(e) => setMessageInput(e.target.value)}
                placeholder="Paste misclassified bank OTP, delivery notice, or spam SMS..."
                className="w-full rounded-md border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-[#0F294A] focus:outline-none focus:ring-2 focus:ring-[#0F294A]/15"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="space-y-1.5">
                <span className="block text-xs font-medium text-slate-700">
                  Verified Ground-Truth Label
                </span>
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                  {(['ham', 'spam'] as const).map((lbl) => (
                    <button
                      key={lbl}
                      type="button"
                      onClick={() => setCorrectedLabel(lbl)}
                      className={`flex-1 py-1.5 text-xs font-mono font-semibold rounded transition-colors cursor-pointer ${
                        correctedLabel === lbl
                          ? lbl === 'ham'
                            ? 'bg-emerald-700 text-white'
                            : 'bg-rose-700 text-white'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {lbl.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <span className="block text-xs font-medium text-slate-700">
                  Training Update Mode
                </span>
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                  <button
                    type="button"
                    onClick={() => setRetrainImmediately(true)}
                    className={`flex-1 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      retrainImmediately
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Retrain Immediately
                  </button>
                  <button
                    type="button"
                    onClick={() => setRetrainImmediately(false)}
                    className={`flex-1 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                      !retrainImmediately
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Append Only
                  </button>
                </div>
              </div>
            </div>

            <div className="space-y-1.5">
              <label
                htmlFor="admin-note-input"
                className="block text-xs font-medium text-slate-700"
              >
                Admin Review Note (Optional)
              </label>
              <input
                id="admin-note-input"
                type="text"
                value={adminNote}
                onChange={(e) => setAdminNote(e.target.value)}
                placeholder="Reason for re-labeling..."
                className="w-full h-9 rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-900 focus:border-[#0F294A] focus:outline-none"
              />
            </div>

            {actionError && (
              <div
                role="alert"
                className="p-3 text-xs font-medium text-rose-800 bg-rose-50 border border-rose-200 rounded-md"
              >
                {actionError}
              </div>
            )}

            {actionMessage && (
              <div className="p-3 text-xs font-medium text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-md">
                {actionMessage}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <button
                type="button"
                onClick={handleBulkRetrain}
                disabled={isRetraining}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 disabled:opacity-60 rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${isRetraining ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                <span>{isRetraining ? 'Retraining...' : 'Bulk Retrain from CSV'}</span>
              </button>

              <button
                type="submit"
                disabled={isSubmitting}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-[#0F294A] hover:bg-[#163864] disabled:opacity-60 rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0"
              >
                <Save className="w-3.5 h-3.5" aria-hidden="true" />
                <span>
                  {isSubmitting
                    ? 'Saving...'
                    : retrainImmediately
                    ? 'Append Sample & Retrain Models'
                    : 'Append Corrected Sample to Training Set'}
                </span>
              </button>
            </div>
          </form>
        </section>

        {/* Raw ML Model Prediction Preview (without whitelist mask) */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="border-b border-slate-100 pb-3">
            <h3 className="text-base font-semibold text-slate-900">
              Raw ML Model Inspection
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Direct ML prediction (whitelist bypassed) to confirm whether training corpus retraining is needed
            </p>
          </div>

          {currentPreview ? (
            <div className="space-y-4">
              <div
                className={`p-4 rounded-md border flex items-center justify-between gap-3 ${
                  previewIsSpam
                    ? 'bg-rose-50/70 border-rose-200'
                    : 'bg-emerald-50/70 border-emerald-200'
                }`}
              >
                <div className="flex items-center gap-2.5">
                  {previewIsSpam ? (
                    <ShieldAlert className="w-5 h-5 text-rose-700" aria-hidden="true" />
                  ) : (
                    <ShieldCheck className="w-5 h-5 text-emerald-700" aria-hidden="true" />
                  )}
                  <div>
                    <div className="text-xs text-slate-600">
                      Raw Best Model ({currentPreview.bestModel.classifierName})
                    </div>
                    <div
                      className={`text-lg font-mono font-bold ${
                        previewIsSpam ? 'text-rose-800' : 'text-emerald-800'
                      }`}
                    >
                      {previewIsSpam ? 'SPAM' : 'HAM'}
                    </div>
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs text-slate-500">Spam Prob.</div>
                  <div className="text-lg font-mono font-semibold text-slate-900 tabular-nums">
                    {(currentPreview.bestModel.spamProbability * 100).toFixed(2)}%
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-xs font-medium text-slate-500">
                  Preprocessed Tokens
                </div>
                <div className="p-3 rounded-md bg-slate-50 border border-slate-200 text-xs font-mono text-slate-800 break-words">
                  {currentPreview.preprocessing.cleanedText || '(empty)'}
                </div>
              </div>

              <div className="text-xs text-slate-600">
                Label alignment:{' '}
                <span className="font-mono font-semibold text-slate-900">
                  {currentPreview.bestModel.prediction === correctedLabel
                    ? 'Aligned with selected ground-truth label'
                    : `Model predicts ${currentPreview.bestModel.prediction.toUpperCase()} instead of ${correctedLabel.toUpperCase()}`}
                </span>
              </div>
            </div>
          ) : (
            <div className="py-10 text-center text-xs text-slate-500">
              Enter an SMS message to inspect the raw ML prediction.
            </div>
          )}
        </section>
      </div>

      {/* Persistent feedback_dataset.csv Audit Log */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-900">
              3. Appended Training Corrections (<span className="font-mono">feedback_dataset.csv</span>)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Verified administrator samples merged into the training corpus during incremental or bulk retraining
            </p>
          </div>
          <span className="text-xs font-mono text-slate-500 tabular-nums">
            {feedbackEntries.length} logged corrections
          </span>
        </div>

        <div className="border border-slate-200 rounded-md overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <tr>
                  <th className="py-2.5 px-4">Timestamp</th>
                  <th className="py-2.5 px-4">Previous</th>
                  <th className="py-2.5 px-4">Corrected (v1)</th>
                  <th className="py-2.5 px-4">Message (v2)</th>
                  <th className="py-2.5 px-4">Admin Note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {feedbackEntries.length > 0 ? (
                  feedbackEntries.map((entry, idx) => (
                    <tr key={`${entry.timestamp}-${idx}`} className="hover:bg-slate-50/80">
                      <td className="py-2.5 px-4 font-mono text-slate-500 whitespace-nowrap tabular-nums">
                        {entry.timestamp.replace('T', ' ').slice(0, 19)}
                      </td>
                      <td className="py-2.5 px-4 font-mono text-slate-600 whitespace-nowrap">
                        {entry.previousPrediction.toUpperCase()}
                      </td>
                      <td className="py-2.5 px-4 font-mono font-semibold whitespace-nowrap">
                        <span
                          className={
                            entry.v1 === 'spam' ? 'text-rose-700' : 'text-emerald-700'
                          }
                        >
                          {entry.v1.toUpperCase()}
                        </span>
                      </td>
                      <td className="py-2.5 px-4 text-slate-800 max-w-md">
                        {entry.v2}
                      </td>
                      <td className="py-2.5 px-4 text-slate-500">
                        {entry.adminNote || '—'}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={5} className="py-8 text-center text-sm text-slate-500">
                      No verified corrections recorded in feedback_dataset.csv yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
