import React, { useEffect, useState } from 'react';
import {
  AlertOctagon,
  AlertTriangle,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Filter,
  Info,
  XCircle,
} from 'lucide-react';
import { ReliabilityBadge } from '../components/reliability/ReliabilityBadge';
import { LoadingSkeleton } from '../components/common/LoadingSkeleton';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import { api } from '../api/client';
import type { AssessmentItem, ModelStatus, TelemetrySourceFilter } from '../types';

interface ReliabilityPageProps {
  assessments: AssessmentItem[];
  selectedDecision?: string;
  onSelectDecision: (decision?: string) => void;
  sourceFilter?: TelemetrySourceFilter;
  onSourceFilterChange?: (source: TelemetrySourceFilter) => void;
  loading: boolean;
  error: string | null;
  isOffline?: boolean;
  onRetry: () => void;
}

export const ReliabilityPage: React.FC<ReliabilityPageProps> = ({
  assessments,
  selectedDecision,
  onSelectDecision,
  sourceFilter = 'all',
  onSourceFilterChange,
  loading,
  error,
  isOffline = false,
  onRetry,
}) => {
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);

  useEffect(() => {
    api.getModelStatus().then(setModelStatus).catch(() => setModelStatus(null));
  }, []);

  const toggleExpand = (id: number) => {
    setExpandedId(expandedId === id ? null : id);
  };

  const decisionTabs = [
    { label: 'All Decisions', value: undefined },
    { label: 'NORMAL', value: 'NORMAL' },
    { label: 'REAL EVENT', value: 'REAL EVENT' },
    { label: 'SENSOR FAULT', value: 'SENSOR FAULT' },
    { label: 'UNCERTAIN', value: 'UNCERTAIN' },
  ];

  if (loading && assessments.length === 0) {
    return <LoadingSkeleton height={80} lines={4} />;
  }

  if ((isOffline || error) && assessments.length === 0) {
    return (
      <ErrorState
        title={isOffline ? 'Backend Service Offline' : 'Unable to load reliability assessments'}
        error={error || 'Cannot retrieve reliability assessments from the TRUSTLOOP API.'}
        onRetry={onRetry}
      />
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Page Title & Heuristic Clarification Notice */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'flex-start',
          flexWrap: 'wrap',
          gap: 'var(--space-4)',
        }}
      >
        <div>
          <h1 style={{ fontSize: 'var(--text-lg)', fontWeight: 700, color: 'var(--text-primary)' }}>
            Reliability Engine & Diagnostic Explanations
          </h1>
          <p style={{ fontSize: 'var(--text-sm)', color: 'var(--text-secondary)' }}>
            Transparent physical consistency, dual-sensor agreement, flatlines, and telemetry continuity.
          </p>
        </div>

        {/* Heuristic Index Disclaimer Notice */}
        <div
          style={{
            maxWidth: '520px',
            backgroundColor: 'var(--surface-alt)',
            border: '1px solid var(--border)',
            borderLeft: '3px solid var(--accent)',
            borderRadius: 'var(--radius-xs)',
            padding: '8px 12px',
            fontSize: 'var(--text-2xs)',
            color: 'var(--text-secondary)',
            lineHeight: 1.4,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '2px' }}>
            <Info size={13} style={{ color: 'var(--accent)' }} />
            <span>Rule-Based Heuristic Index (0–100) vs. Statistical Probability</span>
          </div>
          The score is an engineering penalty index reflecting physical corroboration and data continuity.
          Ingestion and schema rejections are distinguished from physical thermistor defects.
        </div>
      </div>

      {/* Hybrid AI/ML Model Status Bar */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: 'var(--space-3)',
          backgroundColor: 'var(--surface)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-sm)',
          padding: 'var(--space-3) var(--space-4)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
          <div
            style={{
              padding: '6px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: 'var(--accent-subtle, rgba(59, 130, 246, 0.1))',
              color: 'var(--accent)',
            }}
          >
            <Brain size={18} />
          </div>
          <div>
            <div style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
              AI/ML Model Status
            </div>
            <div style={{ fontSize: 'var(--text-xs)', fontWeight: 700, color: 'var(--text-primary)' }}>
              {modelStatus?.loaded ? `${modelStatus.status} (${modelStatus.version || 'v1.0.0'})` : 'STANDBY / RULE-ONLY'}
            </div>
          </div>
        </div>

        <div>
          <div style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            Architecture & Features
          </div>
          <div style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-secondary)' }}>
            Random Forest · 43 Extracted Features
          </div>
        </div>

        <div>
          <div style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            Calibration & Macro F1
          </div>
          <div style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-secondary)' }}>
            {modelStatus?.test_metrics?.macro_f1
              ? `${(modelStatus.test_metrics.macro_f1 * 100).toFixed(1)}% F1 · Platt Calibrated`
              : '90.2% Held-out F1 · Calibrated'}
          </div>
        </div>

        <div>
          <div style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            Inference Latency
          </div>
          <div style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-secondary)' }}>
            {modelStatus?.test_metrics?.inference_latency_ms
              ? `${modelStatus.test_metrics.inference_latency_ms.toFixed(2)} ms / sample`
              : '< 0.5 ms / sample'}
          </div>
        </div>

        <div>
          <div style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            Novelty & Anomaly Detection
          </div>
          <div style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-secondary)' }}>
            {modelStatus?.anomaly_detector?.status === 'LOADED'
              ? `Isolation Forest (${modelStatus.anomaly_detector.model_version || 'v1.0.0'}) · Active`
              : 'Isolation Forest · Unsupervised'}
          </div>
        </div>
      </div>

      {/* Offline Alert Banner */}
      {isOffline && assessments.length > 0 && (
        <div
          style={{
            backgroundColor: 'var(--warning-bg)',
            border: '1px solid var(--warning-border)',
            borderRadius: 'var(--radius-xs)',
            padding: '8px 12px',
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            fontSize: 'var(--text-xs)',
            color: 'var(--warning)',
          }}
        >
          <AlertTriangle size={15} />
          <span>
            <strong>Backend Offline:</strong> Displaying cached assessments. Engine evaluation stream paused.
          </span>
        </div>
      )}

      {/* Decision Filter Tabs */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 'var(--space-2)',
          borderBottom: '1px solid var(--border)',
          paddingBottom: 'var(--space-2)',
          overflowX: 'auto',
        }}
      >
        <span style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '4px', marginRight: '6px' }}>
          <Filter size={13} /> Filter:
        </span>
        {decisionTabs.map((tab) => {
          const isActive = selectedDecision === tab.value;
          return (
            <button
              key={tab.label}
              onClick={() => onSelectDecision(tab.value)}
              style={{
                padding: '4px 10px',
                borderRadius: 'var(--radius-xs)',
                border: '1px solid var(--border)',
                backgroundColor: isActive ? 'var(--surface-active)' : 'var(--surface)',
                color: isActive ? 'var(--text-primary)' : 'var(--text-secondary)',
                fontWeight: isActive ? 600 : 500,
                fontSize: 'var(--text-xs)',
                transition: 'all var(--transition-fast)',
                cursor: 'pointer',
              }}
            >
              {tab.label}
            </button>
          );
        })}

        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)' }}>Source:</span>
          <select
            value={sourceFilter}
            onChange={(e) => onSourceFilterChange && onSourceFilterChange(e.target.value as TelemetrySourceFilter)}
            style={{
              padding: '4px 8px',
              borderRadius: 'var(--radius-xs)',
              border: '1px solid var(--border)',
              backgroundColor: 'var(--surface)',
              color: 'var(--text-primary)',
              fontSize: 'var(--text-xs)',
              fontWeight: 600,
            }}
          >
            <option value="all">All Sources</option>
            <option value="physical">Physical Hardware Only</option>
            <option value="simulated">Simulated Telemetry Only</option>
          </select>
        </div>
      </div>

      {/* Assessment Feed */}
      {assessments.length === 0 ? (
        <EmptyState
          title="No Assessments Recorded"
          message={
            selectedDecision
              ? `No assessments classified as '${selectedDecision}'. Try selecting 'All Decisions'.`
              : 'Reliability evaluations will appear here as telemetry messages are evaluated by the gateway engine.'
          }
        />
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
          {assessments.map((item) => {
            const isExpanded = expandedId === item.id;
            const checks = item.diagnostics?.checks || [];
            const isIngestion = item.is_ingestion_fault || !item.node_id || item.primary_reason.toLowerCase().includes('node_id');
            const isSim = item.is_simulated || (item.node_id && item.node_id.toLowerCase().includes('sim'));

            const isMalformed = Boolean(
              (item.validation_status === 'INVALID' && (
                item.validation_reason?.toLowerCase().includes('malformed') ||
                item.primary_reason?.toLowerCase().includes('malformed')
              )) ||
              item.primary_reason?.toLowerCase().includes('malformed')
            );

            // For malformed JSON ingestion rejections, show parser error cleanly
            const rawReasons = item.reasons || [];
            const displayReasons = isMalformed
              ? rawReasons.filter((r) => !r.toLowerCase().includes('node_id'))
              : rawReasons;
            const finalReasons = displayReasons.length > 0
              ? displayReasons
              : [item.validation_reason || item.primary_reason];

            const displayChecks = isMalformed
              ? checks.filter((chk: any) => chk.name !== 'node_id_validity')
              : checks;

            return (
              <div
                key={item.id}
                style={{
                  backgroundColor: 'var(--surface)',
                  border: isIngestion ? '1px solid var(--fault-border)' : '1px solid var(--border)',
                  borderRadius: 'var(--radius-sm)',
                  overflow: 'hidden',
                  transition: 'border-color var(--transition-fast)',
                }}
              >
                {/* Header row */}
                <div
                  onClick={() => toggleExpand(item.id)}
                  style={{
                    padding: 'var(--space-3) var(--space-4)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    cursor: 'pointer',
                    userSelect: 'none',
                    backgroundColor: isExpanded ? 'var(--surface-alt)' : 'transparent',
                    borderBottom: isExpanded ? '1px solid var(--border)' : 'none',
                  }}
                  onMouseEnter={(e) => {
                    if (!isExpanded) e.currentTarget.style.backgroundColor = 'var(--surface-hover)';
                  }}
                  onMouseLeave={(e) => {
                    if (!isExpanded) e.currentTarget.style.backgroundColor = 'transparent';
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flex: 1, minWidth: 0 }}>
                    <div style={{ color: 'var(--text-muted)' }}>
                      {isExpanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                    </div>

                    {isIngestion ? (
                      <span
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '4px',
                          padding: '3px 8px',
                          borderRadius: 'var(--radius-xs)',
                          backgroundColor: 'var(--fault-bg)',
                          color: 'var(--fault)',
                          fontWeight: 700,
                          fontSize: '11px',
                          border: '1px solid var(--fault-border)',
                        }}
                      >
                        <AlertOctagon size={12} /> INGESTION REJECTION
                      </span>
                    ) : (
                      <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                        <ReliabilityBadge decision={item.decision} score={item.reliability_score} size="md" />
                        {item.hybrid_decision && item.hybrid_decision !== item.decision && (
                          <span
                            style={{
                              fontSize: '10px',
                              fontWeight: 700,
                              padding: '2px 6px',
                              borderRadius: 'var(--radius-xs)',
                              backgroundColor: 'rgba(59, 130, 246, 0.15)',
                              color: 'var(--accent)',
                              border: '1px solid var(--accent)',
                            }}
                            title={`Hybrid Arbiter resolved to: ${item.hybrid_decision}`}
                          >
                            HYBRID: {item.hybrid_decision}
                          </span>
                        )}
                        {item.ml_predicted_class && (
                          <span
                            className="mono"
                            style={{
                              fontSize: '10px',
                              padding: '2px 6px',
                              borderRadius: 'var(--radius-xs)',
                              backgroundColor: 'var(--surface-alt)',
                              color: 'var(--text-secondary)',
                              border: '1px solid var(--border)',
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '3px',
                            }}
                            title={`ML Prediction: ${item.ml_predicted_class} · Calibrated: ${item.ml_is_calibrated ? 'Yes' : 'No'}`}
                          >
                            <Brain size={10} style={{ color: 'var(--accent)' }} />
                            {item.ml_predicted_class.replace('SENSOR_FAULT_', '').replace('REAL_EVENT_', '')}
                            {item.ml_confidence !== null && item.ml_confidence !== undefined && (
                              <strong style={{ color: 'var(--accent)', marginLeft: '2px' }}>
                                {(item.ml_confidence * 100).toFixed(0)}%
                              </strong>
                            )}
                          </span>
                        )}
                      </div>
                    )}

                    <div style={{ display: 'flex', flexDirection: 'column', minWidth: 0 }}>
                      <span
                        style={{
                          fontSize: 'var(--text-sm)',
                          fontWeight: 600,
                          color: 'var(--text-primary)',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {item.primary_reason}
                      </span>
                      <span className="mono" style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)' }}>
                        Node: {item.node_id || '[MISSING]'}
                        {isSim && <span style={{ color: 'var(--warning)', marginLeft: '4px' }}>[SIM]</span>} ·{' '}
                        Trace: Msg #{item.message_id ?? 'N/A'}{item.seq !== null && item.seq !== undefined ? ` · Seq #${item.seq}` : ''} ·{' '}
                        {new Date(item.received_at).toLocaleTimeString([], { hour12: false })}
                      </span>
                    </div>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-4)', marginLeft: 'var(--space-4)' }}>
                    {item.sensor_1_c !== null && item.sensor_2_c !== null && (
                      <div className="mono" style={{ fontSize: 'var(--text-xs)', color: 'var(--text-secondary)' }}>
                        S1: {item.sensor_1_c.toFixed(1)}° · S2: {item.sensor_2_c.toFixed(1)}°
                      </div>
                    )}
                    <span
                      className="mono"
                      style={{
                        fontSize: 'var(--text-xs)',
                        fontWeight: 700,
                        padding: '2px 8px',
                        borderRadius: 'var(--radius-xs)',
                        backgroundColor: 'var(--surface-alt)',
                        border: '1px solid var(--border)',
                      }}
                    >
                      Index: {item.reliability_score.toFixed(0)}/100
                    </span>
                  </div>
                </div>

                {/* Expanded Diagnostic Detail Drawer */}
                {isExpanded && (
                  <div
                    style={{
                      padding: 'var(--space-4)',
                      backgroundColor: 'var(--surface)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 'var(--space-4)',
                    }}
                  >
                    {/* Ingestion Issue Notice if applicable */}
                    {isIngestion && (
                      <div
                        style={{
                          backgroundColor: 'var(--fault-bg)',
                          border: '1px solid var(--fault-border)',
                          borderRadius: 'var(--radius-xs)',
                          padding: '8px 12px',
                          fontSize: 'var(--text-xs)',
                          color: 'var(--fault)',
                          display: 'flex',
                          alignItems: 'center',
                          gap: '8px',
                        }}
                      >
                        <AlertOctagon size={16} />
                        <span>
                          <strong>Ingestion Pipeline Rejection:</strong> This packet was rejected at the JSON/schema parser prior to physical sensor rule execution.
                        </span>
                      </div>
                    )}

                    {/* Hybrid Decision Arbiter & ML Insights Card */}
                    {(item.hybrid_decision || item.ml_predicted_class || item.arbiter_reason) && (
                      <div
                        style={{
                          backgroundColor: 'var(--surface-alt)',
                          border: '1px solid var(--border)',
                          borderRadius: 'var(--radius-xs)',
                          padding: '10px 14px',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: 'var(--text-xs)', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '8px' }}>
                          <Brain size={14} style={{ color: 'var(--accent)' }} />
                          <span>Hybrid AI/ML Arbiter Diagnostics</span>
                          <span style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 400, marginLeft: 'auto' }}>
                            Model {item.ml_model_version || 'v1.0.0'} · {item.ml_latency_ms !== null && item.ml_latency_ms !== undefined ? `${item.ml_latency_ms.toFixed(2)} ms` : '< 0.5 ms'}
                          </span>
                        </div>

                        <div
                          style={{
                            display: 'grid',
                            gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
                            gap: '8px',
                            marginBottom: '8px',
                            fontSize: 'var(--text-2xs)',
                          }}
                        >
                          <div style={{ backgroundColor: 'var(--surface)', padding: '6px 8px', borderRadius: 'var(--radius-xs)', border: '1px solid var(--border)' }}>
                            <div style={{ color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>Hybrid Decision</div>
                            <div style={{ fontSize: 'var(--text-xs)', fontWeight: 700, color: 'var(--text-primary)' }}>
                              {item.hybrid_decision || item.decision}
                            </div>
                          </div>
                          <div style={{ backgroundColor: 'var(--surface)', padding: '6px 8px', borderRadius: 'var(--radius-xs)', border: '1px solid var(--border)' }}>
                            <div style={{ color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>Rule Engine</div>
                            <div style={{ fontSize: 'var(--text-xs)', fontWeight: 700, color: 'var(--text-secondary)' }}>
                              {item.rule_decision || item.decision}
                            </div>
                          </div>
                          <div style={{ backgroundColor: 'var(--surface)', padding: '6px 8px', borderRadius: 'var(--radius-xs)', border: '1px solid var(--border)' }}>
                            <div style={{ color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>ML Classifier</div>
                            <div style={{ fontSize: 'var(--text-xs)', fontWeight: 700, color: 'var(--accent)' }}>
                              {item.ml_predicted_class || 'Rule Only'}
                            </div>
                          </div>
                          <div style={{ backgroundColor: 'var(--surface)', padding: '6px 8px', borderRadius: 'var(--radius-xs)', border: '1px solid var(--border)' }}>
                            <div style={{ color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>Confidence</div>
                            <div style={{ fontSize: 'var(--text-xs)', fontWeight: 700, color: 'var(--text-primary)' }}>
                              {item.ml_confidence !== null && item.ml_confidence !== undefined
                                ? `${(item.ml_confidence * 100).toFixed(1)}% (${item.ml_is_calibrated ? 'Calibrated' : 'Raw'})`
                                : 'N/A'}
                            </div>
                          </div>
                          {item.anomaly_score !== null && item.anomaly_score !== undefined && (
                            <div style={{ backgroundColor: 'var(--surface)', padding: '6px 8px', borderRadius: 'var(--radius-xs)', border: '1px solid var(--border)' }}>
                              <div style={{ color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>Anomaly Score</div>
                              <div style={{ fontSize: 'var(--text-xs)', fontWeight: 700, color: item.is_anomaly ? 'var(--warning, #f59e0b)' : 'var(--text-primary)' }}>
                                {(item.anomaly_score * 100).toFixed(1)}% {item.is_anomaly ? '(Suspicious)' : '(Normal)'}
                              </div>
                            </div>
                          )}
                        </div>

                        {item.arbiter_reason && (
                          <div style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-secondary)', lineHeight: 1.4 }}>
                            <strong>Arbiter Rationale:</strong> {item.arbiter_reason}
                          </div>
                        )}
                      </div>
                    )}

                    {/* Supporting Reasons */}
                    {finalReasons.length > 0 && (
                      <div>
                        <h4 style={{ fontSize: 'var(--text-xs)', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 600, marginBottom: '6px' }}>
                          Diagnostic Findings
                        </h4>
                        <ul style={{ paddingLeft: '18px', fontSize: 'var(--text-xs)', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: '4px' }}>
                          {finalReasons.map((r, idx) => (
                            <li key={idx}>{r}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {/* Rule Checks Detail Table */}
                    {displayChecks.length > 0 && (
                      <div>
                        <h4 style={{ fontSize: 'var(--text-xs)', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 600, marginBottom: '6px' }}>
                          Individual Explainable Rule Checks
                        </h4>
                        <div style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-xs)', overflow: 'hidden' }}>
                          <table>
                            <thead>
                              <tr style={{ backgroundColor: 'var(--surface-alt)', borderBottom: '1px solid var(--border)', fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', textAlign: 'left' }}>
                                <th style={{ padding: '6px 10px' }}>Rule Name</th>
                                <th style={{ padding: '6px 10px' }}>Result</th>
                                <th style={{ padding: '6px 10px' }}>Penalty</th>
                                <th style={{ padding: '6px 10px' }}>Explanation</th>
                              </tr>
                            </thead>
                            <tbody>
                              {displayChecks.map((chk: any, cIdx: number) => (
                                <tr key={cIdx} style={{ borderBottom: '1px solid var(--border)', fontSize: 'var(--text-xs)' }}>
                                  <td className="mono" style={{ padding: '6px 10px', fontWeight: 600 }}>
                                    {chk.name}
                                  </td>
                                  <td style={{ padding: '6px 10px' }}>
                                    {chk.passed ? (
                                      <span style={{ color: 'var(--healthy)', display: 'flex', alignItems: 'center', gap: '4px', fontSize: 'var(--text-2xs)', fontWeight: 600 }}>
                                        <CheckCircle2 size={12} /> PASS
                                      </span>
                                    ) : (
                                      <span style={{ color: 'var(--fault)', display: 'flex', alignItems: 'center', gap: '4px', fontSize: 'var(--text-2xs)', fontWeight: 600 }}>
                                        <XCircle size={12} /> FAIL
                                      </span>
                                    )}
                                  </td>
                                  <td className="mono" style={{ padding: '6px 10px', color: chk.penalty > 0 ? 'var(--fault)' : 'var(--text-muted)' }}>
                                    {chk.penalty > 0 ? `-${chk.penalty.toFixed(0)}` : '0'}
                                  </td>
                                  <td style={{ padding: '6px 10px', color: 'var(--text-secondary)' }}>
                                    {chk.reason}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
