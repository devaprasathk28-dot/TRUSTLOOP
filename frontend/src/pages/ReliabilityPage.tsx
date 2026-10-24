import React, { useState } from 'react';
import {
  AlertOctagon,
  AlertTriangle,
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
import type { AssessmentItem, TelemetrySourceFilter } from '../types';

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
                      <ReliabilityBadge decision={item.decision} score={item.reliability_score} size="md" />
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
