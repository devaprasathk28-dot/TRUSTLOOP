import React from 'react';
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  ArrowRight,
  Clock,
  Cpu,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { MetricSummary } from '../components/common/MetricSummary';
import { ReliabilityBadge } from '../components/reliability/ReliabilityBadge';
import { TimeSeriesChart } from '../components/charts/TimeSeriesChart';
import { LoadingSkeleton } from '../components/common/LoadingSkeleton';
import { ErrorState } from '../components/common/ErrorState';
import { SimulatorControlPanel } from '../components/simulator/SimulatorControlPanel';
import type {
  AssessmentItem,
  NavigationTab,
  OverviewSummary,
  SimulatorStatus,
  TelemetryPoint,
} from '../types';

interface OverviewPageProps {
  overview: OverviewSummary | null;
  telemetry: TelemetryPoint[];
  recentAssessments: AssessmentItem[];
  loading: boolean;
  error: string | null;
  isOffline?: boolean;
  lastSyncTime?: string;
  onRetry: () => void;
  onNavigateTab: (tab: NavigationTab) => void;
  simulatorStatus?: SimulatorStatus | null;
  onSimulatorStatusChange?: (status: SimulatorStatus | null) => void;
  onSimulatorTelemetryGenerated?: () => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  overview,
  telemetry,
  recentAssessments,
  loading,
  error,
  isOffline = false,
  lastSyncTime = '',
  onRetry,
  onNavigateTab,
  simulatorStatus = null,
  onSimulatorStatusChange,
  onSimulatorTelemetryGenerated,
}) => {
  if (loading && !overview) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
        <LoadingSkeleton height={90} lines={4} />
      </div>
    );
  }

  if ((isOffline || error) && !overview) {
    return (
      <ErrorState
        title={isOffline ? 'Backend Service Offline' : 'Unable to load overview'}
        error={error || 'Cannot communicate with the TRUSTLOOP API service.'}
        onRetry={onRetry}
      />
    );
  }

  const breakdown = overview?.assessments_breakdown || {};
  const totalAssessments = Object.values(breakdown).reduce((a, b) => a + b, 0);

  const formatElapsed = (sec: number | null | undefined) => {
    if (sec === null || sec === undefined) return 'N/A';
    if (sec < 60) return `${sec.toFixed(0)}s ago`;
    if (sec < 3600) return `${(sec / 60).toFixed(0)}m ago`;
    return `${(sec / 3600).toFixed(1)}h ago`;
  };

  const latestInc = overview?.latest_incident;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-5)' }}>
      {/* Operational Status Bar & Refresh Info */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--space-3)',
          borderBottom: '1px solid var(--border)',
          paddingBottom: 'var(--space-3)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
          <h1 style={{ fontSize: 'var(--text-md)', fontWeight: 700, color: 'var(--text-primary)', margin: 0 }}>
            System Operational Overview
          </h1>
          <span
            style={{
              fontSize: 'var(--text-2xs)',
              padding: '2px 8px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: overview?.is_live_data ? 'var(--healthy-bg)' : 'var(--surface-alt)',
              color: overview?.is_live_data ? 'var(--healthy)' : 'var(--warning)',
              border: `1px solid ${overview?.is_live_data ? 'var(--healthy-border)' : 'var(--border)'}`,
              fontWeight: 600,
            }}
          >
            {overview?.is_live_data ? 'STREAMING LIVE' : 'HISTORICAL / REPLAY'}
          </span>
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 'var(--space-4)',
            fontSize: 'var(--text-xs)',
            color: 'var(--text-secondary)',
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Clock size={13} style={{ color: 'var(--text-muted)' }} />
            Telemetry Age: <strong style={{ color: 'var(--text-primary)' }}>{formatElapsed(overview?.freshness_seconds)}</strong>
          </span>
          {lastSyncTime && (
            <>
              <span style={{ color: 'var(--border)' }}>|</span>
              <span>Refreshed: {lastSyncTime}</span>
            </>
          )}
          <button
            onClick={onRetry}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '4px',
              padding: '3px 8px',
              borderRadius: 'var(--radius-xs)',
              border: '1px solid var(--border)',
              backgroundColor: 'var(--surface-alt)',
              color: 'var(--text-primary)',
              fontSize: 'var(--text-xs)',
              fontWeight: 600,
              cursor: 'pointer',
            }}
            title="Refresh overview metrics"
          >
            <RefreshCw size={12} className={loading ? 'spin' : ''} />
            <span>Sync</span>
          </button>
        </div>
      </div>

      {/* Sensor Simulator Control Panel */}
      <SimulatorControlPanel
        status={simulatorStatus}
        onStatusChange={(s) => onSimulatorStatusChange && onSimulatorStatusChange(s)}
        onTelemetryGenerated={onSimulatorTelemetryGenerated}
        isApiOffline={isOffline}
      />

      {/* Disconnected Hardware & Stale Notice Banner */}
      {overview && !overview.is_live_data && (
        <div
          style={{
            backgroundColor: 'var(--surface-alt)',
            border: '1px solid var(--border)',
            borderLeft: '4px solid var(--warning)',
            padding: '10px 14px',
            borderRadius: 'var(--radius-xs)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            fontSize: 'var(--text-xs)',
            gap: 'var(--space-3)',
            flexWrap: 'wrap',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <AlertTriangle size={16} style={{ color: 'var(--warning)', flexShrink: 0 }} />
            <span>
              <strong>Physical Sensor Node Disconnected:</strong> Operating on historical ingestion data and replay payloads. Freshness threshold (60s) exceeded by {formatElapsed(overview.freshness_seconds)}.
            </span>
          </div>
          <button
            onClick={() => onNavigateTab('telemetry')}
            style={{
              color: 'var(--accent)',
              fontWeight: 600,
              fontSize: 'var(--text-xs)',
              display: 'flex',
              alignItems: 'center',
              gap: '4px',
              background: 'none',
              border: 'none',
              cursor: 'pointer',
            }}
          >
            Inspect Telemetry <ArrowRight size={13} />
          </button>
        </div>
      )}

      {/* Primary KPI Metrics Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: 'var(--space-4)',
        }}
      >
        {/* Device Fleet Status */}
        <MetricSummary
          label="Connected Devices"
          value={overview?.online_devices ?? 0}
          unit={`/ ${overview?.total_devices ?? 0} total`}
          subtext={
            overview?.online_devices && overview.online_devices > 0
              ? 'Telemetry received within 60s window'
              : 'All nodes currently stale or offline'
          }
          status={overview?.online_devices && overview.online_devices > 0 ? 'healthy' : 'warning'}
          badge={<Cpu size={16} style={{ color: 'var(--text-muted)' }} />}
        />

        {/* Active Faults & Ingestion Errors */}
        <MetricSummary
          label="Faults & Ingestion Errors"
          value={(overview?.sensor_faults_count ?? 0) + (overview?.ingestion_errors_count ?? 0)}
          unit="total incidents"
          subtext={`${overview?.sensor_faults_count ?? 0} sensor faults · ${overview?.ingestion_errors_count ?? 0} malformed payloads`}
          status={
            ((overview?.sensor_faults_count ?? 0) + (overview?.ingestion_errors_count ?? 0)) === 0
              ? 'healthy'
              : 'fault'
          }
          badge={<ShieldAlert size={16} style={{ color: 'var(--fault)' }} />}
        />

        {/* Mean Reliability Index */}
        <MetricSummary
          label="Mean Reliability Index"
          value={overview?.avg_reliability_score ?? 100}
          unit="/ 100"
          subtext="Rule-based heuristic index (not a probability)"
          status={
            (overview?.avg_reliability_score ?? 100) >= 85
              ? 'healthy'
              : (overview?.avg_reliability_score ?? 100) >= 60
              ? 'warning'
              : 'fault'
          }
          badge={<ShieldCheck size={16} style={{ color: 'var(--text-muted)' }} />}
        />

        {/* Gateway Telemetry Activity */}
        <MetricSummary
          label="Gateway Ingestion Activity"
          value={overview?.gateway_status.toUpperCase() ?? 'IDLE'}
          subtext={
            overview?.last_received_at
              ? `Last message: ${new Date(overview.last_received_at).toLocaleTimeString([], { hour12: false })} (${formatElapsed(overview.freshness_seconds)})`
              : 'No messages received yet'
          }
          status={overview?.gateway_status === 'active' ? 'healthy' : 'neutral'}
          badge={<Activity size={16} style={{ color: 'var(--text-muted)' }} />}
        />

        {/* Hybrid AI/ML Model Status */}
        <MetricSummary
          label="Hybrid AI/ML Model"
          value={overview?.model_status ?? 'LOADED'}
          unit={overview?.model_version ? `v${overview.model_version}` : 'RF v1.0.0'}
          subtext={
            overview?.model_f1_score
              ? `Held-out Macro F1: ${(overview.model_f1_score * 100).toFixed(1)}% (Calibrated RF)`
              : 'Random Forest 43-features · Platt Calibrated'
          }
          status={overview?.model_status === 'UNLOADED' ? 'warning' : 'healthy'}
          badge={<Activity size={16} style={{ color: 'var(--accent)' }} />}
        />
      </div>

      {/* Dedicated Latest Diagnostic Incident Spotlight Card */}
      {latestInc && (
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-3) var(--space-4)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 'var(--space-3)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flex: 1, minWidth: '280px' }}>
            <div
              style={{
                width: '32px',
                height: '32px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: latestInc.is_ingestion_fault
                  ? 'var(--fault-bg)'
                  : 'var(--warning-bg)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: latestInc.is_ingestion_fault ? 'var(--fault)' : 'var(--warning)',
              }}
            >
              {latestInc.is_ingestion_fault ? <AlertOctagon size={18} /> : <AlertTriangle size={18} />}
            </div>

            <div style={{ display: 'flex', flexDirection: 'column' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span
                  style={{
                    fontSize: 'var(--text-2xs)',
                    fontWeight: 700,
                    padding: '1px 6px',
                    borderRadius: 'var(--radius-xs)',
                    backgroundColor: latestInc.is_ingestion_fault ? 'var(--fault)' : 'var(--warning)',
                    color: '#fff',
                  }}
                >
                  {latestInc.is_ingestion_fault ? 'INGESTION FAULT' : 'SENSOR RELIABILITY INCIDENT'}
                </span>
                <span className="mono" style={{ fontSize: 'var(--text-xs)', color: 'var(--text-secondary)' }}>
                  Node: {latestInc.node_id} · Msg #{latestInc.message_id ?? 'N/A'} ·{' '}
                  {new Date(latestInc.received_at).toLocaleTimeString([], { hour12: false })}
                </span>
              </div>
              <span style={{ fontSize: 'var(--text-sm)', fontWeight: 600, color: 'var(--text-primary)', marginTop: '2px' }}>
                {latestInc.reason}
              </span>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
            <span
              className="mono"
              style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 700,
                padding: '3px 8px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: 'var(--surface-alt)',
                border: '1px solid var(--border)',
              }}
            >
              Score: {latestInc.score.toFixed(0)}/100
            </span>
            <button
              onClick={() => onNavigateTab(latestInc.is_ingestion_fault ? 'events' : 'reliability')}
              style={{
                fontSize: 'var(--text-xs)',
                color: 'var(--accent)',
                fontWeight: 600,
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
                background: 'none',
                border: 'none',
                cursor: 'pointer',
              }}
            >
              Investigate Incident <ArrowRight size={13} />
            </button>
          </div>
        </div>
      )}

      {/* Main Telemetry & Assessment Mix Row */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
          gap: 'var(--space-5)',
        }}
      >
        {/* Telemetry Chart Section */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h2 style={{ fontSize: 'var(--text-sm)', fontWeight: 600, color: 'var(--text-primary)' }}>
              Telemetry Trend & Sensor Concordance
            </h2>
            <button
              onClick={() => onNavigateTab('telemetry')}
              style={{
                fontSize: 'var(--text-xs)',
                color: 'var(--accent)',
                fontWeight: 600,
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
                background: 'none',
                border: 'none',
                cursor: 'pointer',
              }}
            >
              High-Resolution Telemetry <ArrowRight size={13} />
            </button>
          </div>
          <TimeSeriesChart data={telemetry} height={270} />
        </div>

        {/* Reliability Decision Distribution Mix */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-4)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-3)',
          }}
        >
          <h2 style={{ fontSize: 'var(--text-sm)', fontWeight: 600, color: 'var(--text-primary)' }}>
            Reliability Assessment Mix
          </h2>
          <p style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)' }}>
            Physical sensor evaluations across {totalAssessments} records.
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', marginTop: 'var(--space-2)' }}>
            {[
              { label: 'NORMAL', count: breakdown['NORMAL'] ?? 0, color: 'var(--healthy)' },
              { label: 'REAL EVENT', count: breakdown['REAL EVENT'] ?? 0, color: 'var(--real-event)' },
              { label: 'SENSOR FAULT', count: breakdown['SENSOR FAULT'] ?? 0, color: 'var(--fault)' },
              { label: 'UNCERTAIN', count: breakdown['UNCERTAIN'] ?? 0, color: 'var(--uncertain)' },
            ].map((cat) => {
              const pct = totalAssessments > 0 ? (cat.count / totalAssessments) * 100 : 0;
              return (
                <div key={cat.label} style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                    <span style={{ fontWeight: 600, color: cat.color }}>{cat.label}</span>
                    <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                      {cat.count} ({pct.toFixed(0)}%)
                    </span>
                  </div>
                  <div
                    style={{
                      height: '6px',
                      borderRadius: 'var(--radius-xs)',
                      backgroundColor: 'var(--surface-alt)',
                      overflow: 'hidden',
                    }}
                  >
                    <div
                      style={{
                        width: `${pct}%`,
                        height: '100%',
                        backgroundColor: cat.color,
                        transition: 'width 0.4s ease',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div
            style={{
              marginTop: 'auto',
              paddingTop: 'var(--space-3)',
              borderTop: '1px solid var(--border)',
              fontSize: 'var(--text-2xs)',
              color: 'var(--text-muted)',
              lineHeight: 1.4,
            }}
          >
            <strong>Criterion:</strong> Single-sensor jumps or uncorroborated divergent changes classify as <em>UNCERTAIN</em>.
          </div>
        </div>
      </div>

      {/* Recent Reliability Diagnostics Table */}
      <div
        style={{
          backgroundColor: 'var(--surface)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-sm)',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            padding: 'var(--space-3) var(--space-4)',
            borderBottom: '1px solid var(--border)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
            <h2 style={{ fontSize: 'var(--text-sm)', fontWeight: 600, color: 'var(--text-primary)' }}>
              Recent Reliability Diagnostics & Ingestion Status
            </h2>
            <span style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)' }}>
              (Audit traceability linked to raw message sequence)
            </span>
          </div>
          <button
            onClick={() => onNavigateTab('reliability')}
            style={{
              fontSize: 'var(--text-xs)',
              color: 'var(--accent)',
              fontWeight: 600,
              display: 'flex',
              alignItems: 'center',
              gap: '4px',
              background: 'none',
              border: 'none',
              cursor: 'pointer',
            }}
          >
            View All Assessments <ArrowRight size={13} />
          </button>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table>
            <thead>
              <tr
                style={{
                  borderBottom: '1px solid var(--border)',
                  backgroundColor: 'var(--surface-alt)',
                  fontSize: 'var(--text-xs)',
                  color: 'var(--text-muted)',
                  textAlign: 'left',
                }}
              >
                <th style={{ padding: '8px 14px' }}>Timestamp</th>
                <th style={{ padding: '8px 14px' }}>Node ID</th>
                <th style={{ padding: '8px 14px' }}>Traceability</th>
                <th style={{ padding: '8px 14px' }}>Decision / Status</th>
                <th style={{ padding: '8px 14px' }}>Heuristic Score</th>
                <th style={{ padding: '8px 14px' }}>Diagnostic Reason</th>
              </tr>
            </thead>
            <tbody>
              {recentAssessments.length === 0 ? (
                <tr>
                  <td colSpan={6} style={{ padding: '24px', textAlign: 'center', color: 'var(--text-muted)', fontSize: 'var(--text-sm)' }}>
                    No assessments recorded yet.
                  </td>
                </tr>
              ) : (
                recentAssessments.slice(0, 6).map((a) => {
                  const isIngestion = a.is_ingestion_fault || !a.node_id || a.primary_reason.toLowerCase().includes('node_id');
                  const isSim = a.is_simulated || (a.node_id && a.node_id.toLowerCase().includes('sim'));

                  return (
                    <tr
                      key={a.id}
                      style={{
                        borderBottom: '1px solid var(--border)',
                        fontSize: 'var(--text-xs)',
                        backgroundColor: 'transparent',
                      }}
                      onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = 'var(--surface-hover)')}
                      onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = 'transparent')}
                    >
                      <td className="mono" style={{ padding: '9px 14px', color: 'var(--text-secondary)' }}>
                        {new Date(a.received_at).toLocaleTimeString([], { hour12: false })}
                      </td>

                      <td className="mono" style={{ padding: '9px 14px', fontWeight: 600 }}>
                        {a.node_id || (
                          <span style={{ color: 'var(--fault)', fontStyle: 'italic' }}>
                            [MISSING NODE ID]
                          </span>
                        )}
                        {isSim && (
                          <span
                            style={{
                              marginLeft: '6px',
                              fontSize: '10px',
                              color: 'var(--warning)',
                              backgroundColor: 'var(--warning-bg)',
                              padding: '1px 4px',
                              borderRadius: '2px',
                            }}
                          >
                            SIM
                          </span>
                        )}
                      </td>

                      <td className="mono" style={{ padding: '9px 14px', color: 'var(--text-muted)', fontSize: '11px' }}>
                        Msg #{a.message_id ?? 'N/A'} {a.seq !== null && a.seq !== undefined ? `· Seq #${a.seq}` : ''}
                      </td>

                      <td style={{ padding: '9px 14px' }}>
                        {isIngestion ? (
                          <span
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '4px',
                              padding: '2px 8px',
                              borderRadius: 'var(--radius-xs)',
                              backgroundColor: 'var(--fault-bg)',
                              color: 'var(--fault)',
                              fontWeight: 700,
                              fontSize: '11px',
                            }}
                          >
                            INGESTION REJECTION
                          </span>
                        ) : (
                          <ReliabilityBadge decision={a.decision} score={a.reliability_score} size="sm" />
                        )}
                      </td>

                      <td className="mono" style={{ padding: '9px 14px', color: 'var(--text-primary)' }}>
                        {a.reliability_score.toFixed(1)} / 100
                      </td>

                      <td style={{ padding: '9px 14px', color: isIngestion ? 'var(--fault)' : 'var(--text-secondary)' }}>
                        {a.primary_reason}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
