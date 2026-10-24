import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  FastForward,
  RotateCcw,
  Square,
  Zap,
} from 'lucide-react';
import { api } from '../../api/client';
import { ReliabilityBadge } from '../reliability/ReliabilityBadge';
import type {
  SimulatorScenario,
  SimulatorStatus,
  SimulatorStepResult,
} from '../../types';

interface SimulatorControlPanelProps {
  status: SimulatorStatus | null;
  onStatusChange: (status: SimulatorStatus | null) => void;
  onTelemetryGenerated?: () => void;
  isApiOffline?: boolean;
}

const SCENARIO_DESCRIPTIONS: Record<SimulatorScenario, { title: string; desc: string; expected: string }> = {
  normal: {
    title: 'Normal Operation',
    desc: 'Dual DS18B20 sensors agree closely within ±0.2°C with contiguous packets.',
    expected: 'Expected: NORMAL decision (Score 100/100).',
  },
  drift: {
    title: 'Thermal Sensor Drift',
    desc: 'Sensor 1 steadily deviates by +0.40°C per step while Sensor 2 tracks ambient reference.',
    expected: 'Expected: UNCERTAIN / SENSOR FAULT as delta exceeds 2.0°C.',
  },
  flatline: {
    title: 'Asymmetric Frozen Sensor',
    desc: 'Sensor 1 is frozen constant at 25.0°C while Sensor 2 exhibits natural environmental variance.',
    expected: 'Expected: SENSOR FAULT after 10-sample window declaration.',
  },
  missing: {
    title: 'Packet Loss & Disconnects',
    desc: 'Simulates sequence packet drops (+3 gap) and intermittent -127°C hardware disconnect flags.',
    expected: 'Expected: UNCERTAIN on continuity break; SENSOR FAULT on -127°C flag.',
  },
  disagreement: {
    title: 'Dual Sensor Disagreement',
    desc: 'Sensors diverge immediately by 5.5°C without single-sensor attribution evidence.',
    expected: 'Expected: UNCERTAIN (Score ~60/100) awaiting ground truth.',
  },
};

export const SimulatorControlPanel: React.FC<SimulatorControlPanelProps> = ({
  status,
  onStatusChange,
  onTelemetryGenerated,
  isApiOffline = false,
}) => {
  const [selectedScenario, setSelectedScenario] = useState<SimulatorScenario>(
    (status?.scenario as SimulatorScenario) || 'normal'
  );
  const [boundedCount, setBoundedCount] = useState<number>(10);
  const [actionLoading, setActionLoading] = useState<boolean>(false);
  const [panelError, setPanelError] = useState<string | null>(null);
  const [latestStep, setLatestStep] = useState<SimulatorStepResult | null>(null);
  const [isExpanded, setIsExpanded] = useState<boolean>(true);

  const isRunning = status?.running || false;

  const handleStep = async () => {
    setActionLoading(true);
    setPanelError(null);
    try {
      const result = await api.stepSimulator({ scenario: selectedScenario });
      setLatestStep(result);
      const updatedStatus = await api.getSimulatorStatus();
      onStatusChange(updatedStatus);
      if (onTelemetryGenerated) {
        onTelemetryGenerated();
      }
    } catch (err: any) {
      setPanelError(err?.message || 'Failed to execute single simulation step');
    } finally {
      setActionLoading(false);
    }
  };

  const handleStart = async (count?: number) => {
    setActionLoading(true);
    setPanelError(null);
    try {
      const updatedStatus = await api.startSimulator({
        scenario: selectedScenario,
        interval_s: 1.5,
        count: count ?? boundedCount,
      });
      onStatusChange(updatedStatus);
      if (onTelemetryGenerated) {
        onTelemetryGenerated();
      }
    } catch (err: any) {
      setPanelError(err?.message || 'Failed to start simulator');
    } finally {
      setActionLoading(false);
    }
  };

  const handleStop = async () => {
    setActionLoading(true);
    setPanelError(null);
    try {
      const updatedStatus = await api.stopSimulator();
      onStatusChange(updatedStatus);
      if (onTelemetryGenerated) {
        onTelemetryGenerated();
      }
    } catch (err: any) {
      setPanelError(err?.message || 'Failed to stop simulator');
    } finally {
      setActionLoading(false);
    }
  };

  const handleReset = async () => {
    setActionLoading(true);
    setPanelError(null);
    try {
      const updatedStatus = await api.resetSimulator();
      setLatestStep(null);
      onStatusChange(updatedStatus);
      if (onTelemetryGenerated) {
        onTelemetryGenerated();
      }
    } catch (err: any) {
      setPanelError(err?.message || 'Failed to reset simulator state');
    } finally {
      setActionLoading(false);
    }
  };

  return (
    <div
      style={{
        backgroundColor: 'var(--surface)',
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius-sm)',
        overflow: 'hidden',
        boxShadow: 'var(--shadow-sm)',
        transition: 'border-color var(--transition-fast)',
      }}
    >
      {/* Header bar */}
      <div
        style={{
          padding: 'var(--space-3) var(--space-4)',
          backgroundColor: 'var(--surface-alt)',
          borderBottom: isExpanded ? '1px solid var(--border)' : 'none',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 'var(--space-3)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              width: '28px',
              height: '28px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: isRunning ? 'var(--healthy-bg)' : 'var(--surface)',
              border: `1px solid ${isRunning ? 'var(--healthy-border)' : 'var(--border)'}`,
              color: isRunning ? 'var(--healthy)' : 'var(--accent)',
            }}
          >
            <Activity size={16} />
          </div>

          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span style={{ fontSize: 'var(--text-sm)', fontWeight: 700, color: 'var(--text-primary)' }}>
                Sensor Simulator & Fault-Trace Testbed
              </span>
              <span
                style={{
                  fontSize: '10px',
                  fontWeight: 700,
                  letterSpacing: '0.04em',
                  textTransform: 'uppercase',
                  padding: '2px 6px',
                  borderRadius: 'var(--radius-xs)',
                  backgroundColor: 'var(--warning-bg)',
                  color: 'var(--warning)',
                  border: '1px solid var(--warning-border)',
                }}
              >
                Hardware-Free Mode
              </span>
              {isRunning && (
                <span
                  style={{
                    fontSize: '10px',
                    fontWeight: 700,
                    textTransform: 'uppercase',
                    padding: '2px 6px',
                    borderRadius: 'var(--radius-xs)',
                    backgroundColor: 'var(--healthy-bg)',
                    color: 'var(--healthy)',
                    border: '1px solid var(--healthy-border)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '4px',
                  }}
                >
                  <span
                    style={{
                      width: '6px',
                      height: '6px',
                      borderRadius: '50%',
                      backgroundColor: 'var(--healthy)',
                      display: 'inline-block',
                    }}
                  />
                  Streaming
                </span>
              )}
            </div>
            <p style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-secondary)', margin: 0 }}>
              Routes simulated dual-DS18B20 packets to{' '}
              <code className="mono" style={{ color: 'var(--accent)', fontWeight: 600 }}>
                {status?.node_id || 'sim-node-01'}
              </code>{' '}
              through the reliability pipeline without hardware.
            </p>
          </div>
        </div>

        {/* Toggle Expand */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
          <button
            onClick={() => setIsExpanded(!isExpanded)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '4px',
              padding: '4px 8px',
              borderRadius: 'var(--radius-xs)',
              border: '1px solid var(--border)',
              backgroundColor: 'var(--surface)',
              color: 'var(--text-secondary)',
              fontSize: 'var(--text-xs)',
              cursor: 'pointer',
            }}
          >
            {isExpanded ? (
              <>
                <span>Hide Controls</span>
                <ChevronUp size={14} />
              </>
            ) : (
              <>
                <span>Show Controls</span>
                <ChevronDown size={14} />
              </>
            )}
          </button>
        </div>
      </div>

      {/* Main Body */}
      {isExpanded && (
        <div
          style={{
            padding: 'var(--space-4)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          {/* Offline Warning Banner */}
          {isApiOffline && (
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
              <AlertTriangle size={15} />
              <span>
                <strong>Backend API Offline:</strong> Simulator controls disabled until FastAPI is reachable at http://127.0.0.1:8000.
              </span>
            </div>
          )}

          {/* Action Error Message */}
          {panelError && (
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
              <AlertTriangle size={15} />
              <span>{panelError}</span>
            </div>
          )}

          {/* Controls Row */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
              gap: 'var(--space-4)',
              alignItems: 'start',
            }}
          >
            {/* Scenario Picker */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <label
                style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--text-secondary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                }}
              >
                1. Select Fault Scenario
              </label>

              <select
                value={selectedScenario}
                disabled={isApiOffline || isRunning || actionLoading}
                onChange={(e) => setSelectedScenario(e.target.value as SimulatorScenario)}
                style={{
                  padding: '7px 10px',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--border)',
                  backgroundColor: 'var(--surface-alt)',
                  color: 'var(--text-primary)',
                  fontSize: 'var(--text-sm)',
                  fontWeight: 600,
                  cursor: isRunning ? 'not-allowed' : 'pointer',
                }}
              >
                <option value="normal">Normal (Close Agreement ±0.2°C)</option>
                <option value="drift">Drift (Gradual Sensor 1 Divergence +0.40°C/step)</option>
                <option value="flatline">Flatline (Frozen Sensor 1 @ 25°C vs Dynamic S2)</option>
                <option value="missing">Missing Data (Seq Gaps & -127°C Disconnects)</option>
                <option value="disagreement">Disagreement (Immediate 5.5°C Divergence)</option>
              </select>

              <div
                style={{
                  fontSize: 'var(--text-2xs)',
                  color: 'var(--text-secondary)',
                  lineHeight: 1.4,
                  backgroundColor: 'var(--surface-alt)',
                  padding: '6px 10px',
                  borderRadius: 'var(--radius-xs)',
                  border: '1px solid var(--border)',
                }}
              >
                <strong>{SCENARIO_DESCRIPTIONS[selectedScenario].title}:</strong>{' '}
                {SCENARIO_DESCRIPTIONS[selectedScenario].desc}
                <div style={{ color: 'var(--accent)', marginTop: '2px', fontWeight: 600 }}>
                  {SCENARIO_DESCRIPTIONS[selectedScenario].expected}
                </div>
              </div>
            </div>

            {/* Execution Controls */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <label
                style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--text-secondary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.04em',
                }}
              >
                2. Execute Diagnostic Actions
              </label>

              <div style={{ display: 'flex', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
                {/* Single Step */}
                <button
                  onClick={handleStep}
                  disabled={isApiOffline || isRunning || actionLoading}
                  title="Generate exactly 1 sample and evaluate reliability immediately"
                  style={{
                    padding: '7px 12px',
                    borderRadius: 'var(--radius-xs)',
                    border: '1px solid var(--accent)',
                    backgroundColor: 'var(--accent)',
                    color: '#ffffff',
                    fontSize: 'var(--text-xs)',
                    fontWeight: 600,
                    cursor: isApiOffline || isRunning || actionLoading ? 'not-allowed' : 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    opacity: isApiOffline || isRunning || actionLoading ? 0.6 : 1,
                  }}
                >
                  <Zap size={14} />
                  <span>Step 1x Reading</span>
                </button>

                {/* Bounded Run */}
                {!isRunning ? (
                  <button
                    onClick={() => handleStart(boundedCount)}
                    disabled={isApiOffline || actionLoading}
                    title={`Run bounded stream of ${boundedCount} samples spaced 1.5s apart`}
                    style={{
                      padding: '7px 12px',
                      borderRadius: 'var(--radius-xs)',
                      border: '1px solid var(--border)',
                      backgroundColor: 'var(--surface-alt)',
                      color: 'var(--text-primary)',
                      fontSize: 'var(--text-xs)',
                      fontWeight: 600,
                      cursor: isApiOffline || actionLoading ? 'not-allowed' : 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '6px',
                    }}
                  >
                    <FastForward size={14} style={{ color: 'var(--accent)' }} />
                    <span>Run Bounded ({boundedCount}x)</span>
                  </button>
                ) : (
                  <button
                    onClick={handleStop}
                    disabled={actionLoading}
                    style={{
                      padding: '7px 12px',
                      borderRadius: 'var(--radius-xs)',
                      border: '1px solid var(--fault-border)',
                      backgroundColor: 'var(--fault-bg)',
                      color: 'var(--fault)',
                      fontSize: 'var(--text-xs)',
                      fontWeight: 600,
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '6px',
                    }}
                  >
                    <Square size={14} />
                    <span>Stop Stream</span>
                  </button>
                )}

                {/* Reset State */}
                <button
                  onClick={handleReset}
                  disabled={isApiOffline || isRunning || actionLoading}
                  title="Reset simulator sequence counters and accumulators"
                  style={{
                    padding: '7px 10px',
                    borderRadius: 'var(--radius-xs)',
                    border: '1px solid var(--border)',
                    backgroundColor: 'var(--surface)',
                    color: 'var(--text-muted)',
                    fontSize: 'var(--text-xs)',
                    cursor: isApiOffline || isRunning || actionLoading ? 'not-allowed' : 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '4px',
                  }}
                >
                  <RotateCcw size={13} />
                  <span>Reset</span>
                </button>
              </div>

              {/* Bounded Count Selector */}
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginTop: '2px' }}>
                <span style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)' }}>
                  Bounded sample count:
                </span>
                {[5, 10, 15, 25].map((cnt) => (
                  <button
                    key={cnt}
                    onClick={() => setBoundedCount(cnt)}
                    disabled={isRunning}
                    style={{
                      padding: '2px 6px',
                      borderRadius: 'var(--radius-2xs)',
                      border: '1px solid var(--border)',
                      backgroundColor: boundedCount === cnt ? 'var(--accent)' : 'var(--surface-alt)',
                      color: boundedCount === cnt ? '#ffffff' : 'var(--text-secondary)',
                      fontSize: '11px',
                      fontWeight: boundedCount === cnt ? 700 : 500,
                      cursor: isRunning ? 'not-allowed' : 'pointer',
                    }}
                  >
                    {cnt}
                  </button>
                ))}
              </div>
            </div>

            {/* Live Status Indicators */}
            <div
              style={{
                backgroundColor: 'var(--surface-alt)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-xs)',
                padding: 'var(--space-3)',
                display: 'flex',
                flexDirection: 'column',
                gap: '6px',
                fontSize: 'var(--text-xs)',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: 'var(--text-muted)' }}>Simulator Status:</span>
                <span
                  style={{
                    fontWeight: 700,
                    color: isRunning ? 'var(--healthy)' : 'var(--text-secondary)',
                  }}
                >
                  {isRunning ? 'RUNNING (STREAMING)' : 'IDLE / READY'}
                </span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: 'var(--text-muted)' }}>Active Scenario:</span>
                <span className="mono" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                  {status?.scenario ? status.scenario.toUpperCase() : selectedScenario.toUpperCase()}
                </span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: 'var(--text-muted)' }}>Target Node ID:</span>
                <span className="mono" style={{ color: 'var(--accent)', fontWeight: 600 }}>
                  {status?.node_id || 'sim-node-01'}
                </span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: 'var(--text-muted)' }}>Step Count / Seq:</span>
                <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                  #{status?.step_count ?? 0} steps · Seq #{status?.seq ?? 0}
                </span>
              </div>
            </div>
          </div>

          {/* Latest Diagnostic Step Feedback Drawer */}
          {latestStep && (
            <div
              style={{
                backgroundColor: 'var(--surface-alt)',
                border: '1px solid var(--accent)',
                borderRadius: 'var(--radius-xs)',
                padding: 'var(--space-3)',
                display: 'flex',
                flexDirection: 'column',
                gap: '8px',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <ReliabilityBadge
                    decision={latestStep.assessment.decision}
                    score={latestStep.assessment.reliability_score}
                    size="sm"
                  />
                  <span style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-primary)' }}>
                    {latestStep.assessment.primary_reason}
                  </span>
                </div>

                <div className="mono" style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)' }}>
                  Trace: Msg #{latestStep.message_id} · Seq #{latestStep.payload.seq} ·{' '}
                  S1: {latestStep.payload.sensor_1_c?.toFixed(1)}°C (
                  {latestStep.payload.sensor_1_valid ? 'valid' : 'invalid'}) ·{' '}
                  S2: {latestStep.payload.sensor_2_c?.toFixed(1)}°C (
                  {latestStep.payload.sensor_2_valid ? 'valid' : 'invalid'})
                </div>
              </div>

              {latestStep.assessment.reasons && latestStep.assessment.reasons.length > 0 && (
                <div style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-secondary)', paddingLeft: '14px' }}>
                  <ul style={{ margin: 0, paddingLeft: '14px' }}>
                    {latestStep.assessment.reasons.map((r: string, idx: number) => (
                      <li key={idx}>{r}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
