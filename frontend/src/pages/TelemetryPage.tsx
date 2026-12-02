import React, { useState } from 'react';
import { Activity, AlertTriangle, Filter } from 'lucide-react';
import { TimeSeriesChart } from '../components/charts/TimeSeriesChart';
import { LoadingSkeleton } from '../components/common/LoadingSkeleton';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import type { DeviceSummary, TelemetryPoint, TelemetrySourceFilter } from '../types';

interface TelemetryPageProps {
  telemetry: TelemetryPoint[];
  devices: DeviceSummary[];
  selectedNodeId?: string;
  onSelectNode: (nodeId?: string) => void;
  sourceFilter?: TelemetrySourceFilter;
  onSourceFilterChange?: (source: TelemetrySourceFilter) => void;
  limit: number;
  onLimitChange: (limit: number) => void;
  loading: boolean;
  error: string | null;
  isOffline?: boolean;
  onRetry: () => void;
}

export const TelemetryPage: React.FC<TelemetryPageProps> = ({
  telemetry,
  devices,
  selectedNodeId,
  onSelectNode,
  sourceFilter = 'all',
  onSourceFilterChange,
  limit,
  onLimitChange,
  loading,
  error,
  isOffline = false,
  onRetry,
}) => {
  const [showDifference, setShowDifference] = useState(true);

  if (loading && telemetry.length === 0) {
    return <LoadingSkeleton height={300} />;
  }

  if ((isOffline || error) && telemetry.length === 0) {
    return (
      <ErrorState
        title={isOffline ? 'Backend Service Offline' : 'Unable to load telemetry'}
        error={error || 'Cannot retrieve telemetry series from the TRUSTLOOP API.'}
        onRetry={onRetry}
      />
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Page Header and Controls */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--space-4)',
        }}
      >
        <div>
          <h1 style={{ fontSize: 'var(--text-lg)', fontWeight: 700, color: 'var(--text-primary)' }}>
            High-Resolution Telemetry & Sensor Concordance
          </h1>
          <p style={{ fontSize: 'var(--text-sm)', color: 'var(--text-secondary)' }}>
            Dual DS18B20 continuous temperature series, rate of change, and packet arrival continuity.
          </p>
        </div>

        {/* Filter Controls */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
          {/* Node Filter */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <Filter size={14} style={{ color: 'var(--text-muted)' }} />
            <select
              value={selectedNodeId || ''}
              onChange={(e) => onSelectNode(e.target.value || undefined)}
              style={{
                padding: '5px 10px',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--border)',
                backgroundColor: 'var(--surface)',
                color: 'var(--text-primary)',
                fontSize: 'var(--text-xs)',
              }}
            >
              <option value="">All Observed Nodes</option>
              {devices.map((d) => (
                <option key={d.node_id} value={d.node_id}>
                  {d.node_id} ({d.is_online ? 'Online' : 'Offline'}{d.is_simulated ? ' · Sim' : ''})
                </option>
              ))}
            </select>
          </div>

          {/* Source Filter */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)' }}>Source:</span>
            <select
              value={sourceFilter}
              onChange={(e) => onSourceFilterChange && onSourceFilterChange(e.target.value as TelemetrySourceFilter)}
              style={{
                padding: '5px 8px',
                borderRadius: 'var(--radius-sm)',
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

          {/* Sample Count Limit */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            {[50, 100, 250, 500].map((l) => (
              <button
                key={l}
                onClick={() => onLimitChange(l)}
                style={{
                  padding: '4px 8px',
                  borderRadius: 'var(--radius-xs)',
                  border: '1px solid var(--border)',
                  backgroundColor: limit === l ? 'var(--surface-active)' : 'var(--surface)',
                  color: limit === l ? 'var(--accent)' : 'var(--text-secondary)',
                  fontWeight: limit === l ? 700 : 500,
                  fontSize: 'var(--text-xs)',
                }}
              >
                {l}
              </button>
            ))}
          </div>

          {/* Differential Toggle */}
          <button
            onClick={() => setShowDifference(!showDifference)}
            style={{
              padding: '5px 10px',
              borderRadius: 'var(--radius-sm)',
              border: `1px solid ${showDifference ? 'var(--chart-diff)' : 'var(--border)'}`,
              backgroundColor: 'var(--surface)',
              color: showDifference ? 'var(--chart-diff)' : 'var(--text-muted)',
              fontSize: 'var(--text-xs)',
              fontWeight: 600,
            }}
          >
            {showDifference ? 'Hide ΔT' : 'Show ΔT'}
          </button>
        </div>
      </div>

      {/* Offline Stale Warning Banner */}
      {isOffline && telemetry.length > 0 && (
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
            <strong>Backend Offline:</strong> Displaying cached telemetry buffer. Real-time updates paused.
          </span>
        </div>
      )}

      {/* Main Chart Card */}
      <TimeSeriesChart data={telemetry} height={320} showDifference={showDifference} />

      {/* Telemetry Point Stream Log */}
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
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Activity size={15} style={{ color: 'var(--accent)' }} />
            <h2 style={{ fontSize: 'var(--text-sm)', fontWeight: 600, color: 'var(--text-primary)' }}>
              Chronological Sample Stream
            </h2>
          </div>
          <span style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)' }}>
            Showing {telemetry.length} samples
          </span>
        </div>

        {telemetry.length === 0 ? (
          <EmptyState
            title="No Telemetry Data"
            message={
              selectedNodeId
                ? `No telemetry points recorded for node "${selectedNodeId}". Try selecting "All Observed Nodes".`
                : 'No sensor messages recorded. Telemetry will appear when devices or the simulator stream packets.'
            }
          />
        ) : (
          <div style={{ overflowX: 'auto', maxHeight: '420px' }}>
            <table>
              <thead>
                <tr
                  style={{
                    borderBottom: '1px solid var(--border)',
                    backgroundColor: 'var(--surface-alt)',
                    fontSize: 'var(--text-xs)',
                    color: 'var(--text-muted)',
                    textAlign: 'left',
                    position: 'sticky',
                    top: 0,
                    zIndex: 1,
                  }}
                >
                  <th style={{ padding: '8px 12px' }}>ID</th>
                  <th style={{ padding: '8px 12px' }}>Timestamp (UTC)</th>
                  <th style={{ padding: '8px 12px' }}>Node</th>
                  <th style={{ padding: '8px 12px' }}>Seq #</th>
                  <th style={{ padding: '8px 12px' }}>Uptime (ms)</th>
                  <th style={{ padding: '8px 12px' }}>Sensor 1 (°C)</th>
                  <th style={{ padding: '8px 12px' }}>Sensor 2 (°C)</th>
                  <th style={{ padding: '8px 12px' }}>Sensor 3 (°C)</th>
                  <th style={{ padding: '8px 12px' }}>Diff (ΔT)</th>
                  <th style={{ padding: '8px 12px' }}>Integrity</th>
                </tr>
              </thead>
              <tbody>
                {telemetry.slice().reverse().map((pt) => (
                  <tr
                    key={pt.id}
                    style={{
                      borderBottom: '1px solid var(--border)',
                      fontSize: 'var(--text-xs)',
                    }}
                    onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = 'var(--surface-hover)')}
                    onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = 'transparent')}
                  >
                    <td className="mono" style={{ padding: '8px 12px', color: 'var(--text-muted)' }}>
                      #{pt.id}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px', whiteSpace: 'nowrap' }}>
                      {new Date(pt.received_at).toLocaleTimeString([], { hour12: false })}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px', fontWeight: 600 }}>
                      {pt.node_id || 'UNKNOWN'}
                      {pt.is_simulated && (
                        <span
                          style={{
                            marginLeft: '6px',
                            fontSize: '10px',
                            fontWeight: 700,
                            padding: '1px 5px',
                            borderRadius: 'var(--radius-xs)',
                            backgroundColor: 'var(--warning-bg)',
                            color: 'var(--warning)',
                            border: '1px solid var(--warning-border)',
                          }}
                        >
                          SIM
                        </span>
                      )}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px' }}>
                      {pt.sequence_number ?? '—'}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px' }}>
                      {pt.uptime_ms !== null && pt.uptime_ms !== undefined
                        ? `${(pt.uptime_ms / 1000).toFixed(1)}s`
                        : '—'}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px', color: 'var(--chart-sensor1)' }}>
                      {pt.sensor_1_c !== null && pt.sensor_1_c !== undefined
                        ? `${pt.sensor_1_c.toFixed(2)}°C`
                        : 'N/A'}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px', color: 'var(--chart-sensor2)' }}>
                      {pt.sensor_2_c !== null && pt.sensor_2_c !== undefined
                        ? `${pt.sensor_2_c.toFixed(2)}°C`
                        : 'N/A'}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px', color: 'var(--chart-sensor3)' }}>
                      {pt.sensor_3_c !== null && pt.sensor_3_c !== undefined
                        ? `${pt.sensor_3_c.toFixed(2)}°C`
                        : '—'}
                    </td>
                    <td className="mono" style={{ padding: '8px 12px' }}>
                      {pt.temp_diff_c !== null && pt.temp_diff_c !== undefined
                        ? `${pt.temp_diff_c.toFixed(2)}°C`
                        : '—'}
                    </td>
                    <td style={{ padding: '8px 12px' }}>
                      {pt.is_valid_reading ? (
                        <span
                          style={{
                            color: 'var(--healthy)',
                            backgroundColor: 'var(--healthy-bg)',
                            border: '1px solid var(--healthy-border)',
                            fontSize: 'var(--text-2xs)',
                            fontWeight: 700,
                            padding: '1px 6px',
                            borderRadius: 'var(--radius-xs)',
                          }}
                        >
                          VALID
                        </span>
                      ) : (
                        <span
                          style={{
                            color: 'var(--fault)',
                            backgroundColor: 'var(--fault-bg)',
                            border: '1px solid var(--fault-border)',
                            fontSize: 'var(--text-2xs)',
                            fontWeight: 700,
                            padding: '1px 6px',
                            borderRadius: 'var(--radius-xs)',
                          }}
                        >
                          {pt.validation_status || 'INVALID'}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
