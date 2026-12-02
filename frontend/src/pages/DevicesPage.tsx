import React, { useEffect, useState } from 'react';
import { AlertTriangle, Cpu, Info, X } from 'lucide-react';
import { StatusIndicator } from '../components/common/StatusIndicator';
import { ReliabilityBadge } from '../components/reliability/ReliabilityBadge';
import { LoadingSkeleton } from '../components/common/LoadingSkeleton';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import type { DeviceSummary } from '../types';

interface DevicesPageProps {
  devices: DeviceSummary[];
  loading: boolean;
  error: string | null;
  isOffline?: boolean;
  onRetry: () => void;
  onSelectDeviceForTelemetry: (nodeId: string) => void;
}

export const DevicesPage: React.FC<DevicesPageProps> = ({
  devices,
  loading,
  error,
  isOffline = false,
  onRetry,
  onSelectDeviceForTelemetry,
}) => {
  const [selectedDevice, setSelectedDevice] = useState<DeviceSummary | null>(null);

  // Close drawer on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelectedDevice(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  if (loading && devices.length === 0) {
    return <LoadingSkeleton height={50} lines={5} />;
  }

  if ((isOffline || error) && devices.length === 0) {
    return (
      <ErrorState
        title={isOffline ? 'Backend Service Offline' : 'Unable to load device inventory'}
        error={error || 'Cannot retrieve connected devices from the TRUSTLOOP API.'}
        onRetry={onRetry}
      />
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Header and Freshness Rule Documentation */}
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
            Device Inventory & Telemetry Health
          </h1>
          <p style={{ fontSize: 'var(--text-sm)', color: 'var(--text-secondary)' }}>
            All observed sensor nodes with dual DS18B20 configurations and connection states.
          </p>
        </div>

        {/* Freshness Policy Pill */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            padding: '6px 12px',
            borderRadius: 'var(--radius-sm)',
            fontSize: 'var(--text-xs)',
            color: 'var(--text-secondary)',
          }}
        >
          <Info size={14} style={{ color: 'var(--text-muted)' }} />
          <span>
            <strong>Freshness Policy:</strong> Node marked <em>Online</em> only if telemetry received within 60s.
          </span>
        </div>
      </div>

      {/* Offline Stale Warning if cached devices exist */}
      {isOffline && devices.length > 0 && (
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
            <strong>Backend Offline:</strong> Displaying cached device state from last active session.
          </span>
        </div>
      )}

      {/* Main Table and Detail Drawer Container */}
      <div
        style={{
          display: 'flex',
          gap: 'var(--space-5)',
          position: 'relative',
          flexWrap: 'wrap',
        }}
      >
        {/* Device Table */}
        <div
          style={{
            flex: 1,
            minWidth: '320px',
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            overflow: 'hidden',
          }}
        >
          {devices.length === 0 ? (
            <EmptyState
              title="No IoT Nodes Discovered"
              message="No telemetry records found. When an ESP32 or the simulator publishes to trustloop/+/raw, devices will populate here automatically."
            />
          ) : (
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
                    <th style={{ padding: '10px 14px' }}>Node ID</th>
                    <th style={{ padding: '10px 14px' }}>Connection State</th>
                    <th style={{ padding: '10px 14px' }}>Last Telemetry</th>
                    <th style={{ padding: '10px 14px' }}>Sensor 1 (°C)</th>
                    <th style={{ padding: '10px 14px' }}>Sensor 2 (°C)</th>
                    <th style={{ padding: '10px 14px' }}>Sensor 3 (°C)</th>
                    <th style={{ padding: '10px 14px' }}>Diff (ΔT)</th>
                    <th style={{ padding: '10px 14px' }}>Reliability</th>
                    <th style={{ padding: '10px 14px', textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {devices.map((dev) => {
                    const isSelected = selectedDevice?.node_id === dev.node_id;
                    return (
                      <tr
                        key={dev.node_id}
                        onClick={() => setSelectedDevice(dev)}
                        style={{
                          borderBottom: '1px solid var(--border)',
                          fontSize: 'var(--text-xs)',
                          backgroundColor: isSelected ? 'var(--surface-active)' : 'transparent',
                          cursor: 'pointer',
                          transition: 'background var(--transition-fast)',
                        }}
                        onMouseEnter={(e) => {
                          if (!isSelected) e.currentTarget.style.backgroundColor = 'var(--surface-hover)';
                        }}
                        onMouseLeave={(e) => {
                          if (!isSelected) e.currentTarget.style.backgroundColor = 'transparent';
                        }}
                      >
                        <td className="mono" style={{ padding: '10px 14px', fontWeight: 600 }}>
                          {dev.node_id}
                          {dev.is_simulated && (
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
                              SIMULATED
                            </span>
                          )}
                        </td>
                        <td style={{ padding: '10px 14px' }}>
                          <StatusIndicator
                            status={dev.is_online ? 'healthy' : 'offline'}
                            label={
                              dev.is_online
                                ? 'ONLINE'
                                : dev.seconds_since_seen !== null
                                ? `OFFLINE (${(dev.seconds_since_seen / 60).toFixed(0)}m ago)`
                                : 'OFFLINE'
                            }
                            size="sm"
                          />
                        </td>
                        <td className="mono" style={{ padding: '10px 14px', color: 'var(--text-secondary)' }}>
                          {dev.last_seen_at
                            ? new Date(dev.last_seen_at).toLocaleTimeString([], { hour12: false })
                            : 'N/A'}
                        </td>
                        <td className="mono" style={{ padding: '10px 14px' }}>
                          {dev.sensor_1_c !== null ? `${dev.sensor_1_c.toFixed(2)}°C` : 'N/A'}{' '}
                          {dev.sensor_1_valid === false && (
                            <span style={{ color: 'var(--fault)', fontWeight: 600 }} title="Sensor 1 reported invalid">
                              (ERR)
                            </span>
                          )}
                        </td>
                        <td className="mono" style={{ padding: '10px 14px' }}>
                          {dev.sensor_2_c !== null ? `${dev.sensor_2_c.toFixed(2)}°C` : 'N/A'}{' '}
                          {dev.sensor_2_valid === false && (
                            <span style={{ color: 'var(--fault)', fontWeight: 600 }} title="Sensor 2 reported invalid">
                              (ERR)
                            </span>
                          )}
                        </td>
                        <td className="mono" style={{ padding: '10px 14px' }}>
                          {dev.sensor_3_c !== null && dev.sensor_3_c !== undefined
                            ? `${dev.sensor_3_c.toFixed(2)}°C`
                            : '—'}{' '}
                          {dev.sensor_3_valid === false && (
                            <span style={{ color: 'var(--fault)', fontWeight: 600 }} title="Sensor 3 reported invalid">
                              (ERR)
                            </span>
                          )}
                        </td>
                        <td className="mono" style={{ padding: '10px 14px' }}>
                          {dev.temp_diff_c !== null ? (
                            <span style={{ color: dev.temp_diff_c > 2.0 ? 'var(--warning)' : 'inherit' }}>
                              {dev.temp_diff_c.toFixed(2)}°C
                            </span>
                          ) : (
                            'N/A'
                          )}
                        </td>
                        <td style={{ padding: '10px 14px' }}>
                          <ReliabilityBadge decision={dev.latest_decision} score={dev.latest_reliability_score} size="sm" />
                        </td>
                        <td style={{ padding: '10px 14px', textAlign: 'right' }}>
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              onSelectDeviceForTelemetry(dev.node_id);
                            }}
                            style={{
                              fontSize: 'var(--text-xs)',
                              color: 'var(--accent)',
                              fontWeight: 600,
                              padding: '2px 8px',
                              borderRadius: 'var(--radius-xs)',
                              border: '1px solid var(--border)',
                              backgroundColor: 'var(--surface-alt)',
                            }}
                          >
                            Chart &rarr;
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Node Inspection Drawer */}
        {selectedDevice && (
          <div
            style={{
              width: '320px',
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-sm)',
              padding: 'var(--space-4)',
              display: 'flex',
              flexDirection: 'column',
              gap: 'var(--space-4)',
              flexShrink: 0,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Cpu size={16} style={{ color: 'var(--accent)' }} />
                <h3 className="mono" style={{ fontSize: 'var(--text-sm)', fontWeight: 700 }}>
                  {selectedDevice.node_id}
                </h3>
              </div>
              <button
                onClick={() => setSelectedDevice(null)}
                title="Close drawer (Esc)"
                aria-label="Close drawer"
                style={{ color: 'var(--text-muted)', padding: '2px' }}
              >
                <X size={16} />
              </button>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
              <span style={{ fontSize: 'var(--text-2xs)', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 600 }}>
                Diagnostic Snapshot
              </span>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Status:</span>
                <StatusIndicator
                  status={selectedDevice.is_online ? 'healthy' : 'offline'}
                  label={selectedDevice.is_online ? 'Online' : 'Offline'}
                  size="sm"
                />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Latest Decision:</span>
                <ReliabilityBadge decision={selectedDevice.latest_decision} score={selectedDevice.latest_reliability_score} size="sm" />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Latest Sequence:</span>
                <span className="mono">{selectedDevice.latest_seq ?? 'N/A'}</span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Uptime:</span>
                <span className="mono">
                  {selectedDevice.latest_uptime_ms !== null
                    ? `${(selectedDevice.latest_uptime_ms / 1000).toFixed(1)}s`
                    : 'N/A'}
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Total Packets:</span>
                <span className="mono">{selectedDevice.total_messages}</span>
              </div>
              {selectedDevice.is_simulated && (
                <div
                  style={{
                    backgroundColor: 'var(--warning-bg)',
                    border: '1px solid var(--warning-border)',
                    borderRadius: 'var(--radius-xs)',
                    padding: '6px 8px',
                    fontSize: '11px',
                    color: 'var(--warning)',
                    lineHeight: 1.4,
                  }}
                >
                  <strong>Simulated Node:</strong> Telemetry generated by software sensor simulator for fault testing. Does not represent physical hardware.
                </div>
              )}
            </div>

            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 'var(--space-3)' }}>
              <span style={{ fontSize: 'var(--text-2xs)', textTransform: 'uppercase', color: 'var(--text-muted)', fontWeight: 600 }}>
                Sensor Channels
              </span>
              <div style={{ marginTop: '8px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                  <span style={{ color: 'var(--chart-sensor1)' }}>DS18B20 #1:</span>
                  <span className="mono">{selectedDevice.sensor_1_c !== null ? `${selectedDevice.sensor_1_c.toFixed(2)}°C` : 'N/A'}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                  <span style={{ color: 'var(--chart-sensor2)' }}>DS18B20 #2:</span>
                  <span className="mono">{selectedDevice.sensor_2_c !== null ? `${selectedDevice.sensor_2_c.toFixed(2)}°C` : 'N/A'}</span>
                </div>
                {selectedDevice.sensor_3_c !== null && selectedDevice.sensor_3_c !== undefined && (
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)' }}>
                    <span style={{ color: 'var(--chart-sensor3)' }}>DS18B20 #3:</span>
                    <span className="mono">{`${selectedDevice.sensor_3_c.toFixed(2)}°C`}</span>
                  </div>
                )}
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--text-xs)', fontWeight: 600 }}>
                  <span>Concordance ΔT:</span>
                  <span className="mono">{selectedDevice.temp_diff_c !== null ? `${selectedDevice.temp_diff_c.toFixed(2)}°C` : 'N/A'}</span>
                </div>
              </div>
            </div>

            <button
              onClick={() => onSelectDeviceForTelemetry(selectedDevice.node_id)}
              style={{
                marginTop: 'auto',
                width: '100%',
                padding: '8px',
                borderRadius: 'var(--radius-sm)',
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-text)',
                fontWeight: 600,
                fontSize: 'var(--text-xs)',
              }}
            >
              Open Telemetry Graph &rarr;
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
