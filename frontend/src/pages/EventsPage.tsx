import React, { useEffect, useState } from 'react';
import { AlertTriangle, Code, Filter, History, Search, X } from 'lucide-react';
import { ReliabilityBadge } from '../components/reliability/ReliabilityBadge';
import { LoadingSkeleton } from '../components/common/LoadingSkeleton';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorState } from '../components/common/ErrorState';
import type { EventHistoryItem, TelemetrySourceFilter } from '../types';

interface EventsPageProps {
  events: EventHistoryItem[];
  search: string;
  onSearchChange: (search: string) => void;
  selectedStatus?: string;
  onStatusChange: (status?: string) => void;
  selectedDecision?: string;
  onDecisionChange: (decision?: string) => void;
  sourceFilter?: TelemetrySourceFilter;
  onSourceFilterChange?: (source: TelemetrySourceFilter) => void;
  loading: boolean;
  error: string | null;
  isOffline?: boolean;
  onRetry: () => void;
}

export const EventsPage: React.FC<EventsPageProps> = ({
  events,
  search,
  onSearchChange,
  selectedStatus,
  onStatusChange,
  selectedDecision,
  onDecisionChange,
  sourceFilter = 'all',
  onSourceFilterChange,
  loading,
  error,
  isOffline = false,
  onRetry,
}) => {
  const [selectedEvent, setSelectedEvent] = useState<EventHistoryItem | null>(null);

  // Close inspector on Escape
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelectedEvent(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  if (loading && events.length === 0) {
    return <LoadingSkeleton height={45} lines={6} />;
  }

  if ((isOffline || error) && events.length === 0) {
    return (
      <ErrorState
        title={isOffline ? 'Backend Service Offline' : 'Unable to load event history'}
        error={error || 'Cannot retrieve raw event log from the TRUSTLOOP API.'}
        onRetry={onRetry}
      />
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)' }}>
      {/* Header and Filter Controls */}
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
            Raw Telemetry Log & Incident Audit History
          </h1>
          <p style={{ fontSize: 'var(--text-sm)', color: 'var(--text-secondary)' }}>
            Complete SQLite event record preserving raw MQTT payloads and diagnostic validation status.
          </p>
        </div>

        {/* Filter Controls Bar */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flexWrap: 'wrap' }}>
          {/* Search Box */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-sm)',
              padding: '4px 8px',
            }}
          >
            <Search size={14} style={{ color: 'var(--text-muted)' }} />
            <input
              type="text"
              placeholder="Search reason or payload..."
              value={search}
              onChange={(e) => onSearchChange(e.target.value)}
              style={{
                border: 'none',
                background: 'none',
                outline: 'none',
                fontSize: 'var(--text-xs)',
                width: '180px',
              }}
            />
          </div>

          {/* Validation Status Filter */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <Filter size={13} style={{ color: 'var(--text-muted)' }} />
            <select
              value={selectedStatus || ''}
              onChange={(e) => onStatusChange(e.target.value || undefined)}
              style={{
                padding: '5px 8px',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--border)',
                backgroundColor: 'var(--surface)',
                color: 'var(--text-primary)',
                fontSize: 'var(--text-xs)',
              }}
            >
              <option value="">All Validation Statuses</option>
              <option value="VALID">VALID</option>
              <option value="WARNING">WARNING</option>
              <option value="INVALID">INVALID</option>
            </select>
          </div>

          {/* Decision Filter */}
          <select
            value={selectedDecision || ''}
            onChange={(e) => onDecisionChange(e.target.value || undefined)}
            style={{
              padding: '5px 8px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--border)',
              backgroundColor: 'var(--surface)',
              color: 'var(--text-primary)',
              fontSize: 'var(--text-xs)',
            }}
          >
            <option value="">All Decisions</option>
            <option value="NORMAL">NORMAL</option>
            <option value="REAL EVENT">REAL EVENT</option>
            <option value="SENSOR FAULT">SENSOR FAULT</option>
            <option value="UNCERTAIN">UNCERTAIN</option>
          </select>

          {/* Source Filter */}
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
      </div>

      {/* Offline Alert Banner */}
      {isOffline && events.length > 0 && (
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
            <strong>Backend Offline:</strong> Showing cached event stream. Live ingestion updates paused.
          </span>
        </div>
      )}

      {/* Main Grid: Table & Raw Payload Inspector */}
      <div style={{ display: 'grid', gridTemplateColumns: selectedEvent ? '1fr 380px' : '1fr', gap: 'var(--space-6)' }}>
        {/* Events Table */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            overflow: 'hidden',
          }}
        >
          {events.length === 0 ? (
            <EmptyState
              title="No Matching Events Found"
              message="No records match the current filter query."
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
                    <th style={{ padding: '8px 12px' }}>ID</th>
                    <th style={{ padding: '8px 12px' }}>Received At (UTC)</th>
                    <th style={{ padding: '8px 12px' }}>Node ID</th>
                    <th style={{ padding: '8px 12px' }}>Schema Status</th>
                    <th style={{ padding: '8px 12px' }}>Reliability Decision</th>
                    <th style={{ padding: '8px 12px' }}>Diagnostic Detail</th>
                    <th style={{ padding: '8px 12px', textAlign: 'right' }}>Payload</th>
                  </tr>
                </thead>
                <tbody>
                  {events.map((ev) => {
                    const isSelected = selectedEvent?.id === ev.id;
                    return (
                      <tr
                        key={ev.id}
                        onClick={() => setSelectedEvent(ev)}
                        style={{
                          borderBottom: '1px solid var(--border)',
                          fontSize: 'var(--text-xs)',
                          backgroundColor: isSelected ? 'var(--surface-active)' : 'transparent',
                          cursor: 'pointer',
                        }}
                        onMouseEnter={(e) => {
                          if (!isSelected) e.currentTarget.style.backgroundColor = 'var(--surface-hover)';
                        }}
                        onMouseLeave={(e) => {
                          if (!isSelected) e.currentTarget.style.backgroundColor = 'transparent';
                        }}
                      >
                        <td className="mono" style={{ padding: '8px 12px', color: 'var(--text-muted)' }}>
                          #{ev.id}
                        </td>
                        <td className="mono" style={{ padding: '8px 12px', whiteSpace: 'nowrap' }}>
                          {new Date(ev.received_at).toLocaleTimeString([], { hour12: false })}
                        </td>
                        <td className="mono" style={{ padding: '8px 12px', fontWeight: 600 }}>
                          {ev.node_id || 'UNKNOWN'}
                        </td>
                        <td style={{ padding: '8px 12px' }}>
                          <span
                            style={{
                              fontSize: 'var(--text-2xs)',
                              fontWeight: 700,
                              padding: '2px 6px',
                              borderRadius: 'var(--radius-xs)',
                              backgroundColor:
                                ev.validation_status === 'VALID'
                                  ? 'var(--healthy-bg)'
                                  : ev.validation_status === 'WARNING'
                                  ? 'var(--warning-bg)'
                                  : 'var(--fault-bg)',
                              color:
                                ev.validation_status === 'VALID'
                                  ? 'var(--healthy)'
                                  : ev.validation_status === 'WARNING'
                                  ? 'var(--warning)'
                                  : 'var(--fault)',
                              border: `1px solid ${
                                ev.validation_status === 'VALID'
                                  ? 'var(--healthy-border)'
                                  : ev.validation_status === 'WARNING'
                                  ? 'var(--warning-border)'
                                  : 'var(--fault-border)'
                              }`,
                            }}
                          >
                            {ev.validation_status}
                          </span>
                        </td>
                        <td style={{ padding: '8px 12px' }}>
                          {ev.decision ? (
                            <ReliabilityBadge decision={ev.decision} score={ev.reliability_score} size="sm" />
                          ) : (
                            <span style={{ color: 'var(--text-muted)', fontSize: 'var(--text-2xs)' }}>—</span>
                          )}
                        </td>
                        <td
                          style={{
                            padding: '8px 12px',
                            color: 'var(--text-secondary)',
                            maxWidth: '280px',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {ev.validation_status === 'INVALID' && ev.validation_reason?.toLowerCase().includes('malformed')
                            ? ev.validation_reason
                            : (ev.primary_reason || ev.validation_reason)}
                        </td>
                        <td style={{ padding: '8px 12px', textAlign: 'right' }}>
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedEvent(ev);
                            }}
                            title="Inspect Raw Payload"
                            aria-label="Inspect raw payload"
                            style={{
                              color: 'var(--text-muted)',
                              padding: '2px 6px',
                              borderRadius: 'var(--radius-xs)',
                              border: '1px solid var(--border)',
                              backgroundColor: 'var(--surface-alt)',
                            }}
                          >
                            <Code size={13} />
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

        {/* Raw Payload Inspector Panel */}
        {selectedEvent && (
          <div
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-sm)',
              padding: 'var(--space-4)',
              display: 'flex',
              flexDirection: 'column',
              gap: 'var(--space-4)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <History size={16} style={{ color: 'var(--accent)' }} />
                <h3 style={{ fontSize: 'var(--text-sm)', fontWeight: 700 }}>
                  Raw Message #{selectedEvent.id}
                </h3>
              </div>
              <button
                onClick={() => setSelectedEvent(null)}
                style={{ color: 'var(--text-muted)', display: 'flex', alignItems: 'center', padding: '2px' }}
                title="Close Inspector (Esc)"
                aria-label="Close payload inspector"
              >
                <X size={16} />
              </button>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: 'var(--text-xs)' }}>
              <div>
                <span style={{ color: 'var(--text-muted)' }}>MQTT Topic: </span>
                <span className="mono">{selectedEvent.topic}</span>
              </div>
              <div>
                <span style={{ color: 'var(--text-muted)' }}>Received At: </span>
                <span className="mono">{selectedEvent.received_at}</span>
              </div>
              <div>
                <span style={{ color: 'var(--text-muted)' }}>Validation Status: </span>
                <strong style={{ color: selectedEvent.validation_status === 'VALID' ? 'var(--healthy)' : 'var(--fault)' }}>
                  {selectedEvent.validation_status}
                </strong>
              </div>
              <div>
                <span style={{ color: 'var(--text-muted)' }}>Validation Diagnostic: </span>
                <span>{selectedEvent.validation_reason}</span>
              </div>
              {selectedEvent.decision && (
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Reliability Assessment: </span>
                  <span style={{ fontWeight: 600 }}>{selectedEvent.decision}</span>
                  {selectedEvent.reliability_score !== null && (
                    <span style={{ color: 'var(--text-muted)', marginLeft: '6px' }}>
                      ({selectedEvent.reliability_score}%)
                    </span>
                  )}
                </div>
              )}
              {selectedEvent.primary_reason && selectedEvent.primary_reason !== selectedEvent.validation_reason && (
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Assessment Detail: </span>
                  <span>{selectedEvent.primary_reason}</span>
                </div>
              )}
            </div>

            {/* Raw Payload Display (Safe parsing) */}
            <div>
              <span
                style={{
                  fontSize: 'var(--text-2xs)',
                  textTransform: 'uppercase',
                  color: 'var(--text-muted)',
                  fontWeight: 600,
                  display: 'block',
                  marginBottom: '6px',
                }}
              >
                Raw Byte Payload
              </span>
              <pre
                className="mono"
                style={{
                  backgroundColor: 'var(--canvas)',
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius-xs)',
                  padding: '10px',
                  fontSize: '11px',
                  lineHeight: 1.4,
                  whiteSpace: 'pre-wrap',
                  wordBreak: 'break-all',
                  maxHeight: '260px',
                  overflowY: 'auto',
                  color: 'var(--text-primary)',
                }}
              >
                {(() => {
                  try {
                    const parsed = JSON.parse(selectedEvent.raw_payload);
                    return JSON.stringify(parsed, null, 2);
                  } catch {
                    return selectedEvent.raw_payload;
                  }
                })()}
              </pre>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
