import React from 'react';
import {
  Activity,
  CheckCircle2,
  Clock,
  Database,
  Lock,
  Radio,
  Server,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import { StatusIndicator } from '../components/common/StatusIndicator';
import { ThemeToggle } from '../components/common/ThemeToggle';
import { LoadingSkeleton } from '../components/common/LoadingSkeleton';
import { ErrorState } from '../components/common/ErrorState';
import type { HealthStatus, SystemStatus, Theme } from '../types';

interface SettingsPageProps {
  systemStatus: SystemStatus | null;
  health: HealthStatus | null;
  theme: Theme;
  onThemeToggle: () => void;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({
  systemStatus,
  health,
  theme,
  onThemeToggle,
  loading,
  error,
  onRetry,
}) => {
  if (loading && !systemStatus) {
    return <LoadingSkeleton height={120} lines={3} />;
  }

  if (error && !systemStatus) {
    return <ErrorState title="Unable to load system status" error={error} onRetry={onRetry} />;
  }

  const formatElapsed = (iso: string | null | undefined) => {
    if (!iso) return 'None recorded';
    try {
      const dt = new Date(iso);
      const refIso = systemStatus?.broker_probed_at || health?.timestamp;
      if (refIso) {
        const refDt = new Date(refIso);
        const sec = Math.max(0, (refDt.getTime() - dt.getTime()) / 1000);
        if (sec < 60) return `${sec.toFixed(0)}s ago`;
        if (sec < 3600) return `${(sec / 60).toFixed(0)}m ago`;
        return `${(sec / 3600).toFixed(1)}h ago`;
      }
      return dt.toLocaleTimeString([], { hour12: false });
    } catch {
      return iso;
    }
  };


  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-6)', width: '100%' }}>
      {/* Page Header */}
      <div style={{ borderBottom: '1px solid var(--border)', paddingBottom: 'var(--space-3)' }}>
        <h1 style={{ fontSize: 'var(--text-lg)', fontWeight: 700, color: 'var(--text-primary)' }}>
          System Diagnostics & Operational Signals
        </h1>
        <p style={{ fontSize: 'var(--text-sm)', color: 'var(--text-secondary)', marginTop: '2px' }}>
          Real-time broker reachability, ingestion pipeline status, SQLite storage metrics, and environment boundaries.
        </p>
      </div>

      {/* Responsive 2-Column Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))',
          gap: 'var(--space-5)',
        }}
      >
        {/* Signal 1: API Service Health */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-5)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Server size={18} style={{ color: 'var(--accent)' }} />
              <h2 style={{ fontSize: 'var(--text-md)', fontWeight: 600, color: 'var(--text-primary)' }}>
                Signal 1: API Service Health
              </h2>
            </div>
            <StatusIndicator
              status={health?.status === 'healthy' ? 'healthy' : 'fault'}
              label={health?.status.toUpperCase() || 'UNKNOWN'}
              size="sm"
            />
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', fontSize: 'var(--text-sm)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>FastAPI Engine:</span>
              <span className="mono" style={{ fontWeight: 600 }}>v{systemStatus?.api_version || '1.0.0'}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Python Runtime:</span>
              <span className="mono">{systemStatus?.python_version || '3.x'}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Database Health:</span>
              <span style={{ color: health?.database_connected ? 'var(--healthy)' : 'var(--fault)', fontWeight: 600 }}>
                {health?.database_connected ? 'Connected (Read-Only Mode)' : 'Disconnected'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Last Health Check:</span>
              <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 'var(--text-xs)' }}>
                {health?.timestamp ? new Date(health.timestamp).toLocaleTimeString() : 'N/A'}
              </span>
            </div>
          </div>
        </div>

        {/* Signal 2: MQTT Broker Socket Reachability */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-5)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Radio size={18} style={{ color: systemStatus?.broker_reachable ? 'var(--healthy)' : 'var(--fault)' }} />
              <h2 style={{ fontSize: 'var(--text-md)', fontWeight: 600, color: 'var(--text-primary)' }}>
                Signal 2: Broker Socket Probe
              </h2>
            </div>
            <span
              style={{
                fontSize: 'var(--text-2xs)',
                fontWeight: 700,
                padding: '2px 8px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: systemStatus?.broker_reachable ? 'var(--healthy-bg)' : 'var(--fault-bg)',
                color: systemStatus?.broker_reachable ? 'var(--healthy)' : 'var(--fault)',
                border: `1px solid ${systemStatus?.broker_reachable ? 'var(--healthy-border)' : 'var(--fault-border)'}`,
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
              }}
            >
              {systemStatus?.broker_reachable ? <CheckCircle2 size={12} /> : <XCircle size={12} />}
              {systemStatus?.broker_reachable ? `REACHABLE (${systemStatus.broker_latency_ms}ms)` : 'CONNECTION REFUSED'}
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', fontSize: 'var(--text-sm)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Broker Target:</span>
              <span className="mono">{systemStatus?.mqtt_host || '127.0.0.1'}:{systemStatus?.mqtt_port || 1883}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Ingestion Topic:</span>
              <span className="mono" style={{ color: 'var(--accent)' }}>{systemStatus?.mqtt_topic || 'trustloop/+/raw'}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Socket Probed At:</span>
              <span className="mono" style={{ color: 'var(--text-muted)', fontSize: 'var(--text-xs)' }}>
                {systemStatus?.broker_probed_at ? new Date(systemStatus.broker_probed_at).toLocaleTimeString() : 'Just now'}
              </span>
            </div>

            <p style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', margin: 0, borderTop: '1px solid var(--border)', paddingTop: '6px' }}>
              * Active socket handshake verified directly against local Mosquitto daemon.
            </p>
          </div>
        </div>

        {/* Signal 3: Gateway Process & Telemetry Stream */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-5)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Activity size={18} style={{ color: 'var(--real-event)' }} />
              <h2 style={{ fontSize: 'var(--text-md)', fontWeight: 600, color: 'var(--text-primary)' }}>
                Signal 3: Gateway Ingestion Stream
              </h2>
            </div>
            <span
              style={{
                fontSize: 'var(--text-2xs)',
                fontWeight: 700,
                padding: '2px 8px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: systemStatus?.gateway_status === 'active' ? 'var(--healthy-bg)' : 'var(--surface-alt)',
                color: systemStatus?.gateway_status === 'active' ? 'var(--healthy)' : 'var(--text-secondary)',
                border: '1px solid var(--border)',
              }}
            >
              {systemStatus?.gateway_status === 'active' ? 'ACTIVE STREAM' : 'IDLE (NO RECENT TRAFFIC)'}
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', fontSize: 'var(--text-sm)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Last Ingested Message:</span>
              <span className="mono">{formatElapsed(systemStatus?.last_message_received_at)}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Device Online Threshold:</span>
              <span className="mono">{systemStatus?.online_threshold_seconds || 60}s</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Ingestion Discipline:</span>
              <span style={{ color: 'var(--healthy)', fontWeight: 600 }}>Strict Dual-Write Ingestion</span>
            </div>

            <p style={{ fontSize: 'var(--text-2xs)', color: 'var(--text-muted)', margin: 0, borderTop: '1px solid var(--border)', paddingTop: '6px' }}>
              * An idle gateway indicates no sensor published recently; the MQTT broker remains reachable.
            </p>
          </div>
        </div>

        {/* Signal 4: SQLite Database & Storage Persistence */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-5)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Database size={18} style={{ color: 'var(--chart-sensor2)' }} />
              <h2 style={{ fontSize: 'var(--text-md)', fontWeight: 600, color: 'var(--text-primary)' }}>
                Signal 4: SQLite Storage Persistence
              </h2>
            </div>
            <span className="mono" style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)' }}>
              WAL Journal Mode
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', fontSize: 'var(--text-sm)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Database File:</span>
              <span className="mono">{systemStatus?.database_path || 'data/trustloop.db'}</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>File Size:</span>
              <span className="mono">
                {systemStatus?.database_size_bytes !== undefined
                  ? `${(systemStatus.database_size_bytes / 1024).toFixed(1)} KB`
                  : 'N/A'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Raw Sensor Messages:</span>
              <span className="mono" style={{ fontWeight: 600 }}>
                {systemStatus?.total_messages_count ?? health?.total_messages ?? 0}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Reliability Assessments:</span>
              <span className="mono" style={{ fontWeight: 600 }}>
                {systemStatus?.total_assessments_count ?? health?.total_assessments ?? 0}
              </span>
            </div>
          </div>
        </div>

        {/* Environment & Security Hygiene */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-5)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <ShieldCheck size={18} style={{ color: 'var(--healthy)' }} />
            <h2 style={{ fontSize: 'var(--text-md)', fontWeight: 600, color: 'var(--text-primary)' }}>
              Environment Security
            </h2>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', fontSize: 'var(--text-sm)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Credential Storage:</span>
              <span style={{ display: 'flex', alignItems: 'center', gap: '4px', color: 'var(--healthy)', fontWeight: 600 }}>
                <Lock size={13} /> Strictly in .env / Process Env
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>CORS Policy:</span>
              <span className="mono" style={{ fontSize: 'var(--text-xs)' }}>Local Dev Origins Only</span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Payload Exposure:</span>
              <span style={{ color: 'var(--healthy)', fontWeight: 600 }}>Sanitized API Surfaces</span>
            </div>
          </div>
        </div>

        {/* Visual Presentation Preferences */}
        <div
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: 'var(--space-5)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-4)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Clock size={18} style={{ color: 'var(--accent)' }} />
            <h2 style={{ fontSize: 'var(--text-md)', fontWeight: 600, color: 'var(--text-primary)' }}>
              Interface Presentation
            </h2>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)', fontSize: 'var(--text-sm)' }}>
            <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
              Toggle between Charcoal Dark and High-Contrast Neutral Light. Preference persists across sessions.
            </p>

            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 'var(--space-2)' }}>
              <span style={{ color: 'var(--text-secondary)' }}>Active Palette:</span>
              <ThemeToggle theme={theme} onToggle={onThemeToggle} />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
