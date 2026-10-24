import React, { useState } from 'react';
import {
  AlertTriangle,
  Menu,
  RefreshCw,
  Server,
} from 'lucide-react';
import { StatusIndicator } from '../common/StatusIndicator';
import { ThemeToggle } from '../common/ThemeToggle';
import { SidebarNavigation } from './SidebarNavigation';
import type { NavigationTab, OverviewSummary, SystemStatus, Theme } from '../../types';

interface ApplicationShellProps {
  activeTab: NavigationTab;
  onTabChange: (tab: NavigationTab) => void;
  theme: Theme;
  onThemeToggle: () => void;
  overview: OverviewSummary | null;
  systemStatus?: SystemStatus | null;
  onRefresh: () => void;
  isRefreshing?: boolean;
  isOffline?: boolean;
  error?: string | null;
  lastSyncTime?: string;
  children: React.ReactNode;
}

export const ApplicationShell: React.FC<ApplicationShellProps> = ({
  activeTab,
  onTabChange,
  theme,
  onThemeToggle,
  overview,
  systemStatus,
  onRefresh,
  isRefreshing = false,
  isOffline = false,
  error = null,
  lastSyncTime,
  children,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const getPageTitle = (tab: NavigationTab): string => {
    switch (tab) {
      case 'overview':
        return 'System Overview';
      case 'devices':
        return 'Device Fleet';
      case 'telemetry':
        return 'Telemetry Stream';
      case 'reliability':
        return 'Reliability Engine';
      case 'events':
        return 'Event History';
      case 'settings':
      case 'system-status':
        return 'System Status';
      default:
        return 'Dashboard';
    }
  };

  return (
    <div
      style={{
        display: 'flex',
        height: '100vh',
        width: '100vw',
        overflow: 'hidden',
        backgroundColor: 'var(--canvas)',
      }}
    >
      {/* Mobile Drawer Backdrop */}
      {mobileMenuOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar Navigation */}
      <SidebarNavigation
        activeTab={activeTab}
        onTabChange={(tab) => {
          onTabChange(tab);
          setMobileMenuOpen(false);
        }}
        onlineCount={overview?.online_devices ?? 0}
        totalCount={overview?.total_devices ?? 0}
        faultCount={
          (overview?.sensor_faults_count ?? 0) + (overview?.ingestion_errors_count ?? 0)
        }
        brokerReachable={systemStatus?.broker_reachable}
        isOpen={mobileMenuOpen}
        onClose={() => setMobileMenuOpen(false)}
      />

      {/* Main Container */}
      <div
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          minWidth: 0,
        }}
      >
        {/* Top Operational Toolbar */}
        <header
          style={{
            height: '52px',
            backgroundColor: 'var(--surface)',
            borderBottom: '1px solid var(--border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '0 var(--space-5)',
            flexShrink: 0,
            gap: 'var(--space-3)',
          }}
        >
          {/* Left: Mobile Toggle & Breadcrumbs */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', minWidth: 0 }}>
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              aria-label="Toggle mobile navigation"
              style={{
                display: 'none',
                alignItems: 'center',
                justifyContent: 'center',
                padding: '6px',
                borderRadius: 'var(--radius-xs)',
                color: 'var(--text-primary)',
              }}
              className="mobile-nav-toggle"
            >
              <Menu size={18} />
            </button>

            {/* Breadcrumb / Title */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: 'var(--text-sm)' }}>
              <span style={{ color: 'var(--text-muted)', fontWeight: 500 }}>TRUSTLOOP</span>
              <span style={{ color: 'var(--border)' }}>/</span>
              <span style={{ fontWeight: 700, color: 'var(--text-primary)', whiteSpace: 'nowrap' }}>
                {getPageTitle(activeTab)}
              </span>
            </div>

            {/* Ingestion & Stream Pills (hidden on narrow screens) */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 'var(--space-3)',
                borderLeft: '1px solid var(--border)',
                paddingLeft: 'var(--space-3)',
                marginLeft: 'var(--space-2)',
              }}
              className="header-operational-badges"
            >
              <StatusIndicator
                status={overview?.gateway_status === 'active' ? 'healthy' : 'uncertain'}
                label={overview?.gateway_status === 'active' ? 'Gateway Ingesting' : 'Gateway Idle'}
                size="sm"
              />

              {overview && (
                <span
                  style={{
                    fontSize: 'var(--text-2xs)',
                    padding: '2px 8px',
                    borderRadius: 'var(--radius-xs)',
                    backgroundColor: overview.is_live_data
                      ? 'var(--healthy-bg)'
                      : 'var(--warning-bg)',
                    color: overview.is_live_data ? 'var(--healthy)' : 'var(--warning)',
                    border: `1px solid ${
                      overview.is_live_data ? 'var(--healthy-border)' : 'var(--warning-border)'
                    }`,
                    fontWeight: 600,
                  }}
                >
                  {overview.is_live_data ? 'Active Stream' : 'Historical / Replay'}
                </span>
              )}

              {systemStatus && (
                <span
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '4px',
                    fontSize: 'var(--text-2xs)',
                    color: systemStatus.broker_reachable ? 'var(--healthy)' : 'var(--fault)',
                    fontWeight: 600,
                  }}
                >
                  <Server size={11} />
                  <span>
                    {systemStatus.broker_reachable ? 'Broker 1883' : 'Broker Disconnected'}
                  </span>
                </span>
              )}
            </div>
          </div>

          {/* Right: Actions, Sync Info & Theme Toggle */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', flexShrink: 0 }}>
            {lastSyncTime && (
              <span
                style={{
                  fontSize: 'var(--text-2xs)',
                  color: 'var(--text-muted)',
                }}
                className="header-sync-time"
              >
                Sync: <strong style={{ color: 'var(--text-secondary)' }}>{lastSyncTime}</strong>
              </span>
            )}

            <button
              onClick={onRefresh}
              disabled={isRefreshing}
              title="Refresh all operational data"
              aria-label="Refresh telemetry data"
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                padding: '5px 10px',
                borderRadius: 'var(--radius-xs)',
                border: '1px solid var(--border)',
                backgroundColor: 'var(--surface-alt)',
                color: 'var(--text-primary)',
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                opacity: isRefreshing ? 0.6 : 1,
                transition: 'all var(--transition-fast)',
              }}
            >
              <RefreshCw
                size={13}
                className={isRefreshing ? 'spin' : ''}
              />
              <span>Refresh</span>
            </button>

            <ThemeToggle theme={theme} onToggle={onThemeToggle} />
          </div>
        </header>

        {/* Global Degraded / Offline Alert Banner */}
        {(isOffline || error) && (
          <div
            style={{
              backgroundColor: 'var(--fault-bg)',
              borderBottom: '1px solid var(--fault-border)',
              padding: '8px var(--space-5)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 'var(--space-3)',
              fontSize: 'var(--text-xs)',
              color: 'var(--fault)',
            }}
            role="alert"
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <AlertTriangle size={15} style={{ flexShrink: 0 }} />
              <span>
                <strong>Offline State:</strong> {error || 'Cannot communicate with the TRUSTLOOP API at http://127.0.0.1:8000. Data displayed may be stale.'}
              </span>
            </div>
            <button
              onClick={onRefresh}
              style={{
                backgroundColor: 'var(--surface)',
                border: '1px solid var(--fault-border)',
                color: 'var(--fault)',
                padding: '2px 8px',
                borderRadius: 'var(--radius-xs)',
                fontSize: 'var(--text-2xs)',
                fontWeight: 700,
                whiteSpace: 'nowrap',
              }}
            >
              Retry Connection
            </button>
          </div>
        )}

        {/* Page Content Body */}
        <main
          style={{
            flex: 1,
            overflowY: 'auto',
            padding: 'var(--space-5)',
            display: 'flex',
            flexDirection: 'column',
            gap: 'var(--space-5)',
          }}
        >
          {children}
        </main>
      </div>

      <style>{`
        @media (max-width: 768px) {
          .mobile-nav-toggle {
            display: inline-flex !important;
          }
          .header-operational-badges {
            display: none !important;
          }
          .header-sync-time {
            display: none !important;
          }
        }
      `}</style>
    </div>
  );
};
