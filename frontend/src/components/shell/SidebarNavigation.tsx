import React from 'react';
import {
  Activity,
  Cpu,
  History,
  LayoutDashboard,
  Radio,
  Server,
  ShieldCheck,
  X,
} from 'lucide-react';
import type { NavigationTab } from '../../types';

interface SidebarNavigationProps {
  activeTab: NavigationTab;
  onTabChange: (tab: NavigationTab) => void;
  onlineCount?: number;
  totalCount?: number;
  faultCount?: number;
  brokerReachable?: boolean;
  isOpen?: boolean;
  onClose?: () => void;
}

export const SidebarNavigation: React.FC<SidebarNavigationProps> = ({
  activeTab,
  onTabChange,
  onlineCount = 0,
  totalCount = 0,
  faultCount = 0,
  brokerReachable,
  isOpen = false,
  onClose,
}) => {
  // Normalize tab comparison for system-status / settings alias
  const isTabActive = (tabId: NavigationTab) => {
    if (tabId === 'settings' || tabId === 'system-status') {
      return activeTab === 'settings' || activeTab === 'system-status';
    }
    return activeTab === tabId;
  };

  const navItems: {
    id: NavigationTab;
    label: string;
    icon: React.ElementType;
    badge?: string;
    badgeVariant?: 'neutral' | 'danger' | 'healthy';
  }[] = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    {
      id: 'devices',
      label: 'Devices',
      icon: Cpu,
      badge: totalCount > 0 ? `${onlineCount}/${totalCount}` : undefined,
      badgeVariant: onlineCount > 0 ? 'healthy' : 'neutral',
    },
    { id: 'telemetry', label: 'Telemetry', icon: Activity },
    {
      id: 'reliability',
      label: 'Reliability',
      icon: ShieldCheck,
      badge: faultCount > 0 ? `${faultCount}` : undefined,
      badgeVariant: 'danger',
    },
    { id: 'events', label: 'Event History', icon: History },
    {
      id: 'settings',
      label: 'System Status',
      icon: Server,
    },
  ];

  return (
    <aside
      className={`sidebar-responsive ${isOpen ? 'open' : ''}`}
      style={{
        width: '240px',
        backgroundColor: 'var(--surface)',
        borderRight: '1px solid var(--border)',
        display: 'flex',
        flexDirection: 'column',
        flexShrink: 0,
        height: '100%',
        zIndex: 30,
      }}
    >
      {/* Brand Header */}
      <div
        style={{
          padding: 'var(--space-4)',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
          <div
            style={{
              width: '28px',
              height: '28px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: 'var(--accent)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--accent-text)',
              fontWeight: 800,
              fontSize: 'var(--text-sm)',
              letterSpacing: '-0.02em',
            }}
          >
            TL
          </div>
          <div>
            <div
              style={{
                fontSize: 'var(--text-sm)',
                fontWeight: 700,
                letterSpacing: '0.04em',
                color: 'var(--text-primary)',
                lineHeight: 1.1,
              }}
            >
              TRUSTLOOP
            </div>
            <div
              style={{
                fontSize: 'var(--text-2xs)',
                textTransform: 'uppercase',
                letterSpacing: '0.06em',
                color: 'var(--text-muted)',
                fontWeight: 600,
              }}
            >
              Reliability Platform
            </div>
          </div>
        </div>

        {/* Mobile close button */}
        {onClose && (
          <button
            onClick={onClose}
            aria-label="Close navigation"
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--text-muted)',
              padding: '4px',
              borderRadius: 'var(--radius-xs)',
            }}
          >
            <X size={18} />
          </button>
        )}
      </div>

      {/* Navigation Links */}
      <nav
        style={{
          padding: 'var(--space-3) var(--space-2)',
          display: 'flex',
          flexDirection: 'column',
          gap: '2px',
          flex: 1,
          overflowY: 'auto',
        }}
        aria-label="Main Navigation"
      >
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = isTabActive(item.id);
          return (
            <button
              key={item.id}
              onClick={() => {
                onTabChange(item.id);
                if (onClose) onClose();
              }}
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                width: '100%',
                padding: '8px 12px',
                borderRadius: 'var(--radius-xs)',
                backgroundColor: isActive ? 'var(--surface-active)' : 'transparent',
                color: isActive ? 'var(--text-primary)' : 'var(--text-secondary)',
                fontWeight: isActive ? 600 : 500,
                fontSize: 'var(--text-sm)',
                borderLeft: isActive ? '3px solid var(--accent)' : '3px solid transparent',
                textAlign: 'left',
                transition: 'all var(--transition-fast)',
              }}
              onMouseEnter={(e) => {
                if (!isActive) {
                  e.currentTarget.style.backgroundColor = 'var(--surface-hover)';
                  e.currentTarget.style.color = 'var(--text-primary)';
                }
              }}
              onMouseLeave={(e) => {
                if (!isActive) {
                  e.currentTarget.style.backgroundColor = 'transparent';
                  e.currentTarget.style.color = 'var(--text-secondary)';
                }
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <Icon
                  size={16}
                  strokeWidth={isActive ? 2.2 : 1.8}
                  style={{ color: isActive ? 'var(--accent)' : 'inherit' }}
                />
                <span>{item.label}</span>
              </div>
              {item.badge && (
                <span
                  className="mono"
                  style={{
                    fontSize: 'var(--text-2xs)',
                    padding: '1px 6px',
                    borderRadius: 'var(--radius-xs)',
                    backgroundColor:
                      item.badgeVariant === 'danger'
                        ? 'var(--fault-bg)'
                        : item.badgeVariant === 'healthy'
                        ? 'var(--healthy-bg)'
                        : 'var(--surface-alt)',
                    color:
                      item.badgeVariant === 'danger'
                        ? 'var(--fault)'
                        : item.badgeVariant === 'healthy'
                        ? 'var(--healthy)'
                        : 'var(--text-muted)',
                    border: `1px solid ${
                      item.badgeVariant === 'danger'
                        ? 'var(--fault-border)'
                        : item.badgeVariant === 'healthy'
                        ? 'var(--healthy-border)'
                        : 'var(--border)'
                    }`,
                    fontWeight: 600,
                  }}
                >
                  {item.badge}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom Node Connectivity Status Footer */}
      <div
        style={{
          padding: 'var(--space-3) var(--space-4)',
          borderTop: '1px solid var(--border)',
          backgroundColor: 'var(--surface-alt)',
          fontSize: 'var(--text-2xs)',
          display: 'flex',
          flexDirection: 'column',
          gap: '4px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Radio
            size={12}
            style={{
              color:
                brokerReachable === true
                  ? 'var(--healthy)'
                  : brokerReachable === false
                  ? 'var(--fault)'
                  : 'var(--warning)',
            }}
          />
          <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
            Mosquitto Port 1883
          </span>
          <span
            style={{
              fontSize: '10px',
              padding: '0 4px',
              borderRadius: '2px',
              fontWeight: 600,
              backgroundColor:
                brokerReachable === true
                  ? 'var(--healthy-bg)'
                  : brokerReachable === false
                  ? 'var(--fault-bg)'
                  : 'var(--warning-bg)',
              color:
                brokerReachable === true
                  ? 'var(--healthy)'
                  : brokerReachable === false
                  ? 'var(--fault)'
                  : 'var(--warning)',
            }}
          >
            {brokerReachable === true
              ? 'ONLINE'
              : brokerReachable === false
              ? 'OFFLINE'
              : 'CHECKING'}
          </span>
        </div>
        <div style={{ color: 'var(--text-muted)' }}>
          Topic: <span className="mono">trustloop/+/raw</span>
        </div>
      </div>
    </aside>
  );
};
