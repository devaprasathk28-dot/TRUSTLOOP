import React from 'react';

export type StatusType = 'healthy' | 'fault' | 'warning' | 'uncertain' | 'offline' | 'info';

interface StatusIndicatorProps {
  status: StatusType;
  label?: string;
  size?: 'sm' | 'md';
  showDot?: boolean;
}

export const StatusIndicator: React.FC<StatusIndicatorProps> = ({
  status,
  label,
  size = 'md',
  showDot = true,
}) => {
  const getStatusColor = () => {
    switch (status) {
      case 'healthy':
        return 'var(--healthy)';
      case 'fault':
        return 'var(--fault)';
      case 'warning':
        return 'var(--warning)';
      case 'uncertain':
        return 'var(--uncertain)';
      case 'offline':
        return 'var(--text-muted)';
      case 'info':
      default:
        return 'var(--text-secondary)';
    }
  };

  const getStatusBg = () => {
    switch (status) {
      case 'healthy':
        return 'var(--healthy-bg)';
      case 'fault':
        return 'var(--fault-bg)';
      case 'warning':
        return 'var(--warning-bg)';
      case 'uncertain':
        return 'var(--uncertain-bg)';
      default:
        return 'transparent';
    }
  };

  const getAccessibleText = () => {
    switch (status) {
      case 'healthy':
        return 'Healthy';
      case 'fault':
        return 'Confirmed Fault';
      case 'warning':
        return 'Warning';
      case 'uncertain':
        return 'Uncertain';
      case 'offline':
        return 'Offline';
      default:
        return 'Status';
    }
  };

  const color = getStatusColor();
  const bg = getStatusBg();

  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '6px',
        padding: label ? '2px 8px' : '0',
        borderRadius: 'var(--radius-xs)',
        backgroundColor: label ? bg : 'transparent',
        border: label ? `1px solid ${color}33` : 'none',
        fontSize: size === 'sm' ? 'var(--text-xs)' : 'var(--text-sm)',
        fontWeight: 500,
        color: color,
        whiteSpace: 'nowrap',
      }}
      role="status"
      aria-label={label || getAccessibleText()}
    >
      {showDot && (
        <span
          style={{
            width: size === 'sm' ? '6px' : '8px',
            height: size === 'sm' ? '6px' : '8px',
            borderRadius: '50%',
            backgroundColor: color,
            flexShrink: 0,
          }}
          aria-hidden="true"
        />
      )}
      {label && <span>{label}</span>}
    </span>
  );
};
