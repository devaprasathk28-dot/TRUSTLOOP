import React from 'react';

interface MetricSummaryProps {
  label: string;
  value: string | number;
  unit?: string;
  subtext?: string;
  status?: 'healthy' | 'fault' | 'warning' | 'uncertain' | 'neutral';
  badge?: React.ReactNode;
}

export const MetricSummary: React.FC<MetricSummaryProps> = ({
  label,
  value,
  unit,
  subtext,
  status = 'neutral',
  badge,
}) => {
  const getBorderColor = () => {
    switch (status) {
      case 'healthy':
        return 'var(--healthy-border)';
      case 'fault':
        return 'var(--fault-border)';
      case 'warning':
        return 'var(--warning-border)';
      case 'uncertain':
        return 'var(--uncertain-border)';
      default:
        return 'var(--border)';
    }
  };

  return (
    <div
      style={{
        backgroundColor: 'var(--surface)',
        border: `1px solid ${getBorderColor()}`,
        borderRadius: 'var(--radius-sm)',
        padding: 'var(--space-4)',
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--space-2)',
        minWidth: '180px',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
        }}
      >
        <span
          style={{
            fontSize: 'var(--text-xs)',
            textTransform: 'uppercase',
            letterSpacing: '0.05em',
            color: 'var(--text-muted)',
            fontWeight: 600,
          }}
        >
          {label}
        </span>
        {badge}
      </div>

      <div style={{ display: 'flex', alignItems: 'baseline', gap: '4px' }}>
        <span
          className="mono"
          style={{
            fontSize: 'var(--text-2xl)',
            fontWeight: 700,
            color: 'var(--text-primary)',
            lineHeight: 1.1,
          }}
        >
          {value}
        </span>
        {unit && (
          <span
            style={{
              fontSize: 'var(--text-sm)',
              color: 'var(--text-secondary)',
              fontWeight: 500,
            }}
          >
            {unit}
          </span>
        )}
      </div>

      {subtext && (
        <span
          style={{
            fontSize: 'var(--text-xs)',
            color: 'var(--text-secondary)',
          }}
        >
          {subtext}
        </span>
      )}
    </div>
  );
};
