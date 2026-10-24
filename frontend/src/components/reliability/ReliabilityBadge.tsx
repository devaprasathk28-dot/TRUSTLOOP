import React from 'react';
import { AlertCircle, AlertTriangle, CheckCircle2, HelpCircle } from 'lucide-react';

interface ReliabilityBadgeProps {
  decision: string | null;
  score?: number | null;
  showScore?: boolean;
  size?: 'sm' | 'md';
}

export const ReliabilityBadge: React.FC<ReliabilityBadgeProps> = ({
  decision,
  score,
  showScore = true,
  size = 'md',
}) => {
  const norm = (decision || 'UNCERTAIN').toUpperCase();

  let color = 'var(--uncertain)';
  let bg = 'var(--uncertain-bg)';
  let border = 'var(--uncertain-border)';
  let Icon = HelpCircle;
  let text = 'UNCERTAIN';

  if (norm === 'NORMAL') {
    color = 'var(--healthy)';
    bg = 'var(--healthy-bg)';
    border = 'var(--healthy-border)';
    Icon = CheckCircle2;
    text = 'NORMAL';
  } else if (norm === 'REAL EVENT') {
    color = 'var(--real-event)';
    bg = 'var(--real-event-bg)';
    border = 'var(--real-event-border)';
    Icon = AlertTriangle;
    text = 'REAL EVENT';
  } else if (norm === 'SENSOR FAULT') {
    color = 'var(--fault)';
    bg = 'var(--fault-bg)';
    border = 'var(--fault-border)';
    Icon = AlertCircle;
    text = 'SENSOR FAULT';
  }

  const iconSize = size === 'sm' ? 12 : 14;

  return (
    <span
      style={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: '6px',
        padding: size === 'sm' ? '2px 6px' : '3px 8px',
        borderRadius: 'var(--radius-xs)',
        backgroundColor: bg,
        border: `1px solid ${border}`,
        color: color,
        fontSize: size === 'sm' ? 'var(--text-2xs)' : 'var(--text-xs)',
        fontWeight: 600,
        letterSpacing: '0.02em',
        whiteSpace: 'nowrap',
      }}
      title={`Decision: ${text}${score !== undefined && score !== null ? ` · Rule-based Score Index: ${score.toFixed(1)}/100` : ''}`}
    >
      <Icon size={iconSize} aria-hidden="true" />
      <span>{text}</span>
      {showScore && score !== undefined && score !== null && (
        <span
          className="mono"
          style={{
            paddingLeft: '4px',
            borderLeft: `1px solid ${border}`,
            opacity: 0.85,
            fontWeight: 500,
          }}
        >
          {score.toFixed(0)}
        </span>
      )}
    </span>
  );
};
