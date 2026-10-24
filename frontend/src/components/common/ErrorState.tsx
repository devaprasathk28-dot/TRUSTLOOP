import React from 'react';
import { AlertOctagon, RotateCw } from 'lucide-react';

interface ErrorStateProps {
  title?: string;
  error?: string | Error;
  onRetry?: () => void;
}

export const ErrorState: React.FC<ErrorStateProps> = ({
  title = 'Failed to Load Data',
  error,
  onRetry,
}) => {
  const errorMessage = error instanceof Error ? error.message : error || 'An unexpected error occurred while communicating with the API.';

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 'var(--space-8) var(--space-4)',
        textAlign: 'center',
        border: '1px solid var(--fault-border)',
        borderRadius: 'var(--radius-sm)',
        backgroundColor: 'var(--fault-bg)',
      }}
      role="alert"
    >
      <div style={{ color: 'var(--fault)', marginBottom: 'var(--space-2)' }}>
        <AlertOctagon size={32} strokeWidth={1.5} />
      </div>
      <h3
        style={{
          fontSize: 'var(--text-base)',
          fontWeight: 600,
          color: 'var(--text-primary)',
          marginBottom: 'var(--space-1)',
        }}
      >
        {title}
      </h3>
      <p
        style={{
          fontSize: 'var(--text-sm)',
          color: 'var(--text-secondary)',
          maxWidth: '420px',
          marginBottom: onRetry ? 'var(--space-4)' : 0,
        }}
      >
        {errorMessage}
      </p>
      {onRetry && (
        <button
          onClick={onRetry}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '6px 14px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--border-strong)',
            backgroundColor: 'var(--surface)',
            color: 'var(--text-primary)',
            fontSize: 'var(--text-sm)',
            fontWeight: 500,
          }}
        >
          <RotateCw size={14} />
          <span>Retry Request</span>
        </button>
      )}
    </div>
  );
};
