import React from 'react';

interface LoadingSkeletonProps {
  height?: string | number;
  width?: string | number;
  lines?: number;
}

export const LoadingSkeleton: React.FC<LoadingSkeletonProps> = ({
  height = '20px',
  width = '100%',
  lines = 1,
}) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', width: '100%' }}>
      {Array.from({ length: lines }).map((_, idx) => (
        <div
          key={idx}
          style={{
            height: typeof height === 'number' ? `${height}px` : height,
            width: typeof width === 'number' ? `${width}px` : width,
            backgroundColor: 'var(--surface-alt)',
            borderRadius: 'var(--radius-xs)',
            opacity: 0.7,
            animation: 'skeleton-pulse 1.4s ease-in-out infinite',
          }}
        />
      ))}
      <style>{`
        @keyframes skeleton-pulse {
          0% { opacity: 0.5; }
          50% { opacity: 0.85; }
          100% { opacity: 0.5; }
        }
      `}</style>
    </div>
  );
};
