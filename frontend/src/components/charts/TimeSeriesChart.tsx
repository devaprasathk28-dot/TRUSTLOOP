import React, { useState } from 'react';
import type { TelemetryPoint } from '../../types';
import { AlertCircle, Eye, EyeOff } from 'lucide-react';

interface TimeSeriesChartProps {
  data: TelemetryPoint[];
  height?: number;
  showDifference?: boolean;
}

export const TimeSeriesChart: React.FC<TimeSeriesChartProps> = ({
  data,
  height = 290,
  showDifference = true,
}) => {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const [displayDiff, setDisplayDiff] = useState<boolean>(showDifference);

  if (!data || data.length === 0) {
    return (
      <div
        style={{
          height: `${height}px`,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          backgroundColor: 'var(--surface)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-sm)',
          color: 'var(--text-muted)',
          fontSize: 'var(--text-sm)',
          gap: 'var(--space-2)',
        }}
      >
        <AlertCircle size={20} style={{ color: 'var(--text-muted)' }} />
        <span>No telemetry samples in the selected interval.</span>
      </div>
    );
  }

  // Extract valid temperatures for Y scale
  const validS1 = data.filter((d) => d.sensor_1_c !== null && d.sensor_1_c !== undefined).map((d) => d.sensor_1_c as number);
  const validS2 = data.filter((d) => d.sensor_2_c !== null && d.sensor_2_c !== undefined).map((d) => d.sensor_2_c as number);
  const validS3 = data.filter((d) => d.sensor_3_c !== null && d.sensor_3_c !== undefined).map((d) => d.sensor_3_c as number);
  const allTemps = [...validS1, ...validS2, ...validS3];
  const hasSensor3 = validS3.length > 0;

  const minTemp = allTemps.length > 0 ? Math.floor(Math.min(...allTemps) - 1) : 20;
  const maxTemp = allTemps.length > 0 ? Math.ceil(Math.max(...allTemps) + 1) : 35;
  const tempRange = Math.max(maxTemp - minTemp, 2);

  // SVG dimensions
  const paddingLeft = 52;
  const paddingRight = 24;
  const paddingTop = 28;
  const paddingBottom = 42;
  const chartWidth = 840;
  const plotWidth = chartWidth - paddingLeft - paddingRight;
  const plotHeight = height - paddingTop - paddingBottom;

  const isSparse = data.length < 5;

  // Coordinate mapping
  const getX = (index: number) => {
    if (data.length <= 1) return paddingLeft + plotWidth / 2;
    return paddingLeft + (index / (data.length - 1)) * plotWidth;
  };

  const getY = (temp: number | null | undefined) => {
    if (temp === null || temp === undefined) return null;
    const norm = (temp - minTemp) / tempRange;
    return paddingTop + plotHeight - norm * plotHeight;
  };

  // Detect gaps and build non-connecting lines
  interface GapZone {
    startX: number;
    endX: number;
    reason: string;
  }
  const gapZones: GapZone[] = [];

  let s1Path = '';
  let s2Path = '';
  let s3Path = '';
  let diffPath = '';
  let s1InSegment = false;
  let s2InSegment = false;
  let s3InSegment = false;
  let diffInSegment = false;

  data.forEach((d, i) => {
    const x = getX(i);
    const y1 = getY(d.sensor_1_c);
    const y2 = getY(d.sensor_2_c);
    const y3 = getY(d.sensor_3_c);
    const yDiff = displayDiff && d.temp_diff_c !== null && d.temp_diff_c !== undefined
      ? getY(minTemp + Math.min(d.temp_diff_c, tempRange))
      : null;

    // Check if this point follows a packet gap
    const prev = i > 0 ? data[i - 1] : null;
    let isGap = Boolean(d.is_packet_gap_prior);
    let gapReason = 'Packet discontinuity';

    if (prev) {
      if (prev.sequence_number !== null && d.sequence_number !== null && d.sequence_number > prev.sequence_number + 1) {
        isGap = true;
        const missingCount = d.sequence_number - prev.sequence_number - 1;
        gapReason = `Missing ${missingCount} packet${missingCount > 1 ? 's' : ''} (Seq #${prev.sequence_number + 1}–${d.sequence_number - 1})`;
      } else {
        try {
          const tPrev = new Date(prev.received_at).getTime();
          const tCurr = new Date(d.received_at).getTime();
          if ((tCurr - tPrev) > 15000) {
            isGap = true;
            gapReason = `Time gap: ${((tCurr - tPrev) / 1000).toFixed(0)}s interval`;
          }
        } catch {
          // ignore date parse issues
        }
      }
    }

    if (isGap && prev) {
      gapZones.push({
        startX: getX(i - 1),
        endX: x,
        reason: gapReason,
      });
      // Force break paths across gap
      s1InSegment = false;
      s2InSegment = false;
      s3InSegment = false;
      diffInSegment = false;
    }

    // Build Sensor 1 path (no connect across gaps or nulls)
    if (y1 !== null) {
      if (!s1InSegment) {
        s1Path += `M ${x.toFixed(1)} ${y1.toFixed(1)} `;
        s1InSegment = true;
      } else {
        s1Path += `L ${x.toFixed(1)} ${y1.toFixed(1)} `;
      }
    } else {
      s1InSegment = false;
    }

    // Build Sensor 2 path
    if (y2 !== null) {
      if (!s2InSegment) {
        s2Path += `M ${x.toFixed(1)} ${y2.toFixed(1)} `;
        s2InSegment = true;
      } else {
        s2Path += `L ${x.toFixed(1)} ${y2.toFixed(1)} `;
      }
    } else {
      s2InSegment = false;
    }

    // Build Sensor 3 path
    if (y3 !== null) {
      if (!s3InSegment) {
        s3Path += `M ${x.toFixed(1)} ${y3.toFixed(1)} `;
        s3InSegment = true;
      } else {
        s3Path += `L ${x.toFixed(1)} ${y3.toFixed(1)} `;
      }
    } else {
      s3InSegment = false;
    }

    // Build Differential ΔT path
    if (yDiff !== null) {
      if (!diffInSegment) {
        diffPath += `M ${x.toFixed(1)} ${yDiff.toFixed(1)} `;
        diffInSegment = true;
      } else {
        diffPath += `L ${x.toFixed(1)} ${yDiff.toFixed(1)} `;
      }
    } else {
      diffInSegment = false;
    }
  });

  // Calculate unique, non-duplicating X-axis ticks
  const formatTimeTick = (iso: string, withSubseconds: boolean) => {
    try {
      const dt = new Date(iso);
      if (withSubseconds) {
        const base = dt.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
        const ms = Math.floor(dt.getMilliseconds() / 100);
        return `${base}.${ms}`;
      }
      return dt.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
    } catch {
      return '';
    }
  };

  // Determine if timestamp subseconds are needed
  let needSubseconds = false;
  if (data.length > 1) {
    try {
      const t0 = new Date(data[0].received_at).getTime();
      const t1 = new Date(data[data.length - 1].received_at).getTime();
      if (Math.abs(t1 - t0) <= 6000) {
        needSubseconds = true;
      }
    } catch {
      needSubseconds = false;
    }
  }

  // Generate up to 5 distinct ticks
  const candidateIndices = [0];
  if (data.length > 4) {
    candidateIndices.push(Math.floor(data.length * 0.25));
    candidateIndices.push(Math.floor(data.length * 0.5));
    candidateIndices.push(Math.floor(data.length * 0.75));
  } else if (data.length > 2) {
    candidateIndices.push(Math.floor(data.length / 2));
  }
  if (data.length > 1) {
    candidateIndices.push(data.length - 1);
  }

  // De-duplicate formatted strings
  const renderedTickLabels = new Set<string>();
  const xTicks: { index: number; label: string }[] = [];
  candidateIndices.forEach((idx) => {
    if (idx < data.length) {
      const label = formatTimeTick(data[idx].received_at, needSubseconds);
      if (!renderedTickLabels.has(label)) {
        renderedTickLabels.add(label);
        xTicks.push({ index: idx, label });
      }
    }
  });

  // Y-axis grid ticks (4 ticks)
  const yTicks = [
    minTemp,
    minTemp + tempRange * 0.333,
    minTemp + tempRange * 0.666,
    maxTemp,
  ];

  const hoveredPoint = hoverIndex !== null && hoverIndex >= 0 && hoverIndex < data.length ? data[hoverIndex] : null;

  return (
    <div
      style={{
        backgroundColor: 'var(--surface)',
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius-sm)',
        padding: 'var(--space-4)',
        display: 'flex',
        flexDirection: 'column',
        gap: 'var(--space-3)',
      }}
    >
      {/* Chart Header & Comprehensive Legend */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 'var(--space-3)',
          borderBottom: '1px solid var(--border)',
          paddingBottom: 'var(--space-3)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-4)', flexWrap: 'wrap' }}>
          {/* S1 Legend */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span
              style={{
                width: '14px',
                height: '3px',
                backgroundColor: 'var(--chart-sensor1)',
                borderRadius: '1px',
              }}
            />
            <span style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-primary)' }}>
              Sensor 1 (DS18B20)
            </span>
          </div>

          {/* S2 Legend */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span
              style={{
                width: '14px',
                height: '3px',
                backgroundColor: 'var(--chart-sensor2)',
                borderRadius: '1px',
              }}
            />
            <span style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-primary)' }}>
              Sensor 2 (DS18B20)
            </span>
          </div>

          {/* S3 Legend */}
          {hasSensor3 && (
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <span
                style={{
                  width: '14px',
                  height: '3px',
                  backgroundColor: 'var(--chart-sensor3)',
                  borderRadius: '1px',
                }}
              />
              <span style={{ fontSize: 'var(--text-xs)', fontWeight: 600, color: 'var(--text-primary)' }}>
                Sensor 3 (DS18B20)
              </span>
            </div>
          )}

          {/* Differential Delta T Toggle */}
          <button
            onClick={() => setDisplayDiff(!displayDiff)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              background: 'transparent',
              border: 'none',
              padding: '2px 4px',
              cursor: 'pointer',
              color: displayDiff ? 'var(--text-primary)' : 'var(--text-muted)',
              fontSize: 'var(--text-xs)',
            }}
            title="Toggle Differential Temperature curve"
          >
            <span
              style={{
                width: '14px',
                height: '2px',
                borderTop: '2px dashed var(--chart-diff)',
                opacity: displayDiff ? 1 : 0.4,
              }}
            />
            <span>Differential ΔT</span>
            {displayDiff ? <Eye size={12} style={{ color: 'var(--chart-diff)' }} /> : <EyeOff size={12} />}
          </button>

          {/* Missing Data / Ingestion Discontinuity Indicator */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span
              style={{
                width: '8px',
                height: '8px',
                borderRadius: '50%',
                backgroundColor: 'var(--fault)',
                display: 'inline-block',
              }}
            />
            <span style={{ fontSize: 'var(--text-xs)', color: 'var(--text-muted)' }}>
              Packet Gap / Ingestion Fault
            </span>
          </div>
        </div>

        {/* Live Hover Readout or Sparse State Notice */}
        {isSparse && (
          <span
            style={{
              fontSize: 'var(--text-2xs)',
              padding: '2px 8px',
              borderRadius: 'var(--radius-xs)',
              backgroundColor: 'var(--surface-alt)',
              border: '1px solid var(--border)',
              color: 'var(--text-secondary)',
            }}
          >
            Sparse Telemetry ({data.length} sample{data.length > 1 ? 's' : ''})
          </span>
        )}
      </div>

      {/* SVG Plot */}
      <div style={{ position: 'relative', width: '100%', height: `${height}px` }}>
        <svg
          viewBox={`0 0 ${chartWidth} ${height}`}
          style={{ width: '100%', height: '100%', overflow: 'visible' }}
          onMouseLeave={() => setHoverIndex(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * chartWidth;
            const plotRelX = Math.max(0, Math.min(plotWidth, relX - paddingLeft));
            const nearestIndex = Math.round((plotRelX / plotWidth) * (data.length - 1));
            setHoverIndex(nearestIndex);
          }}
        >
          {/* Missing-Data Gap Zones (Hatched / Shaded vertical bands) */}
          {gapZones.map((zone, idx) => (
            <g key={`gap-${idx}`}>
              <rect
                x={zone.startX}
                y={paddingTop}
                width={Math.max(zone.endX - zone.startX, 4)}
                height={plotHeight}
                fill="var(--surface-alt)"
                opacity="0.6"
              />
              <line
                x1={zone.startX}
                y1={paddingTop}
                x2={zone.startX}
                y2={paddingTop + plotHeight}
                stroke="var(--fault)"
                strokeWidth="1"
                strokeDasharray="2,2"
              />
              <line
                x1={zone.endX}
                y1={paddingTop}
                x2={zone.endX}
                y2={paddingTop + plotHeight}
                stroke="var(--fault)"
                strokeWidth="1"
                strokeDasharray="2,2"
              />
            </g>
          ))}

          {/* Horizontal Grid lines & Y Labels */}
          {yTicks.map((temp, idx) => {
            const y = getY(temp);
            if (y === null) return null;
            return (
              <g key={`y-${idx}`}>
                <line
                  x1={paddingLeft}
                  y1={y}
                  x2={chartWidth - paddingRight}
                  y2={y}
                  stroke="var(--chart-grid)"
                  strokeWidth="1"
                />
                <text
                  x={paddingLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="mono"
                  style={{
                    fontSize: '11px',
                    fill: 'var(--chart-axis)',
                    fontFamily: 'var(--font-mono)',
                  }}
                >
                  {temp.toFixed(1)}°C
                </text>
              </g>
            );
          })}

          {/* X Axis Grid lines & De-duplicated Time labels */}
          {xTicks.map((tick, idx) => {
            const x = getX(tick.index);
            return (
              <g key={`x-${idx}`}>
                <line
                  x1={x}
                  y1={paddingTop}
                  x2={x}
                  y2={paddingTop + plotHeight}
                  stroke="var(--chart-grid)"
                  strokeWidth="1"
                  strokeDasharray="2,2"
                />
                <text
                  x={x}
                  y={paddingTop + plotHeight + 20}
                  textAnchor="middle"
                  className="mono"
                  style={{
                    fontSize: '11px',
                    fill: 'var(--chart-axis)',
                    fontFamily: 'var(--font-mono)',
                  }}
                >
                  {tick.label}
                </text>
              </g>
            );
          })}

          {/* Differential ΔT Curve */}
          {displayDiff && diffPath && (
            <path
              d={diffPath}
              fill="none"
              stroke="var(--chart-diff)"
              strokeWidth="1.75"
              strokeDasharray="4,3"
              strokeLinecap="round"
            />
          )}

          {/* Sensor 1 line */}
          <path
            d={s1Path}
            fill="none"
            stroke="var(--chart-sensor1)"
            strokeWidth="2.25"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Sensor 2 line */}
          <path
            d={s2Path}
            fill="none"
            stroke="var(--chart-sensor2)"
            strokeWidth="2.25"
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Sensor 3 line */}
          {hasSensor3 && s3Path && (
            <path
              d={s3Path}
              fill="none"
              stroke="var(--chart-sensor3)"
              strokeWidth="2.25"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Discrete Sample Dots on Valid Points */}
          {data.map((d, i) => {
            const x = getX(i);
            const y1 = getY(d.sensor_1_c);
            const y2 = getY(d.sensor_2_c);
            const y3 = getY(d.sensor_3_c);

            return (
              <g key={`pts-${i}`}>
                {y1 !== null && (
                  <circle
                    cx={x}
                    cy={y1}
                    r={isSparse ? 4.5 : 2.5}
                    fill="var(--chart-sensor1)"
                    stroke="var(--surface)"
                    strokeWidth="1"
                  />
                )}
                {y2 !== null && (
                  <circle
                    cx={x}
                    cy={y2}
                    r={isSparse ? 4.5 : 2.5}
                    fill="var(--chart-sensor2)"
                    stroke="var(--surface)"
                    strokeWidth="1"
                  />
                )}
                {y3 !== null && (
                  <circle
                    cx={x}
                    cy={y3}
                    r={isSparse ? 4.5 : 2.5}
                    fill="var(--chart-sensor3)"
                    stroke="var(--surface)"
                    strokeWidth="1"
                  />
                )}

                {/* Explicit Ingestion / Malformed Data Marker on Dedicated Baseline */}
                {!d.is_valid_reading && (
                  <g>
                    <line
                      x1={x}
                      y1={paddingTop + plotHeight - 12}
                      x2={x}
                      y2={paddingTop + plotHeight}
                      stroke="var(--fault)"
                      strokeWidth="2"
                    />
                    <circle
                      cx={x}
                      cy={paddingTop + plotHeight - 12}
                      r="4"
                      fill="var(--fault)"
                      stroke="var(--surface)"
                      strokeWidth="1"
                    />
                  </g>
                )}
              </g>
            );
          })}

          {/* Hover Crosshair & Dynamic Readout Points */}
          {hoverIndex !== null && hoverIndex >= 0 && hoverIndex < data.length && (
            <g>
              <line
                x1={getX(hoverIndex)}
                y1={paddingTop}
                x2={getX(hoverIndex)}
                y2={paddingTop + plotHeight}
                stroke="var(--text-muted)"
                strokeWidth="1.25"
                strokeDasharray="3,3"
              />
              {data[hoverIndex].sensor_1_c !== null && (
                <circle
                  cx={getX(hoverIndex)}
                  cy={getY(data[hoverIndex].sensor_1_c) as number}
                  r="5"
                  fill="var(--chart-sensor1)"
                  stroke="var(--surface)"
                  strokeWidth="2"
                />
              )}
              {data[hoverIndex].sensor_2_c !== null && (
                <circle
                  cx={getX(hoverIndex)}
                  cy={getY(data[hoverIndex].sensor_2_c) as number}
                  r="5"
                  fill="var(--chart-sensor2)"
                  stroke="var(--surface)"
                  strokeWidth="2"
                />
              )}
              {data[hoverIndex].sensor_3_c !== null && data[hoverIndex].sensor_3_c !== undefined && (
                <circle
                  cx={getX(hoverIndex)}
                  cy={getY(data[hoverIndex].sensor_3_c) as number}
                  r="5"
                  fill="var(--chart-sensor3)"
                  stroke="var(--surface)"
                  strokeWidth="2"
                />
              )}
            </g>
          )}
        </svg>

        {/* Rich Hover Inspection Card (Docked at top-right of plot) */}
        {hoveredPoint ? (
          <div
            style={{
              position: 'absolute',
              top: '6px',
              right: '6px',
              backgroundColor: 'var(--surface-alt)',
              border: '1px solid var(--border-strong)',
              borderRadius: 'var(--radius-xs)',
              padding: '8px 12px',
              fontSize: 'var(--text-xs)',
              boxShadow: '0 4px 12px rgba(0,0,0,0.15)',
              zIndex: 10,
              display: 'flex',
              flexDirection: 'column',
              gap: '4px',
              minWidth: '220px',
              pointerEvents: 'none',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="mono" style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                {hoveredPoint.node_id || 'UNKNOWN'}
                {hoveredPoint.is_simulated && (
                  <span style={{ fontSize: '10px', color: 'var(--warning)', marginLeft: '4px' }}>
                    [SIM]
                  </span>
                )}
              </span>
              <span className="mono" style={{ color: 'var(--text-muted)', fontSize: '11px' }}>
                Seq #{hoveredPoint.sequence_number ?? 'N/A'}
              </span>
            </div>

            <div className="mono" style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
              {new Date(hoveredPoint.received_at).toLocaleTimeString([], { hour12: false })}
              {` (${new Date(hoveredPoint.received_at).toISOString().slice(11, 23)} UTC)`}
            </div>

            <div style={{ borderTop: '1px solid var(--border)', paddingTop: '4px', marginTop: '2px', display: 'flex', flexWrap: 'wrap', gap: '8px', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--chart-sensor1)', fontWeight: 600 }}>
                S1: {hoveredPoint.sensor_1_c !== null ? `${hoveredPoint.sensor_1_c.toFixed(2)}°C` : 'N/A'}
              </span>
              <span style={{ color: 'var(--chart-sensor2)', fontWeight: 600 }}>
                S2: {hoveredPoint.sensor_2_c !== null ? `${hoveredPoint.sensor_2_c.toFixed(2)}°C` : 'N/A'}
              </span>
              {hoveredPoint.sensor_3_c !== null && hoveredPoint.sensor_3_c !== undefined && (
                <span style={{ color: 'var(--chart-sensor3)', fontWeight: 600 }}>
                  S3: {`${hoveredPoint.sensor_3_c.toFixed(2)}°C`}
                </span>
              )}
              <span style={{ color: 'var(--chart-diff)', fontWeight: 600 }}>
                ΔT: {hoveredPoint.temp_diff_c !== null ? `${hoveredPoint.temp_diff_c.toFixed(2)}°C` : 'N/A'}
              </span>
            </div>

            <div style={{ fontSize: '10px', color: hoveredPoint.is_valid_reading ? 'var(--healthy)' : 'var(--fault)', marginTop: '2px' }}>
              Status: {hoveredPoint.validation_status ?? (hoveredPoint.is_valid_reading ? 'VALID' : 'INVALID')}
              {hoveredPoint.validation_reason ? ` — ${hoveredPoint.validation_reason}` : ''}
            </div>
          </div>
        ) : (
          <div
            style={{
              position: 'absolute',
              top: '6px',
              right: '6px',
              fontSize: 'var(--text-2xs)',
              color: 'var(--text-muted)',
              pointerEvents: 'none',
            }}
          >
            Hover plot for sample inspection
          </div>
        )}
      </div>
    </div>
  );
};
