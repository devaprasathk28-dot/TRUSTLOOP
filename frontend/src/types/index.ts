export type Theme = 'dark' | 'light';

export type NavigationTab =
  | 'overview'
  | 'devices'
  | 'telemetry'
  | 'reliability'
  | 'events'
  | 'settings'
  | 'system-status';


export interface HealthStatus {
  status: string;
  database_connected: boolean;
  total_messages: number;
  total_assessments: number;
  timestamp: string;
}

export interface OverviewSummary {
  gateway_status: string;
  total_devices: number;
  online_devices: number;
  offline_devices: number;
  total_telemetry_records: number;
  assessments_breakdown: Record<string, number>;
  avg_reliability_score: number;
  last_received_at: string | null;
  freshness_seconds: number | null;
  is_live_data: boolean;
  ingestion_errors_count?: number;
  sensor_faults_count?: number;
  latest_incident?: {
    id: number;
    message_id: number | null;
    received_at: string;
    node_id: string;
    decision: string;
    score: number;
    reason: string;
    is_ingestion_fault: boolean;
  } | null;
}

export interface DeviceSummary {
  node_id: string;
  is_online: boolean;
  last_seen_at: string | null;
  seconds_since_seen: number | null;
  latest_seq: number | null;
  latest_uptime_ms: number | null;
  sensor_1_c: number | null;
  sensor_1_valid: boolean | null;
  sensor_2_c: number | null;
  sensor_2_valid: boolean | null;
  temp_diff_c: number | null;
  latest_decision: string | null;
  latest_reliability_score: number | null;
  total_messages: number;
  is_simulated?: boolean;
}

export interface TelemetryPoint {
  id: number;
  received_at: string;
  node_id: string | null;
  sequence_number: number | null;
  uptime_ms: number | null;
  sensor_1_c: number | null;
  sensor_1_valid: boolean | null;
  sensor_2_c: number | null;
  sensor_2_valid: boolean | null;
  temp_diff_c: number | null;
  is_valid_reading: boolean;
  validation_status?: string;
  validation_reason?: string | null;
  is_simulated?: boolean;
  is_packet_gap_prior?: boolean;
}

export interface DiagnosticCheckDetail {
  name: string;
  passed: boolean;
  penalty: number;
  reason: string;
  metrics: Record<string, any>;
}

export interface AssessmentItem {
  id: number;
  message_id: number | null;
  received_at: string;
  node_id: string | null;
  decision: 'NORMAL' | 'REAL EVENT' | 'SENSOR FAULT' | 'UNCERTAIN' | string;
  reliability_score: number;
  score_type: string;
  primary_reason: string;
  reasons: string[];
  diagnostics: {
    checks?: DiagnosticCheckDetail[];
    metrics?: Record<string, any>;
    [key: string]: any;
  };
  sensor_1_c: number | null;
  sensor_2_c: number | null;
  seq: number | null;
  validation_status?: string | null;
  validation_reason?: string | null;
  is_ingestion_fault?: boolean;
  is_simulated?: boolean;
}

export interface EventHistoryItem {
  id: number;
  received_at: string;
  topic: string;
  node_id: string | null;
  sequence_number: number | null;
  uptime_ms: number | null;
  sensor_1_c: number | null;
  sensor_2_c: number | null;
  validation_status: 'VALID' | 'WARNING' | 'INVALID' | string;
  validation_reason: string;
  decision: string | null;
  reliability_score: number | null;
  primary_reason: string | null;
  raw_payload: string;
  is_simulated?: boolean;
}

export interface SystemStatus {
  api_version: string;
  python_version: string;
  database_path: string;
  database_size_bytes: number;
  mqtt_host: string;
  mqtt_port: number;
  mqtt_topic: string;
  online_threshold_seconds: number;
  broker_reachable?: boolean;
  broker_latency_ms?: number | null;
  broker_probed_at?: string | null;
  gateway_status?: string;
  last_message_received_at?: string | null;
  total_messages_count?: number;
  total_assessments_count?: number;
}

export type TelemetrySourceFilter = 'all' | 'physical' | 'simulated';

export type SimulatorScenario = 'normal' | 'drift' | 'flatline' | 'missing' | 'disagreement';

export interface SimulatorStatus {
  running: boolean;
  scenario: string;
  node_id: string;
  interval_s: number;
  step_count: number;
  seq: number;
  uptime_ms: number;
  last_message_id?: number | null;
  last_payload?: Record<string, any> | null;
  last_assessment?: Record<string, any> | null;
}

export interface SimulatorStepResult {
  message_id: number;
  payload: Record<string, any>;
  assessment: AssessmentItem;
}
