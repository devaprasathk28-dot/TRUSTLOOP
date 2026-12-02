import type {
  AssessmentItem,
  DeviceSummary,
  EventHistoryItem,
  HealthStatus,
  OverviewSummary,
  SimulatorStatus,
  SimulatorStepResult,
  SystemStatus,
  TelemetryPoint,
} from '../types';

const BASE_URL = '/api';

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const errorText = await res.text().catch(() => 'Unknown error');
    throw new Error(`API Error ${res.status}: ${errorText || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  async getHealth(): Promise<HealthStatus> {
    const res = await fetch(`${BASE_URL}/health`);
    return handleResponse<HealthStatus>(res);
  },

  async getOverview(): Promise<OverviewSummary> {
    const res = await fetch(`${BASE_URL}/overview`);
    return handleResponse<OverviewSummary>(res);
  },

  async getDevices(): Promise<DeviceSummary[]> {
    const res = await fetch(`${BASE_URL}/devices`);
    return handleResponse<DeviceSummary[]>(res);
  },

  async getDeviceDetail(nodeId: string): Promise<DeviceSummary> {
    const res = await fetch(`${BASE_URL}/devices/${encodeURIComponent(nodeId)}`);
    return handleResponse<DeviceSummary>(res);
  },

  async getTelemetry(
    nodeId?: string,
    limit: number = 100,
    source?: string
  ): Promise<TelemetryPoint[]> {
    const params = new URLSearchParams();
    if (nodeId) params.append('node_id', nodeId);
    if (source && source !== 'all') params.append('source', source);
    params.append('limit', limit.toString());
    const res = await fetch(`${BASE_URL}/telemetry?${params.toString()}`);
    return handleResponse<TelemetryPoint[]>(res);
  },

  async getAssessments(
    nodeId?: string,
    decision?: string,
    limit: number = 50,
    offset: number = 0,
    source?: string
  ): Promise<AssessmentItem[]> {
    const params = new URLSearchParams();
    if (nodeId) params.append('node_id', nodeId);
    if (decision) params.append('decision', decision);
    if (source && source !== 'all') params.append('source', source);
    params.append('limit', limit.toString());
    params.append('offset', offset.toString());
    const res = await fetch(`${BASE_URL}/reliability/assessments?${params.toString()}`);
    return handleResponse<AssessmentItem[]>(res);
  },

  async getEvents(
    nodeId?: string,
    validationStatus?: string,
    decision?: string,
    search?: string,
    limit: number = 50,
    offset: number = 0,
    source?: string
  ): Promise<EventHistoryItem[]> {
    const params = new URLSearchParams();
    if (nodeId) params.append('node_id', nodeId);
    if (validationStatus) params.append('validation_status', validationStatus);
    if (decision) params.append('decision', decision);
    if (search) params.append('search', search);
    if (source && source !== 'all') params.append('source', source);
    params.append('limit', limit.toString());
    params.append('offset', offset.toString());
    const res = await fetch(`${BASE_URL}/events?${params.toString()}`);
    return handleResponse<EventHistoryItem[]>(res);
  },

  async getSystemStatus(): Promise<SystemStatus> {
    const res = await fetch(`${BASE_URL}/system/status`);
    return handleResponse<SystemStatus>(res);
  },

  // Simulator Endpoints
  async getSimulatorStatus(): Promise<SimulatorStatus> {
    const res = await fetch(`${BASE_URL}/simulator/status`);
    return handleResponse<SimulatorStatus>(res);
  },

  async startSimulator(req?: {
    scenario?: string;
    interval_s?: number;
    count?: number;
    node_id?: string;
  }): Promise<SimulatorStatus> {
    const res = await fetch(`${BASE_URL}/simulator/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req || {}),
    });
    return handleResponse<SimulatorStatus>(res);
  },

  async stopSimulator(): Promise<SimulatorStatus> {
    const res = await fetch(`${BASE_URL}/simulator/stop`, {
      method: 'POST',
    });
    return handleResponse<SimulatorStatus>(res);
  },

  async stepSimulator(req?: {
    scenario?: string;
    node_id?: string;
  }): Promise<SimulatorStepResult> {
    const res = await fetch(`${BASE_URL}/simulator/step`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req || {}),
    });
    return handleResponse<SimulatorStepResult>(res);
  },

  async resetSimulator(): Promise<SimulatorStatus> {
    const res = await fetch(`${BASE_URL}/simulator/reset`, {
      method: 'POST',
    });
    return handleResponse<SimulatorStatus>(res);
  },

  // AI/ML Model Endpoints
  async getModelStatus(): Promise<import('../types').ModelStatus> {
    const res = await fetch(`${BASE_URL}/model/status`);
    return handleResponse<import('../types').ModelStatus>(res);
  },

  async getAnomalyModelStatus(): Promise<any> {
    const res = await fetch(`${BASE_URL}/model/anomaly/status`);
    return handleResponse<any>(res);
  },

  async getModelEvaluation(): Promise<import('../types').ModelEvaluationReport> {
    const res = await fetch(`${BASE_URL}/model/evaluation`);
    return handleResponse<import('../types').ModelEvaluationReport>(res);
  },

  async getAnomalyEvaluation(): Promise<any> {
    const res = await fetch(`${BASE_URL}/model/anomaly/evaluation`);
    return handleResponse<any>(res);
  },
};

