import React, { useCallback, useEffect, useState } from 'react';
import { api } from './api/client';
import { ApplicationShell } from './components/shell/ApplicationShell';
import { OverviewPage } from './pages/OverviewPage';
import { DevicesPage } from './pages/DevicesPage';
import { TelemetryPage } from './pages/TelemetryPage';
import { ReliabilityPage } from './pages/ReliabilityPage';
import { EventsPage } from './pages/EventsPage';
import { SettingsPage } from './pages/SettingsPage';
import type {
  AssessmentItem,
  DeviceSummary,
  EventHistoryItem,
  HealthStatus,
  NavigationTab,
  OverviewSummary,
  SimulatorStatus,
  SystemStatus,
  TelemetryPoint,
  TelemetrySourceFilter,
  Theme,
} from './types';

const getInitialTab = (): NavigationTab => {
  const hash = window.location.hash.replace('#', '').toLowerCase();
  if (hash === 'system-status' || hash === 'settings') return 'settings';
  if (['overview', 'devices', 'telemetry', 'reliability', 'events'].includes(hash)) {
    return hash as NavigationTab;
  }
  return 'overview';
};

export const App: React.FC = () => {
  // Theme state with localStorage persistence & OS fallback
  const [theme, setTheme] = useState<Theme>(() => {
    const saved = localStorage.getItem('trustloop_theme') as Theme | null;
    if (saved === 'dark' || saved === 'light') return saved;
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) {
      return 'light';
    }
    return 'dark';
  });

  const [activeTab, setActiveTab] = useState<NavigationTab>(getInitialTab);

  // Operational Data States
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [overview, setOverview] = useState<OverviewSummary | null>(null);
  const [devices, setDevices] = useState<DeviceSummary[]>([]);
  const [telemetry, setTelemetry] = useState<TelemetryPoint[]>([]);
  const [assessments, setAssessments] = useState<AssessmentItem[]>([]);
  const [events, setEvents] = useState<EventHistoryItem[]>([]);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [simulatorStatus, setSimulatorStatus] = useState<SimulatorStatus | null>(null);

  // Filters
  const [sourceFilter, setSourceFilter] = useState<TelemetrySourceFilter>('all');
  const [selectedNodeId, setSelectedNodeId] = useState<string | undefined>();
  const [telemetryLimit, setTelemetryLimit] = useState<number>(100);
  const [selectedDecision, setSelectedDecision] = useState<string | undefined>();
  const [eventSearch, setEventSearch] = useState<string>('');
  const [eventStatus, setEventStatus] = useState<string | undefined>();

  // Async States
  const [loading, setLoading] = useState<boolean>(true);
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false);
  const [isOffline, setIsOffline] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [lastSyncTime, setLastSyncTime] = useState<string>('');

  // Apply theme to DOM document
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('trustloop_theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  // Sync tab changes with browser URL hash
  const handleTabChange = useCallback((tab: NavigationTab) => {
    const normalized = tab === 'system-status' ? 'settings' : tab;
    setActiveTab(normalized);
    const hash = normalized === 'settings' ? 'system-status' : normalized;
    if (window.location.hash.replace('#', '') !== hash) {
      window.location.hash = hash;
    }
  }, []);

  // Listen for browser forward/back button navigation
  useEffect(() => {
    const handleHashChange = () => {
      const newTab = getInitialTab();
      setActiveTab(newTab);
    };
    window.addEventListener('hashchange', handleHashChange);
    return () => window.removeEventListener('hashchange', handleHashChange);
  }, []);

  // Primary data fetcher with resilient Promise.allSettled
  const loadData = useCallback(async (isManualRefresh = false) => {
    if (isManualRefresh) setIsRefreshing(true);

    try {
      const [hRes, ovRes, devRes, telRes, assRes, evRes, sysRes, simRes] = await Promise.allSettled([
        api.getHealth(),
        api.getOverview(),
        api.getDevices(),
        api.getTelemetry(selectedNodeId, telemetryLimit, sourceFilter),
        api.getAssessments(selectedNodeId, selectedDecision, 50, 0, sourceFilter),
        api.getEvents(selectedNodeId, eventStatus, selectedDecision, eventSearch || undefined, 50, 0, sourceFilter),
        api.getSystemStatus(),
        api.getSimulatorStatus(),
      ]);

      const anyFulfilled = [hRes, ovRes, devRes, telRes, assRes, evRes, sysRes].some(
        (r) => r.status === 'fulfilled'
      );

      if (!anyFulfilled) {
        setIsOffline(true);
        setError('Cannot connect to TRUSTLOOP backend API at http://127.0.0.1:8000. Ensure the FastAPI service is active.');
      } else {
        setIsOffline(false);
        setError(null);
        if (hRes.status === 'fulfilled') setHealth(hRes.value);
        if (ovRes.status === 'fulfilled') setOverview(ovRes.value);
        if (devRes.status === 'fulfilled') setDevices(devRes.value);
        if (telRes.status === 'fulfilled') setTelemetry(telRes.value);
        if (assRes.status === 'fulfilled') setAssessments(assRes.value);
        if (evRes.status === 'fulfilled') setEvents(evRes.value);
        if (sysRes.status === 'fulfilled') setSystemStatus(sysRes.value);
        if (simRes.status === 'fulfilled') setSimulatorStatus(simRes.value);

        setLastSyncTime(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }));
      }
    } catch (err: any) {
      setIsOffline(true);
      setError(err?.message || 'Failed to communicate with backend API');
    } finally {
      setLoading(false);
      if (isManualRefresh) setIsRefreshing(false);
    }
  }, [selectedNodeId, telemetryLimit, sourceFilter, selectedDecision, eventStatus, eventSearch]);

  // Initial load and filter change trigger
  useEffect(() => {
    const run = async () => {
      await loadData();
    };
    run();
  }, [loadData]);

  // Periodic polling every 5 seconds for telemetry freshness
  useEffect(() => {
    const interval = setInterval(() => {
      loadData();
    }, 5000);
    return () => clearInterval(interval);
  }, [loadData]);

  const handleSelectDeviceForTelemetry = (nodeId: string) => {
    setSelectedNodeId(nodeId);
    handleTabChange('telemetry');
  };

  return (
    <ApplicationShell
      activeTab={activeTab}
      onTabChange={handleTabChange}
      theme={theme}
      onThemeToggle={toggleTheme}
      overview={overview}
      systemStatus={systemStatus}
      onRefresh={() => loadData(true)}
      isRefreshing={isRefreshing}
      isOffline={isOffline}
      error={error}
      lastSyncTime={lastSyncTime}
    >
      {activeTab === 'overview' && (
        <OverviewPage
          overview={overview}
          telemetry={telemetry}
          recentAssessments={assessments}
          loading={loading}
          error={error}
          isOffline={isOffline}
          lastSyncTime={lastSyncTime}
          onRetry={() => loadData(true)}
          onNavigateTab={handleTabChange}
          simulatorStatus={simulatorStatus}
          onSimulatorStatusChange={setSimulatorStatus}
          onSimulatorTelemetryGenerated={() => loadData()}
        />
      )}

      {activeTab === 'devices' && (
        <DevicesPage
          devices={devices}
          loading={loading}
          error={error}
          isOffline={isOffline}
          onRetry={() => loadData(true)}
          onSelectDeviceForTelemetry={handleSelectDeviceForTelemetry}
        />
      )}

      {activeTab === 'telemetry' && (
        <TelemetryPage
          telemetry={telemetry}
          devices={devices}
          selectedNodeId={selectedNodeId}
          onSelectNode={setSelectedNodeId}
          sourceFilter={sourceFilter}
          onSourceFilterChange={setSourceFilter}
          limit={telemetryLimit}
          onLimitChange={setTelemetryLimit}
          loading={loading}
          error={error}
          isOffline={isOffline}
          onRetry={() => loadData(true)}
        />
      )}

      {activeTab === 'reliability' && (
        <ReliabilityPage
          assessments={assessments}
          selectedDecision={selectedDecision}
          onSelectDecision={setSelectedDecision}
          sourceFilter={sourceFilter}
          onSourceFilterChange={setSourceFilter}
          loading={loading}
          error={error}
          isOffline={isOffline}
          onRetry={() => loadData(true)}
        />
      )}

      {activeTab === 'events' && (
        <EventsPage
          events={events}
          search={eventSearch}
          onSearchChange={setEventSearch}
          selectedStatus={eventStatus}
          onStatusChange={setEventStatus}
          selectedDecision={selectedDecision}
          onDecisionChange={setSelectedDecision}
          sourceFilter={sourceFilter}
          onSourceFilterChange={setSourceFilter}
          loading={loading}
          error={error}
          isOffline={isOffline}
          onRetry={() => loadData(true)}
        />
      )}

      {(activeTab === 'settings' || activeTab === 'system-status') && (
        <SettingsPage
          systemStatus={systemStatus}
          health={health}
          theme={theme}
          onThemeToggle={toggleTheme}
          loading={loading}
          error={error}
          onRetry={() => loadData(true)}
        />
      )}
    </ApplicationShell>
  );
};

export default App;
