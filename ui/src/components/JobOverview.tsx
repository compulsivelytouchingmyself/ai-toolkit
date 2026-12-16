import { Job } from '@prisma/client';
import useGPUInfo from '@/hooks/useGPUInfo';
import useCPUInfo from '@/hooks/useCPUInfo';
import GPUWidget from '@/components/GPUWidget';
import CPUWidget from '@/components/CPUWidget';
import FilesWidget from '@/components/FilesWidget';
import { getTotalSteps, rotateDatasetNow } from '@/utils/jobs';
import { Cpu, HardDrive, Info, Gauge, RefreshCw } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import useJobLog from '@/hooks/useJobLog';

interface JobOverviewProps {
  job: Job;
}

export default function JobOverview({ job }: JobOverviewProps) {
  const gpuIds = useMemo(() => {
    if (job.gpu_ids === 'mps') {
      return [0]; // For MPS, we can just return a single GPU ID since it's virtualized
    }
    return job.gpu_ids.split(',').map(id => parseInt(id));
  }, [job.gpu_ids]);
  const { log, status: statusLog, refresh: refreshLog } = useJobLog(job.id, 2000);
  const logRef = useRef<HTMLDivElement>(null);
  // Track whether we should auto-scroll to bottom
  const [isScrolledToBottom, setIsScrolledToBottom] = useState(true);
  console.log('job.gpu_ids', job.gpu_ids);
  const { gpuList, isGPUInfoLoaded } = useGPUInfo(gpuIds, 5000);
  const { cpuInfo, isCPUInfoLoaded } = useCPUInfo(5000);
  const totalSteps = getTotalSteps(job);
  const progress = (job.step / totalSteps) * 100;
  const isStopping = job.stop && job.status === 'running';
  const [rotatingTarget, setRotatingTarget] = useState<string | null>(null);

  useEffect(() => {
    setRotatingTarget(null);
  }, [job.rotation_state]);

  useEffect(() => {
    if (!rotatingTarget) return;
    const timer = setTimeout(() => setRotatingTarget(null), 3000);
    return () => clearTimeout(timer);
  }, [rotatingTarget]);

  const rotationEntries = useMemo(() => {
    if (!job.rotation_state) return [];
    try {
      const parsed = JSON.parse(job.rotation_state) as Record<string, any>;
      if (!parsed || typeof parsed !== 'object') return [];
      return Object.entries(parsed).map(([datasetId, info]) => {
        const activeShard = typeof info?.active_shard === 'number' ? info.active_shard : 0;
        const numShards = typeof info?.num_shards === 'number' ? info.num_shards : 1;
        const stepsInShard = typeof info?.steps_in_shard === 'number' ? info.steps_in_shard : 0;
        const switchCount = typeof info?.switch_count === 'number' ? info.switch_count : 0;
        const samplingWeight = typeof info?.sampling_weight === 'number' ? info.sampling_weight : 1.0;
        const rollingLoss = typeof info?.rolling_loss === 'number' ? info.rolling_loss : null;
        const slope = typeof info?.slope === 'number' ? info.slope : null;
        const activeSourceLabel = typeof info?.active_source_label === 'string' ? info.active_source_label : null;
        const activeSourceShard = typeof info?.active_source_shard === 'number' ? info.active_source_shard : null;
        return {
          datasetId: typeof info?.dataset_id === 'string' && info.dataset_id ? info.dataset_id : datasetId,
          label: String(info?.label || datasetId),
          activeShard,
          numShards,
          stepsInShard,
          switchCount,
          samplingWeight,
          triggerMode: String(info?.trigger_mode || 'manual'),
          rollingLoss,
          slope,
          activeSourceLabel,
          activeSourceShard,
        };
      });
    } catch {
      return [];
    }
  }, [job.rotation_state]);

  const handleRotate = async (target: string) => {
    setRotatingTarget(target);
    try {
      await rotateDatasetNow(job.id, target);
    } catch {
      setRotatingTarget(null);
    }
  };

  const logLines: string[] = useMemo(() => {
    // Log is already terminal-rendered by useJobLog — one entry per line.
    let splits: string[] = log.split('\n');

    // only return last 100 lines max
    const maxLines = 1000;
    if (splits.length > maxLines) {
      splits = splits.slice(splits.length - maxLines);
    }

    return splits;
  }, [log]);

  // Handle scroll events to determine if user has scrolled away from bottom
  const handleScroll = () => {
    if (logRef.current) {
      const { scrollTop, scrollHeight, clientHeight } = logRef.current;
      // Consider "at bottom" if within 10 pixels of the bottom
      const isAtBottom = scrollHeight - scrollTop - clientHeight < 10;
      setIsScrolledToBottom(isAtBottom);
    }
  };

  // Auto-scroll to bottom only if we were already at the bottom
  useEffect(() => {
    if (logRef.current && isScrolledToBottom) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [log, isScrolledToBottom]);

  const getStatusColor = (status: string) => {
    switch (status.toLowerCase()) {
      case 'running':
        return 'bg-emerald-500/10 text-emerald-500';
      case 'stopping':
        return 'bg-amber-500/10 text-amber-500';
      case 'stopped':
        return 'bg-gray-500/10 text-gray-400';
      case 'completed':
        return 'bg-blue-500/10 text-blue-500';
      case 'error':
        return 'bg-rose-500/10 text-rose-500';
      default:
        return 'bg-gray-500/10 text-gray-400';
    }
  };

  const jobType = job?.job_type || 'unknown';

  let status = job.status;
  if (isStopping) {
    status = 'stopping';
  }

  return (
    <div className="grid grid-cols-1 gap-4 md:gap-6 md:grid-cols-3">
      {/* Job Information Panel */}
      <div className="md:col-span-2 bg-gray-900 rounded-xl shadow-lg overflow-hidden border border-gray-800 flex flex-col">
        <div className="bg-gray-800 px-4 py-3 flex items-center justify-between">
          <h2 className="text-gray-100">
            <Info className="w-5 h-5 mr-2 -mt-1 text-amber-600 dark:text-amber-400 inline-block" /> {job.info}
          </h2>
          <span className={`px-3 py-1 rounded-full text-sm ${getStatusColor(job.status)}`}>{job.status}</span>
        </div>

        <div className="p-4 space-y-6 flex flex-col flex-grow">
          {/* Progress Bar */}
          {totalSteps > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
                <span className="text-gray-400">Progress</span>
                <span className="text-gray-200">
                  Step {job.step} of {totalSteps}
                </span>
              </div>
              <div className="w-full bg-gray-800 rounded-full h-2">
                <div className="h-2 rounded-full bg-blue-500 transition-all" style={{ width: `${progress}%` }} />
              </div>
            </div>
          )}

          {/* Job Info Grid */}
          <div className="grid gap-4 grid-cols-1 md:grid-cols-3">
            <div className="flex items-center space-x-4">
              <HardDrive className="w-5 h-5 text-blue-600 dark:text-blue-400" />
              <div>
                <p className="text-xs text-gray-400">Job Name</p>
                <p className="text-sm font-medium text-gray-200">{job.name}</p>
              </div>
            </div>

            <div className="flex items-center space-x-4">
              <Cpu className="w-5 h-5 text-purple-600 dark:text-purple-400" />
              <div>
                <p className="text-xs text-gray-400">Assigned GPUs</p>
                <p className="text-sm font-medium text-gray-200">GPUs: {job.gpu_ids}</p>
              </div>
            </div>

            <div className="flex items-center space-x-4">
              <Gauge className="w-5 h-5 text-green-600 dark:text-green-400" />
              <div>
                <p className="text-xs text-gray-400">Speed</p>
                <p className="text-sm font-medium text-gray-200">{job.speed_string == '' ? '?' : job.speed_string}</p>
              </div>
            </div>
          </div>

          {rotationEntries.length > 0 && (
            <div className="bg-gray-950/70 border border-gray-800 rounded-lg p-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-gray-300">
                  <RefreshCw className="w-3.5 h-3.5 text-blue-400" />
                  <span>Dataset Rotation</span>
                </div>
                {job.status === 'running' && !isStopping && (
                  <button
                    type="button"
                    disabled={rotatingTarget !== null}
                    onClick={() => handleRotate('all')}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs rounded bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-50 transition-colors"
                  >
                    <RefreshCw className={`w-3 h-3 ${rotatingTarget === 'all' ? 'animate-spin' : ''}`} />
                    <span>Rotate All</span>
                  </button>
                )}
              </div>
              <div className="space-y-1.5">
                {rotationEntries.map(entry => {
                  const isRotatingThis = rotatingTarget === entry.datasetId || rotatingTarget === 'all';
                  return (
                    <div
                      key={entry.datasetId}
                      className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded bg-gray-900/80 border border-gray-800/80 text-xs"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-medium text-gray-100">{entry.label}</span>
                        <span className="px-1.5 py-0.5 rounded bg-gray-800 text-gray-300">{entry.triggerMode}</span>
                        <span className="text-blue-300">
                          Group {entry.activeShard + 1}/{entry.numShards}
                        </span>
                        {entry.activeSourceLabel && (
                          <span className="text-violet-300">
                            Source: {entry.activeSourceLabel}
                            {entry.activeSourceShard !== null ? ` / shard ${entry.activeSourceShard + 1}` : ''}
                          </span>
                        )}
                        <span className="text-gray-400">Steps: {entry.stepsInShard}</span>
                        <span className="text-gray-400">Switches: {entry.switchCount}</span>
                        <span className="text-gray-400">Weight: {entry.samplingWeight.toFixed(2)}x</span>
                        {entry.rollingLoss !== null && (
                          <span className="text-emerald-300">Loss: {entry.rollingLoss.toFixed(4)}</span>
                        )}
                      </div>
                      {job.status === 'running' && !isStopping && (
                        <button
                          type="button"
                          disabled={rotatingTarget !== null}
                          onClick={() => handleRotate(entry.datasetId)}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 disabled:opacity-50 transition-colors"
                        >
                          <RefreshCw className={`w-3 h-3 ${isRotatingThis ? 'animate-spin' : ''}`} />
                          <span>Rotate</span>
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Log - Now using flex-grow to fill remaining space */}
          <div className="bg-gray-950 rounded-lg p-4 relative flex-grow min-h-60">
            <div
              ref={logRef}
              className="text-xs text-gray-300 absolute inset-0 p-4 overflow-y-auto"
              onScroll={handleScroll}
            >
              {statusLog === 'loading' && 'Loading log...'}
              {statusLog === 'error' && 'Error loading log'}
              {['success', 'refreshing'].includes(statusLog) && (
                <div>
                  {logLines.map((line, index) => {
                    return <pre key={index}>{line}</pre>;
                  })}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* GPU Widget Panel */}
      <div className="md:col-span-1">
        <div>{isCPUInfoLoaded && cpuInfo && <CPUWidget cpu={cpuInfo} />}</div>
        <div className="mt-4">{isGPUInfoLoaded && gpuList.length > 0 && <GPUWidget gpu={gpuList[0]} />}</div>
        {jobType === 'train' && (
          <div className="mt-4">
            <FilesWidget jobID={job.id} jobName={job.name} />
          </div>
        )}
      </div>
    </div>
  );
}
