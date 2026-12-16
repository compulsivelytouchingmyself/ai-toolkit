'use client';

import { ChangeEvent, useEffect, useRef, useState } from 'react';
import { Modal } from '@/components/Modal';
import Link from 'next/link';
import { TextInput } from '@/components/formInputs';
import useDatasetList from '@/hooks/useDatasetList';
import { Button } from '@headlessui/react';
import { FaRegTrashAlt } from 'react-icons/fa';
import { openConfirm } from '@/components/ConfirmModal';
import { TopBar, MainContent } from '@/components/layout';
import UniversalTable, { TableColumn } from '@/components/UniversalTable';
import { apiClient } from '@/utils/api';
import { useRouter } from 'next/navigation';
import { CloudDownload, FileArchive, FolderOpen, Loader2, Search, Upload } from 'lucide-react';
import AutoSizeDatasetButton from '@/components/AutoSizeDatasetButton';

type DatasetMediaStats = {
  images: number;
  videos: number;
};

type HuggingFaceSourceType = 'auto' | 'bucket' | 'dataset';

type ScannedHuggingFaceItem =
  | {
      id: string;
      kind: 'zip';
      name: string;
      suggestedDatasetName: string;
      path: string;
      sizeBytes: number;
    }
  | {
      id: string;
      kind: 'dataset';
      name: string;
      suggestedDatasetName: string;
      path: string;
      sizeBytes: number;
      imageCount: number;
      videoCount: number;
      captionCount: number;
      hasLatents: boolean;
      hasThumbnails: boolean;
      fileCount: number;
    };

type HuggingFaceScanResponse = {
  repoId: string;
  sourceType: 'bucket' | 'dataset';
  totalEntries: number;
  items: ScannedHuggingFaceItem[];
  hasToken?: boolean;
};

type ZipUploadStatus = {
  uploadId: string;
  datasetName: string;
  size: number;
  uploadedBytes: number;
  status: 'uploading' | 'importing' | 'complete' | 'failed';
  result?: { name: string; fileCount: number };
  error?: string;
};

const ZIP_CHUNK_BYTES = 8 * 1024 * 1024;
const sleep = (milliseconds: number) => new Promise(resolve => setTimeout(resolve, milliseconds));

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value >= 10 || unitIndex === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[unitIndex]}`;
}

function formatMediaCount(stats?: DatasetMediaStats): string {
  if (!stats) return 'Waiting to scan...';
  const counts: string[] = [];
  if (stats.videos) counts.push(`${stats.videos} video${stats.videos === 1 ? '' : 's'}`);
  if (stats.images) counts.push(`${stats.images} picture${stats.images === 1 ? '' : 's'}`);
  return counts.length ? counts.join(' and ') : 'No media';
}

export default function Datasets() {
  const router = useRouter();
  const { datasets, status, refreshDatasets } = useDatasetList();
  const [newDatasetName, setNewDatasetName] = useState('');
  const [isNewDatasetModalOpen, setIsNewDatasetModalOpen] = useState(false);
  const [importingZip, setImportingZip] = useState(false);
  const [importProgress, setImportProgress] = useState<number | null>(null);
  const [importPhase, setImportPhase] = useState<'uploading' | 'processing'>('uploading');
  const [isHfModalOpen, setIsHfModalOpen] = useState(false);
  const [hfTarget, setHfTarget] = useState('');
  const [hfSourceType, setHfSourceType] = useState<HuggingFaceSourceType>('auto');
  const [hfScanning, setHfScanning] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [hfScanResult, setHfScanResult] = useState<HuggingFaceScanResponse | null>(null);
  const [hfDatasetNames, setHfDatasetNames] = useState<Record<string, string>>({});
  const [hfImportingId, setHfImportingId] = useState<string | null>(null);
  const [datasetStats, setDatasetStats] = useState<Record<string, DatasetMediaStats>>({});
  const zipInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();

    const loadAndRefreshStats = async () => {
      if (!datasets.length) {
        setDatasetStats({});
        return;
      }
      try {
        const cached = await apiClient
          .get('/api/datasets/stats', { signal: controller.signal })
          .then(response => response.data as Record<string, DatasetMediaStats | null>);
        if (cancelled) return;
        setDatasetStats(
          Object.fromEntries(
            Object.entries(cached).filter((entry): entry is [string, DatasetMediaStats] => !!entry[1]),
          ),
        );

        // Refresh one dataset at a time so a large collection never creates a burst of directory scans.
        for (const datasetName of datasets) {
          if (cancelled) return;
          try {
            const refreshed = await apiClient
              .post('/api/datasets/stats', { datasetName }, { signal: controller.signal })
              .then(response => response.data as DatasetMediaStats);
            if (cancelled) return;
            setDatasetStats(current => ({ ...current, [datasetName]: refreshed }));
          } catch (error: any) {
            if (!cancelled && error?.code !== 'ERR_CANCELED') {
              console.error(`Error refreshing media count for ${datasetName}:`, error);
            }
          }
        }
      } catch (error: any) {
        if (!cancelled && error?.code !== 'ERR_CANCELED') {
          console.error('Error fetching cached dataset media counts:', error);
        }
      }
    };

    void loadAndRefreshStats();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [datasets]);

  // Transform datasets array into rows with objects
  const tableRows = datasets.map(dataset => ({
    name: dataset,
    media: datasetStats[dataset],
    actions: dataset, // Pass full dataset name for actions
  }));

  const columns: TableColumn[] = [
    {
      title: 'Dataset Name',
      key: 'name',
      render: row => (
        <Link href={`/datasets/${row.name}`} className="text-gray-200 hover:text-gray-100">
          {row.name}
        </Link>
      ),
    },
    {
      title: 'Media',
      key: 'media',
      className: 'text-right whitespace-nowrap',
      render: row => <span className="text-sm text-gray-400">{formatMediaCount(row.media)}</span>,
    },
    {
      title: 'Actions',
      key: 'actions',
      className: 'w-20 text-right',
      render: row => (
        <button
          className="text-gray-200 hover:bg-red-600 p-2 rounded-full transition-colors"
          onClick={() => handleDeleteDataset(row.name)}
        >
          <FaRegTrashAlt />
        </button>
      ),
    },
  ];

  const handleDeleteDataset = (datasetName: string) => {
    openConfirm({
      title: 'Delete Dataset',
      message: `Are you sure you want to delete the dataset "${datasetName}"? This action cannot be undone.`,
      type: 'warning',
      confirmText: 'Delete',
      onConfirm: () => {
        apiClient
          .post('/api/datasets/delete', { name: datasetName })
          .then(() => {
            console.log('Dataset deleted:', datasetName);
            refreshDatasets();
          })
          .catch(error => {
            console.error('Error deleting dataset:', error);
          });
      },
    });
  };

  const handleCreateDataset = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const data = await apiClient.post('/api/datasets/create', { name: newDatasetName }).then(res => res.data);
      console.log('New dataset created:', data);
      refreshDatasets();
      setNewDatasetName('');
      setIsNewDatasetModalOpen(false);
    } catch (error) {
      console.error('Error creating new dataset:', error);
    }
  };

  const openNewDatasetModal = () => {
    openConfirm({
      title: 'New Dataset',
      message: 'Enter the name of the new dataset:',
      type: 'info',
      confirmText: 'Create',
      inputTitle: 'Dataset Name',
      onConfirm: async (name?: string) => {
        if (!name) {
          console.error('Dataset name is required.');
          return;
        }
        try {
          const data = await apiClient.post('/api/datasets/create', { name }).then(res => res.data);
          console.log('New dataset created:', data);
          if (data.name) {
            router.push(`/datasets/${data.name}`);
          } else {
            refreshDatasets();
          }
        } catch (error) {
          console.error('Error creating new dataset:', error);
        }
      },
    });
  };

  const openHfModal = () => {
    setHfError(null);
    setIsHfModalOpen(true);
  };

  const handleHfScan = async (e: React.FormEvent) => {
    e.preventDefault();
    if (hfScanning || hfImportingId) return;

    setHfScanning(true);
    setHfError(null);
    setHfScanResult(null);
    try {
      const data = await apiClient
        .post('/api/datasets/hf/scan', { target: hfTarget, sourceType: hfSourceType })
        .then(res => res.data as HuggingFaceScanResponse);
      setHfScanResult(data);
      const defaults: Record<string, string> = {};
      for (const item of data.items) {
        defaults[item.id] = item.suggestedDatasetName;
      }
      setHfDatasetNames(defaults);
    } catch (error: any) {
      setHfError(error?.response?.data?.error || error?.message || 'Failed to scan Hugging Face location');
    } finally {
      setHfScanning(false);
    }
  };

  const handleHfImport = async (item: ScannedHuggingFaceItem) => {
    if (!hfScanResult || hfImportingId) return;

    setHfImportingId(item.id);
    setHfError(null);
    try {
      const chosenName = (hfDatasetNames[item.id] || item.suggestedDatasetName).trim();
      const result = await apiClient
        .post('/api/datasets/hf/import', {
          repoId: hfScanResult.repoId,
          sourceType: hfScanResult.sourceType,
          kind: item.kind,
          path: item.path,
          datasetName: chosenName,
        })
        .then(res => res.data as { name: string; fileCount: number });
      await refreshDatasets();
      setIsHfModalOpen(false);
      router.push(`/datasets/${encodeURIComponent(result.name)}`);
    } catch (error: any) {
      setHfError(error?.response?.data?.error || error?.message || 'Failed to import from Hugging Face');
    } finally {
      setHfImportingId(null);
    }
  };

  const importZip = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file || importingZip) return;

    setImportingZip(true);
    setImportProgress(0);
    setImportPhase('uploading');
    const resumeKey = `aitk-dataset-zip:${file.name}:${file.size}:${file.lastModified}`;
    try {
      const previousUploadId = localStorage.getItem(resumeKey);
      let upload = await apiClient
        .post<ZipUploadStatus>(
          '/api/datasets/importZip?action=start',
          {
            fileName: file.name,
            size: file.size,
            lastModified: file.lastModified,
            resumeUploadId: previousUploadId,
          },
          { timeout: 0 },
        )
        .then(response => response.data);
      localStorage.setItem(resumeKey, upload.uploadId);

      let offset = Math.min(upload.uploadedBytes, file.size);
      setImportProgress(Math.round((offset / file.size) * 100));
      while (offset < file.size && upload.status === 'uploading') {
        const chunk = file.slice(offset, Math.min(offset + ZIP_CHUNK_BYTES, file.size));
        let uploaded = false;
        let lastError: any = null;

        for (let attempt = 0; attempt < 6 && !uploaded; attempt += 1) {
          try {
            upload = await apiClient
              .post<ZipUploadStatus>(
                `/api/datasets/importZip?action=chunk&uploadId=${encodeURIComponent(upload.uploadId)}&offset=${offset}`,
                chunk,
                { headers: { 'Content-Type': 'application/octet-stream' }, timeout: 0 },
              )
              .then(response => response.data);
            offset = upload.uploadedBytes;
            uploaded = true;
          } catch (error: any) {
            lastError = error;
            const confirmedOffset = Number(error?.response?.data?.uploadedBytes);
            if (Number.isSafeInteger(confirmedOffset) && confirmedOffset >= 0) {
              offset = confirmedOffset;
              uploaded = true;
              break;
            }
            try {
              upload = await apiClient
                .get<ZipUploadStatus>(`/api/datasets/importZip?uploadId=${encodeURIComponent(upload.uploadId)}`)
                .then(response => response.data);
              if (upload.uploadedBytes > offset) {
                offset = upload.uploadedBytes;
                uploaded = true;
                break;
              }
            } catch { }
            if (attempt < 5) await sleep(Math.min(1000 * 2 ** attempt, 10_000));
          }
        }
        if (!uploaded) throw lastError || new Error('The ZIP upload could not reconnect');
        setImportProgress(Math.round((offset / file.size) * 100));
      }

      setImportPhase('processing');
      const finishUrl = `/api/datasets/importZip?action=finish&uploadId=${encodeURIComponent(upload.uploadId)}`;
      try {
        upload = await apiClient.post<ZipUploadStatus>(finishUrl, null, { timeout: 0 }).then(response => response.data);
      } catch {
        // The import may have completed even if its response was lost. Status polling
        // turns that ambiguous network failure into a confirmed result.
      }

      for (let poll = 0; upload.status !== 'complete' && poll < 900; poll += 1) {
        if (upload.status === 'failed') throw new Error(upload.error || 'Failed to import dataset ZIP');
        await sleep(2000);
        try {
          upload = await apiClient
            .get<ZipUploadStatus>(`/api/datasets/importZip?uploadId=${encodeURIComponent(upload.uploadId)}`)
            .then(response => response.data);
          if (upload.status === 'uploading' && upload.uploadedBytes === upload.size) {
            upload = await apiClient.post<ZipUploadStatus>(finishUrl, null, { timeout: 0 }).then(response => response.data);
          }
        } catch {
          // Keep polling through brief connection losses; the staged upload remains on disk.
        }
      }
      if (upload.status !== 'complete') {
        throw new Error('The ZIP is safely staged, but the import is still processing. Select the same file to reconnect.');
      }

      const result = upload.result || { name: upload.datasetName, fileCount: 0 };
      localStorage.removeItem(resumeKey);
      await refreshDatasets();
      router.push(`/datasets/${encodeURIComponent(result.name)}`);
    } catch (error: any) {
      const message = error?.response?.data?.error || error?.message || 'Failed to import dataset ZIP';
      window.alert(message);
    } finally {
      setImportingZip(false);
      setImportProgress(null);
      setImportPhase('uploading');
    }
  };

  return (
    <>
      <TopBar>
        <div>
          <h1 className="text-base sm:text-lg">Datasets</h1>
        </div>
        <div className="flex-1"></div>
        <div className="flex items-center gap-2">
          <input ref={zipInputRef} type="file" accept=".zip,application/zip" className="hidden" onChange={importZip} />
          <Button
            className="text-white bg-violet-700 px-2 sm:px-3 py-1 rounded-md hover:bg-violet-600 disabled:opacity-60 transition-colors text-sm sm:text-base whitespace-nowrap inline-flex items-center gap-1.5"
            disabled={importingZip}
            onClick={() => zipInputRef.current?.click()}
            title="Import a dataset ZIP; the ZIP filename becomes the dataset name"
          >
            {importingZip ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
            {importingZip && importPhase === 'processing'
              ? 'Processing…'
              : importingZip && importProgress !== null
                ? `${importProgress}%`
                : '.zip'}
          </Button>
          <Button
            className="text-white bg-amber-700 px-2 sm:px-3 py-1 rounded-md hover:bg-amber-600 disabled:opacity-60 transition-colors text-sm sm:text-base whitespace-nowrap inline-flex items-center gap-1.5"
            disabled={importingZip || Boolean(hfImportingId)}
            onClick={openHfModal}
            title="Scan and import a dataset or ZIP directly from Hugging Face on the backend"
          >
            <CloudDownload className="w-4 h-4" />
            <span className="hidden sm:inline">Hugging Face</span>
            <span className="sm:hidden">HF</span>
          </Button>
          <AutoSizeDatasetButton
            datasetNames={datasets}
            disabled={datasets.length === 0 || importingZip || Boolean(hfImportingId)}
            onComplete={() => void refreshDatasets()}
          />
          <Button
            className="text-white bg-slate-600 px-2 sm:px-3 py-1 rounded-md hover:bg-slate-500 transition-colors text-sm sm:text-base whitespace-nowrap"
            onClick={() => openNewDatasetModal()}
          >
            <span className="sm:hidden">+ New</span>
            <span className="hidden sm:inline">New Dataset</span>
          </Button>
        </div>
      </TopBar>

      <MainContent>
        <UniversalTable
          columns={columns}
          rows={tableRows}
          isLoading={status === 'loading'}
          onRefresh={refreshDatasets}
        />
      </MainContent>

      <Modal
        isOpen={isNewDatasetModalOpen}
        onClose={() => setIsNewDatasetModalOpen(false)}
        title="New Dataset"
        size="md"
      >
        <div className="space-y-4 text-gray-200">
          <form onSubmit={handleCreateDataset}>
            <div className="text-sm text-gray-400">
              This will create a new folder with the name below in your dataset folder.
            </div>
            <div className="mt-4">
              <TextInput label="Dataset Name" value={newDatasetName} onChange={value => setNewDatasetName(value)} />
            </div>

            <div className="mt-6 flex justify-end space-x-3">
              <button
                type="button"
                className="rounded-md bg-gray-700 px-4 py-2 text-gray-200 hover:bg-gray-600 focus:outline-none focus:ring-2 focus:ring-gray-500"
                onClick={() => setIsNewDatasetModalOpen(false)}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded-md bg-blue-600 px-4 py-2 text-white hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                Confirm
              </button>
            </div>
          </form>
        </div>
      </Modal>

      <Modal
        isOpen={isHfModalOpen}
        onClose={() => {
          if (!hfImportingId) setIsHfModalOpen(false);
        }}
        title="Import from Hugging Face"
        size="lg"
        closeOnOverlayClick={!hfImportingId}
      >
        <div className="space-y-4 text-gray-200">
          <p className="text-sm text-gray-400">
            Enter a Hugging Face <code className="text-gray-300">username/repo</code> (bucket or dataset) or URL.
            Downloads run directly on the backend using your{' '}
            <Link href="/settings" className="text-amber-400 hover:underline">
              Settings Hugging Face token
            </Link>
            .
          </p>

          <form onSubmit={handleHfScan} className="space-y-3">
            <div className="flex flex-col sm:flex-row gap-2">
              <div className="flex-1">
                <TextInput
                  label="Repository or Bucket"
                  value={hfTarget}
                  onChange={value => setHfTarget(value)}
                  placeholder="username/my-datasets or hf://buckets/username/bucket"
                  disabled={hfScanning || Boolean(hfImportingId)}
                />
              </div>
              <div className="sm:w-36">
                <label className="block text-xs font-medium text-gray-300 mb-1">Type</label>
                <select
                  value={hfSourceType}
                  onChange={e => setHfSourceType(e.target.value as HuggingFaceSourceType)}
                  disabled={hfScanning || Boolean(hfImportingId)}
                  className="w-full px-3 py-2 bg-gray-800 border border-gray-700 rounded-md text-sm text-gray-200 focus:outline-none focus:ring-2 focus:ring-amber-500"
                >
                  <option value="auto">Auto</option>
                  <option value="bucket">Bucket</option>
                  <option value="dataset">Dataset</option>
                </select>
              </div>
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={hfScanning || Boolean(hfImportingId) || !hfTarget.trim()}
                className="inline-flex items-center gap-1.5 rounded-md bg-amber-700 px-4 py-2 text-sm font-medium text-white hover:bg-amber-600 disabled:opacity-60 transition-colors"
              >
                {hfScanning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
                {hfScanning ? 'Scanning...' : 'Scan'}
              </button>
            </div>
          </form>

          {hfError && (
            <div className="rounded-md border border-red-700/60 bg-red-950/50 px-3 py-2 text-sm text-red-200">
              {hfError}
            </div>
          )}

          {hfScanResult && (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs text-gray-400 border-b border-gray-700 pb-2">
                <span>
                  Scanned <strong className="text-gray-200">{hfScanResult.repoId}</strong> ({hfScanResult.sourceType}) —{' '}
                  {hfScanResult.totalEntries.toLocaleString()} entries
                </span>
                <span>{hfScanResult.items.length} importable</span>
              </div>

              {hfScanResult.items.length === 0 ? (
                <div className="rounded-md bg-gray-800/60 p-4 text-sm text-gray-400 text-center">
                  No <code className="text-gray-300">.zip</code> archives or dataset folders (media + captions) were
                  found.
                </div>
              ) : (
                <div className="max-h-80 overflow-y-auto space-y-2 pr-1">
                  {hfScanResult.items.map(item => {
                    const isImportingThis = hfImportingId === item.id;
                    return (
                      <div
                        key={item.id}
                        className="rounded-md border border-gray-700 bg-gray-800/70 p-3 flex flex-col sm:flex-row sm:items-center gap-3"
                      >
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2">
                            {item.kind === 'zip' ? (
                              <FileArchive className="w-4 h-4 text-violet-400 shrink-0" />
                            ) : (
                              <FolderOpen className="w-4 h-4 text-amber-400 shrink-0" />
                            )}
                            <span className="font-medium text-sm text-gray-100 truncate" title={item.path || item.name}>
                              {item.path || item.name}
                            </span>
                            <span className="text-xs px-1.5 py-0.5 rounded bg-gray-700 text-gray-300 shrink-0">
                              {item.kind === 'zip' ? 'ZIP' : 'Dataset'}
                            </span>
                          </div>
                          <div className="mt-1 text-xs text-gray-400 flex flex-wrap gap-x-3 gap-y-1">
                            <span>{formatBytes(item.sizeBytes)}</span>
                            {item.kind === 'dataset' && (
                              <>
                                <span>
                                  {item.imageCount} img, {item.videoCount} vid, {item.captionCount} txt
                                </span>
                                {item.hasLatents && <span className="text-emerald-400">+ latents</span>}
                                {item.hasThumbnails && <span className="text-sky-400">+ thumbnails</span>}
                              </>
                            )}
                          </div>
                        </div>

                        <div className="flex items-center gap-2 shrink-0">
                          <input
                            type="text"
                            value={hfDatasetNames[item.id] ?? item.suggestedDatasetName}
                            onChange={e => setHfDatasetNames(prev => ({ ...prev, [item.id]: e.target.value }))}
                            disabled={Boolean(hfImportingId)}
                            aria-label="Local dataset name"
                            title="Local dataset folder name"
                            className="w-36 px-2.5 py-1.5 bg-gray-900 border border-gray-700 rounded text-xs text-gray-200 focus:outline-none focus:ring-1 focus:ring-amber-500"
                          />
                          <button
                            type="button"
                            disabled={Boolean(hfImportingId)}
                            onClick={() => handleHfImport(item)}
                            className="inline-flex items-center gap-1.5 rounded bg-violet-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-violet-600 disabled:opacity-60 transition-colors"
                          >
                            {isImportingThis ? (
                              <>
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                Importing...
                              </>
                            ) : (
                              <>
                                <CloudDownload className="w-3.5 h-3.5" />
                                Import
                              </>
                            )}
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </Modal>
    </>
  );
}
