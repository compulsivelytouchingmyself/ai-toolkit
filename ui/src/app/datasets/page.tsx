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
import { Loader2, Upload } from 'lucide-react';

type DatasetMediaStats = {
  images: number;
  videos: number;
};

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

  const importZip = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file || importingZip) return;

    setImportingZip(true);
    setImportProgress(0);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const result = await apiClient
        .post('/api/datasets/importZip', formData, {
          onUploadProgress: progress => {
            if (progress.total) setImportProgress(Math.round((progress.loaded / progress.total) * 100));
          },
        })
        .then(response => response.data as { name: string; fileCount: number });
      await refreshDatasets();
      router.push(`/datasets/${encodeURIComponent(result.name)}`);
    } catch (error: any) {
      const message = error?.response?.data?.error || error?.message || 'Failed to import dataset ZIP';
      window.alert(message);
    } finally {
      setImportingZip(false);
      setImportProgress(null);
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
            {importingZip && importProgress !== null ? `${importProgress}%` : '.zip'}
          </Button>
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
    </>
  );
}
