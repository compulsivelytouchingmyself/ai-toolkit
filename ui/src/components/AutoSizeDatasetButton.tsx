'use client';

import { useState } from 'react';
import { Button } from '@headlessui/react';
import { Crop, Loader2 } from 'lucide-react';
import { apiClient } from '@/utils/api';

type AutoSizeDatasetButtonProps = {
  datasetName: string;
  onComplete?: () => void;
};

type Analysis = {
  imageCount: number;
  recommendedSize: number;
  averageCropPercent: number;
  worstCropPercent: number;
  alreadySquareCount: number;
  inspectionFailures: string[];
};

export default function AutoSizeDatasetButton({ datasetName, onComplete }: AutoSizeDatasetButtonProps) {
  const [busy, setBusy] = useState(false);

  const autoSize = async () => {
    setBusy(true);
    try {
      const analysis = (
        await apiClient.post<Analysis>('/api/datasets/autoSize', { datasetName, action: 'analyze' })
      ).data;
      const requestedSize = window.prompt(
        `${analysis.imageCount} still images found (${analysis.alreadySquareCount} already square).\n\n` +
          `A centered square crop will remove ${analysis.averageCropPercent.toFixed(1)}% on average; ` +
          `worst case ${analysis.worstCropPercent.toFixed(1)}%.\n\n` +
          `Choose the common square output size (multiple of 8):`,
        String(analysis.recommendedSize),
      );
      if (requestedSize === null) return;
      const size = Number(requestedSize.trim());
      if (!Number.isInteger(size) || size < 64 || size > 16384 || size % 8 !== 0) {
        window.alert('Square size must be a whole number from 64 to 16384, divisible by 8.');
        return;
      }
      const confirmed = window.confirm(
        `Crop and resize ${analysis.imageCount} images to ${size} x ${size}?\n\n` +
          `Captions are left alone. Matching latent and embedding caches are invalidated so the next run rebuilds ` +
          `them. Each original is replaced only after FFmpeg finishes its new file successfully.`,
      );
      if (!confirmed) return;

      const result = (
        await apiClient.post('/api/datasets/autoSize', { datasetName, action: 'apply', size })
      ).data as { processed: number; requested: number; invalidatedCacheFiles: number; failures: string[] };
      const failureText = result.failures.length
        ? `\n\n${result.failures.length} problem(s):\n${result.failures.slice(0, 8).join('\n')}`
        : '';
      window.alert(
        `Auto Size completed: ${result.processed}/${result.requested} images replaced; ` +
          `${result.invalidatedCacheFiles} stale cache file(s) removed.${failureText}`,
      );
      onComplete?.();
    } catch (error: any) {
      const message = error?.response?.data?.error || error?.message || 'Auto Size failed';
      window.alert(message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Button
      disabled={busy}
      className="text-white bg-emerald-700 hover:bg-emerald-600 disabled:opacity-60 px-2 sm:px-3 py-1 rounded-md text-sm sm:text-base whitespace-nowrap inline-flex items-center gap-1.5"
      onClick={autoSize}
      title="Preview a minimal centered square crop, then resize every still image to one common resolution"
    >
      {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Crop className="w-4 h-4" />}
      <span className="hidden sm:inline">{busy ? 'Sizing...' : 'Auto Size'}</span>
      <span className="sm:hidden">{busy ? 'Sizing' : 'Size'}</span>
    </Button>
  );
}
