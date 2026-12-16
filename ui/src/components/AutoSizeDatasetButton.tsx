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
  recommendedWidth: number;
  recommendedHeight: number;
  dominantAspectRatio: number;
  matchingAspectCount: number;
  averageCropPercent: number;
  worstCropPercent: number;
  matchingOutputCount: number;
  inspectionFailures: string[];
};

export default function AutoSizeDatasetButton({ datasetName, onComplete }: AutoSizeDatasetButtonProps) {
  const [busy, setBusy] = useState(false);

  const autoSize = async () => {
    setBusy(true);
    try {
      const analysis = (await apiClient.post<Analysis>('/api/datasets/autoSize', { datasetName, action: 'analyze' }))
        .data;
      const requestedSize = window.prompt(
        `${analysis.imageCount} still images found. ${analysis.matchingAspectCount} share the dominant ` +
          `${analysis.dominantAspectRatio.toFixed(3)}:1 aspect neighborhood.\n\n` +
          `The recommended ${analysis.recommendedWidth} x ${analysis.recommendedHeight} crop will remove ` +
          `${analysis.averageCropPercent.toFixed(1)}% on average; ` +
          `worst case ${analysis.worstCropPercent.toFixed(1)}%.\n\n` +
          `Vertical crops favor the upper part of each photograph to preserve faces.\n\n` +
          `Choose the common output size as WIDTHxHEIGHT (both multiples of 8):`,
        `${analysis.recommendedWidth}x${analysis.recommendedHeight}`,
      );
      if (requestedSize === null) return;
      const match = requestedSize.trim().match(/^(\d+)\s*[xX]\s*(\d+)$/);
      const width = match ? Number(match[1]) : NaN;
      const height = match ? Number(match[2]) : NaN;
      const invalidDimension = (value: number) =>
        !Number.isInteger(value) || value < 64 || value > 16384 || value % 8 !== 0;
      if (invalidDimension(width) || invalidDimension(height)) {
        window.alert('Enter WIDTHxHEIGHT using whole numbers from 64 to 16384, both divisible by 8.');
        return;
      }
      const confirmed = window.confirm(
        `Crop and resize ${analysis.imageCount} images to ${width} x ${height}?\n\n` +
          `Side crops are centered. Vertical crops preserve more of the top of the photograph: ` +
          `25% of the discarded area comes from above and 75% from below.\n\n` +
          `Captions are left alone. Matching latent and embedding caches are invalidated so the next run rebuilds ` +
          `them. Each original is replaced only after FFmpeg finishes its new file successfully.`,
      );
      if (!confirmed) return;

      const result = (await apiClient.post('/api/datasets/autoSize', { datasetName, action: 'apply', width, height }))
        .data as {
        processed: number;
        requested: number;
        width: number;
        height: number;
        invalidatedCacheFiles: number;
        failures: string[];
      };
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
      title="Detect the dataset's dominant aspect ratio, crop upward to preserve faces, and resize to one common resolution"
    >
      {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Crop className="w-4 h-4" />}
      <span className="hidden sm:inline">{busy ? 'Sizing...' : 'Auto Size'}</span>
      <span className="sm:hidden">{busy ? 'Sizing' : 'Size'}</span>
    </Button>
  );
}
