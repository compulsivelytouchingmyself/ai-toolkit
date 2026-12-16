export type ImageDimensions = { width: number; height: number };

export type CommonDimensions = {
  width: number;
  height: number;
  aspectRatio: number;
  sourceAspectRatio: number;
  matchingImages: number;
};

export type CropGeometry = {
  x: number;
  y: number;
  width: number;
  height: number;
  removedFraction: number;
};

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;

const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2) return sorted[middle];
  return (sorted[middle - 1] + sorted[middle]) / 2;
};

/**
 * Find the densest aspect-ratio neighborhood for reporting how many images
 * cluster around the dominant ratio.
 */
export function dominantAspectRatio(images: ImageDimensions[], tolerance = 0.08) {
  if (!images.length) throw new Error('At least one image is required');
  const ratios = images.map(image => image.width / image.height);
  const maxLogDistance = Math.log(1 + tolerance);
  let best: { members: number[]; error: number } | null = null;

  for (const candidate of ratios) {
    const members = ratios.filter(ratio => Math.abs(Math.log(ratio / candidate)) <= maxLogDistance);
    const center = median(members);
    const error = members.reduce((sum, ratio) => sum + Math.abs(Math.log(ratio / center)), 0);
    if (
      !best ||
      members.length > best.members.length ||
      (members.length === best.members.length && error < best.error)
    ) {
      best = { members, error };
    }
  }

  return { ratio: median(best!.members), matchingImages: best!.members.length };
}

/**
 * Recommend one common WIDTHxHEIGHT across all images:
 * - Target short edge averages the upper half of image short edges so smaller
 *   images scale up to match the larger images rather than shrinking large ones.
 * - Target aspect ratio minimizes total cropped area across all images.
 */
export function recommendCommonDimensions(images: ImageDimensions[], divisor = 64): CommonDimensions {
  if (!images.length) throw new Error('At least one image is required');

  const sortedShortEdges = images.map(image => Math.min(image.width, image.height)).sort((a, b) => a - b);
  const largerShortEdges = sortedShortEdges.slice(Math.floor(sortedShortEdges.length / 2));
  const shortEdge = Math.max(divisor, Math.round(mean(largerShortEdges) / divisor) * divisor);

  const ratios = images.map(image => image.width / image.height);
  const geometricMeanRatio = Math.exp(mean(ratios.map(ratio => Math.log(ratio))));
  const dominant = dominantAspectRatio(images);

  const candidateRatios = Array.from(
    new Set([
      ...ratios,
      median(ratios),
      geometricMeanRatio,
      dominant.ratio,
    ]),
  );

  const candidatePairs = new Map<string, { width: number; height: number }>();
  for (const ratio of candidateRatios) {
    let width: number;
    let height: number;
    if (ratio >= 1) {
      height = shortEdge;
      width = Math.max(divisor, Math.round((shortEdge * ratio) / divisor) * divisor);
    } else {
      width = shortEdge;
      height = Math.max(divisor, Math.round(shortEdge / ratio / divisor) * divisor);
    }
    candidatePairs.set(`${width}x${height}`, { width, height });
  }

  let bestPair: { width: number; height: number; avgCrop: number; maxCrop: number } | null = null;
  for (const { width, height } of candidatePairs.values()) {
    let totalCrop = 0;
    let maxCrop = 0;
    for (const image of images) {
      const removed = cropForAspectRatio(image.width, image.height, width, height).removedFraction;
      totalCrop += removed;
      if (removed > maxCrop) maxCrop = removed;
    }
    const avgCrop = totalCrop / images.length;
    if (
      !bestPair ||
      avgCrop < bestPair.avgCrop - 1e-9 ||
      (Math.abs(avgCrop - bestPair.avgCrop) <= 1e-9 && maxCrop < bestPair.maxCrop)
    ) {
      bestPair = { width, height, avgCrop, maxCrop };
    }
  }

  const chosen = bestPair!;
  const chosenRatio = chosen.width / chosen.height;
  const maxLogDistance = Math.log(1.08);
  const matchingImages = ratios.filter(ratio => Math.abs(Math.log(ratio / chosenRatio)) <= maxLogDistance).length;

  return {
    width: chosen.width,
    height: chosen.height,
    aspectRatio: chosenRatio,
    sourceAspectRatio: chosenRatio,
    matchingImages,
  };
}

const boundedInteger = (value: number, maximum: number) => Math.max(1, Math.min(maximum, Math.floor(value)));

/**
 * Crop to the target ratio before resizing. Side crops remain centered. When
 * height must be removed, verticalBias=0.25 removes 25% of the excess above
 * the crop and 75% below it, preserving faces in the upper part of portraits.
 */
export function cropForAspectRatio(
  sourceWidth: number,
  sourceHeight: number,
  targetWidth: number,
  targetHeight: number,
  verticalBias = 0.25,
): CropGeometry {
  const sourceRatio = sourceWidth / sourceHeight;
  const targetRatio = targetWidth / targetHeight;
  let width = sourceWidth;
  let height = sourceHeight;
  let x = 0;
  let y = 0;

  if (sourceRatio > targetRatio) {
    width = boundedInteger(sourceHeight * targetRatio, sourceWidth);
    x = Math.floor((sourceWidth - width) / 2);
  } else if (sourceRatio < targetRatio) {
    height = boundedInteger(sourceWidth / targetRatio, sourceHeight);
    y = Math.floor((sourceHeight - height) * Math.max(0, Math.min(1, verticalBias)));
  }

  return {
    x,
    y,
    width,
    height,
    removedFraction: 1 - (width * height) / (sourceWidth * sourceHeight),
  };
}
