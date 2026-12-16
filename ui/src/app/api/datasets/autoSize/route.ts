import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { spawn } from 'child_process';
import { randomUUID } from 'crypto';
import { getDatasetsRoot } from '@/server/settings';
import { cropForAspectRatio, recommendCommonDimensions } from '@/server/datasetAutoSize';

export const runtime = 'nodejs';
export const maxDuration = 300;

const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.webp']);
const SKIPPED_DIRECTORIES = new Set([
  '_controls',
  'cache',
  'caches',
  'latents',
  'text_embeds',
  'text_embeddings',
  'thumbs',
  'thumbnails',
]);

type ImageInfo = {
  datasetName: string;
  filePath: string;
  relativePath: string;
  width: number;
  height: number;
};

function toolkitRoot(): string {
  const cwd = process.cwd();
  if (path.basename(cwd).toLowerCase() === 'ui') return path.dirname(cwd);
  return cwd;
}

function bundledTool(name: 'ffmpeg' | 'ffprobe'): string {
  const executable = process.platform === 'win32' ? `${name}.exe` : name;
  const local = path.join(toolkitRoot(), '.ffmpeg', 'bin', executable);
  return fs.existsSync(local) ? local : name;
}

function ffmpegEnvironment(): NodeJS.ProcessEnv {
  const root = toolkitRoot();
  const libDir = path.join(root, '.ffmpeg', 'lib');
  if (process.platform !== 'linux' || !fs.existsSync(libDir)) return process.env;
  const prior = process.env.LD_LIBRARY_PATH;
  return { ...process.env, LD_LIBRARY_PATH: prior ? `${libDir}${path.delimiter}${prior}` : libDir };
}

function runTool(executable: string, args: string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    const child = spawn(executable, args, {
      env: ffmpegEnvironment(),
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', chunk => (stdout += chunk.toString()));
    child.stderr.on('data', chunk => (stderr += chunk.toString()));
    child.on('error', reject);
    child.on('close', code => {
      if (code === 0) resolve(stdout);
      else reject(new Error(stderr.trim() || `${path.basename(executable)} exited with code ${code}`));
    });
  });
}

async function findImages(dir: string, root: string, visited = new Set<string>()): Promise<string[]> {
  const real = await fs.promises.realpath(dir).catch(() => dir);
  if (visited.has(real)) return [];
  visited.add(real);

  const entries = await fs.promises.readdir(dir, { withFileTypes: true });
  const images: string[] = [];
  const subdirectories: string[] = [];

  for (const entry of entries) {
    if (entry.name.startsWith('.')) continue;
    const itemPath = path.join(dir, entry.name);
    let isDirectory = entry.isDirectory();
    let isFile = entry.isFile();
    if (entry.isSymbolicLink()) {
      const stat = await fs.promises.stat(itemPath).catch(() => null);
      isDirectory = Boolean(stat?.isDirectory());
      isFile = Boolean(stat?.isFile());
    }
    if (isDirectory) {
      if (SKIPPED_DIRECTORIES.has(entry.name.toLowerCase())) continue;
      const resolved = await fs.promises.realpath(itemPath).catch(() => path.resolve(itemPath));
      if (resolved !== root && !resolved.startsWith(root + path.sep)) continue;
      subdirectories.push(itemPath);
    } else if (isFile && IMAGE_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
      const resolved = await fs.promises.realpath(itemPath).catch(() => path.resolve(itemPath));
      if (resolved === root || resolved.startsWith(root + path.sep)) images.push(itemPath);
    }
  }

  for (const subdirectory of subdirectories) {
    images.push(...(await findImages(subdirectory, root, visited)));
  }
  return images;
}

async function inspectImage(filePath: string, datasetFolder: string, datasetName: string): Promise<ImageInfo> {
  const raw = await runTool(bundledTool('ffprobe'), [
    '-v',
    'error',
    '-select_streams',
    'v:0',
    '-show_entries',
    'stream=width,height',
    '-of',
    'json',
    filePath,
  ]);
  const parsed = JSON.parse(raw);
  const stream = parsed?.streams?.[0];
  const width = Number(stream?.width);
  const height = Number(stream?.height);
  if (!Number.isFinite(width) || !Number.isFinite(height) || width < 1 || height < 1) {
    throw new Error('FFprobe did not return valid image dimensions');
  }
  const rel = path.relative(datasetFolder, filePath);
  return {
    datasetName,
    filePath,
    relativePath: `${datasetName}/${rel}`,
    width,
    height,
  };
}

async function inventory(
  datasetFolder: string,
  datasetName: string,
): Promise<{ images: ImageInfo[]; failures: string[] }> {
  const realRoot = await fs.promises.realpath(datasetFolder);
  const files = (await findImages(datasetFolder, realRoot)).sort((a, b) => a.localeCompare(b));
  const images: ImageInfo[] = [];
  const failures: string[] = [];
  // Deliberately sequential: dataset preparation should not swamp a small workstation.
  for (const filePath of files) {
    try {
      images.push(await inspectImage(filePath, datasetFolder, datasetName));
    } catch (error) {
      failures.push(
        `${datasetName}/${path.relative(datasetFolder, filePath)}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
  }
  return { images, failures };
}

async function resolveTargetDatasets(datasetsRoot: string, body: any): Promise<string[]> {
  if (Array.isArray(body?.datasetNames) && body.datasetNames.length > 0) {
    return body.datasetNames
      .filter((name: unknown): name is string => typeof name === 'string' && name.trim() !== '')
      .map((name: string) => name.trim());
  }
  if (typeof body?.datasetName === 'string' && body.datasetName.trim() !== '') {
    return [body.datasetName.trim()];
  }
  const entries = await fs.promises.readdir(datasetsRoot, { withFileTypes: true });
  return entries
    .filter(entry => entry.isDirectory() && !entry.name.startsWith('.'))
    .map(entry => entry.name)
    .sort((a, b) => a.localeCompare(b));
}

async function invalidateImageCaches(image: ImageInfo): Promise<{ removed: number; failures: string[] }> {
  const stem = path.basename(image.filePath, path.extname(image.filePath));
  const cacheDirectories = ['_latent_cache', '_clip_vision_cache', '_t_e_cache'];
  let removed = 0;
  const failures: string[] = [];
  for (const directoryName of cacheDirectories) {
    const directory = path.join(path.dirname(image.filePath), directoryName);
    const entries = await fs.promises.readdir(directory, { withFileTypes: true }).catch(() => []);
    for (const entry of entries) {
      if (!entry.isFile() || !entry.name.startsWith(`${stem}_`) || !entry.name.endsWith('.safetensors')) continue;
      try {
        await fs.promises.unlink(path.join(directory, entry.name));
        removed += 1;
      } catch (error) {
        failures.push(
          `${path.join(directoryName, entry.name)}: ${error instanceof Error ? error.message : String(error)}`,
        );
      }
    }
  }
  return { removed, failures };
}

async function replaceWithCommonSize(
  image: ImageInfo,
  width: number,
  height: number,
): Promise<{ invalidatedCacheFiles: number; cacheFailures: string[] }> {
  const extension = path.extname(image.filePath);
  const stem = path.basename(image.filePath, extension);
  const token = randomUUID();
  const temporary = path.join(path.dirname(image.filePath), `.${stem}.aitk-autosize-${token}${extension}`);
  const backup = path.join(path.dirname(image.filePath), `.${stem}.aitk-autosize-backup-${token}${extension}`);
  const crop = cropForAspectRatio(image.width, image.height, width, height);
  const filter = `crop=${crop.width}:${crop.height}:${crop.x}:${crop.y},scale=${width}:${height}:flags=lanczos,setsar=1`;
  const args = [
    '-hide_banner',
    '-loglevel',
    'error',
    '-y',
    '-i',
    image.filePath,
    '-map_metadata',
    '0',
    '-vf',
    filter,
    '-frames:v',
    '1',
  ];
  if (['.jpg', '.jpeg'].includes(extension.toLowerCase())) args.push('-q:v', '2');
  if (extension.toLowerCase() === '.webp') args.push('-quality', '95');
  args.push(temporary);

  try {
    await runTool(bundledTool('ffmpeg'), args);
    await fs.promises.rename(image.filePath, backup);
    try {
      await fs.promises.rename(temporary, image.filePath);
      await fs.promises.unlink(backup);
    } catch (error) {
      await fs.promises.rename(backup, image.filePath).catch(() => undefined);
      throw error;
    }
  } finally {
    await fs.promises.unlink(temporary).catch(() => undefined);
  }
  const invalidation = await invalidateImageCaches(image);
  return {
    invalidatedCacheFiles: invalidation.removed,
    cacheFailures: invalidation.failures,
  };
}

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const action = body?.action;
    if (action !== 'analyze' && action !== 'apply') {
      return NextResponse.json({ error: 'Action must be analyze or apply' }, { status: 400 });
    }

    const datasetsRoot = path.resolve(await getDatasetsRoot());
    const targetDatasetNames = await resolveTargetDatasets(datasetsRoot, body);
    if (targetDatasetNames.length === 0) {
      return NextResponse.json({ error: 'No datasets were found to analyze' }, { status: 404 });
    }

    const images: ImageInfo[] = [];
    const inspectionFailures: string[] = [];
    let inspectedDatasets = 0;

    for (const datasetName of targetDatasetNames) {
      const datasetFolder = path.resolve(datasetsRoot, datasetName);
      if (path.dirname(datasetFolder) !== datasetsRoot || datasetFolder === datasetsRoot) {
        return NextResponse.json({ error: `Invalid dataset name: ${datasetName}` }, { status: 400 });
      }
      const stat = await fs.promises.stat(datasetFolder).catch(() => null);
      if (!stat?.isDirectory()) {
        return NextResponse.json({ error: `Dataset '${datasetName}' was not found` }, { status: 404 });
      }
      inspectedDatasets += 1;
      const result = await inventory(datasetFolder, datasetName);
      images.push(...result.images);
      inspectionFailures.push(...result.failures);
    }

    if (images.length === 0) {
      return NextResponse.json(
        { error: inspectionFailures[0] || 'No supported still images were found across the selected datasets' },
        { status: 400 },
      );
    }

    const recommendation = recommendCommonDimensions(images);
    const recommendedCrops = images.map(image =>
      cropForAspectRatio(image.width, image.height, recommendation.width, recommendation.height),
    );
    const averageCropPercent =
      (recommendedCrops.reduce((total, crop) => total + crop.removedFraction, 0) / images.length) * 100;
    const worstCropPercent = Math.max(...recommendedCrops.map(crop => crop.removedFraction)) * 100;

    if (action === 'analyze') {
      return NextResponse.json({
        datasetCount: inspectedDatasets,
        datasetNames: targetDatasetNames,
        imageCount: images.length,
        recommendedWidth: recommendation.width,
        recommendedHeight: recommendation.height,
        dominantAspectRatio: recommendation.sourceAspectRatio,
        matchingAspectCount: recommendation.matchingImages,
        averageCropPercent,
        worstCropPercent,
        matchingOutputCount: recommendedCrops.filter(crop => crop.removedFraction < 0.001).length,
        inspectionFailures: inspectionFailures.slice(0, 20),
      });
    }

    const width = Number(body?.width);
    const height = Number(body?.height);
    const invalidDimension = (value: number) =>
      !Number.isInteger(value) || value < 64 || value > 16384 || value % 8 !== 0;
    if (invalidDimension(width) || invalidDimension(height)) {
      return NextResponse.json(
        { error: 'Width and height must be integers from 64 to 16384, divisible by 8' },
        { status: 400 },
      );
    }

    let processed = 0;
    let invalidatedCacheFiles = 0;
    const processingFailures: string[] = [];
    for (const image of images) {
      try {
        const result = await replaceWithCommonSize(image, width, height);
        invalidatedCacheFiles += result.invalidatedCacheFiles;
        processingFailures.push(...result.cacheFailures.map(failure => `${image.relativePath} cache: ${failure}`));
        processed += 1;
      } catch (error) {
        processingFailures.push(`${image.relativePath}: ${error instanceof Error ? error.message : String(error)}`);
      }
    }

    return NextResponse.json({
      processed,
      requested: images.length,
      datasetCount: inspectedDatasets,
      width,
      height,
      invalidatedCacheFiles,
      failures: [...inspectionFailures, ...processingFailures].slice(0, 50),
    });
  } catch (error) {
    console.error('Dataset auto-size error:', error);
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to auto-size dataset' },
      { status: 500 },
    );
  }
}
