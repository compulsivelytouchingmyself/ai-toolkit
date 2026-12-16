import fs from 'fs';
import path from 'path';
import crypto from 'crypto';

export interface PreferenceCandidate {
  path: string;
  seed: number;
  width: number;
  height: number;
  kind: string;
  ext: string;
  request_id: string;
}

export interface PreferenceSubmission {
  decision: 'ranked' | 'skipped';
  bestPath?: string;
  worstPath?: string;
  candidates: PreferenceCandidate[];
  prompt: string;
  arch: string;
  model: Record<string, unknown>;
  sample: Record<string, unknown>;
  engineJobId?: string | null;
}

const isInside = (filePath: string, root: string) => {
  const resolved = path.resolve(filePath);
  const resolvedRoot = path.resolve(root);
  return resolved === resolvedRoot || resolved.startsWith(resolvedRoot + path.sep);
};

export async function savePreference(
  trainingFolder: string,
  allowedOutputRoots: string[],
  submission: PreferenceSubmission,
) {
  if (!['ranked', 'skipped'].includes(submission.decision)) throw new Error('invalid decision');
  if (!Array.isArray(submission.candidates) || submission.candidates.length !== 3) {
    throw new Error('exactly three candidates are required');
  }

  const candidatePaths = submission.candidates.map(candidate => path.resolve(String(candidate.path)));
  if (new Set(candidatePaths).size !== 3) throw new Error('candidate paths must be unique');
  for (const candidatePath of candidatePaths) {
    if (!allowedOutputRoots.some(root => isInside(candidatePath, root))) {
      throw new Error(`candidate is outside an inference output folder: ${candidatePath}`);
    }
    const stat = await fs.promises.stat(candidatePath);
    if (!stat.isFile()) throw new Error(`candidate is not a file: ${candidatePath}`);
  }

  if (submission.decision === 'ranked') {
    if (!submission.bestPath || !submission.worstPath) throw new Error('bestPath and worstPath are required');
    const best = path.resolve(submission.bestPath);
    const worst = path.resolve(submission.worstPath);
    if (best === worst) throw new Error('best and worst must be different candidates');
    if (!candidatePaths.includes(best) || !candidatePaths.includes(worst)) {
      throw new Error('best and worst must belong to the submitted batch');
    }
  }

  const id = crypto.randomUUID();
  const createdAt = new Date().toISOString();
  const root = path.join(path.resolve(trainingFolder), 'human_feedback');
  const assetDir = path.join(root, 'assets', id);
  const recordDir = path.join(root, 'records');
  await fs.promises.mkdir(assetDir, { recursive: true });
  await fs.promises.mkdir(recordDir, { recursive: true });

  const bestResolved = submission.bestPath ? path.resolve(submission.bestPath) : null;
  const worstResolved = submission.worstPath ? path.resolve(submission.worstPath) : null;
  const candidates = [];
  for (let index = 0; index < submission.candidates.length; index++) {
    const candidate = submission.candidates[index];
    const source = candidatePaths[index];
    const ext = path.extname(source) || (candidate.ext ? `.${candidate.ext.replace(/^\./, '')}` : '');
    const filename = `candidate_${index + 1}${ext}`;
    const storedPath = path.join(assetDir, filename);
    await fs.promises.copyFile(source, storedPath);
    const role = source === bestResolved ? 'best' : source === worstResolved ? 'worst' : 'unranked';
    candidates.push({ ...candidate, source_path: source, stored_path: storedPath, role });
  }

  const record = {
    schema: 'ai-toolkit.preference.v1',
    id,
    created_at: createdAt,
    decision: submission.decision,
    prompt: submission.prompt,
    arch: submission.arch,
    model: submission.model,
    sample: submission.sample,
    engine_job_id: submission.engineJobId || null,
    candidates,
  };

  const json = JSON.stringify(record, null, 2) + '\n';
  await fs.promises.writeFile(path.join(recordDir, `${id}.json`), json, { flag: 'wx' });
  await fs.promises.appendFile(path.join(root, 'preferences.jsonl'), JSON.stringify(record) + '\n');
  return record;
}

export async function getPreferenceSummary(trainingFolder: string) {
  const recordDir = path.join(path.resolve(trainingFolder), 'human_feedback', 'records');
  let names: string[] = [];
  try {
    names = (await fs.promises.readdir(recordDir)).filter(name => name.endsWith('.json'));
  } catch (error: any) {
    if (error?.code !== 'ENOENT') throw error;
  }
  const records = await Promise.all(
    names.map(async name => JSON.parse(await fs.promises.readFile(path.join(recordDir, name), 'utf8'))),
  );
  records.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
  let ranked = 0;
  let skipped = 0;
  for (const record of records) {
    if (record.decision === 'ranked') ranked++;
    else if (record.decision === 'skipped') skipped++;
  }
  return { total: names.length, ranked, skipped, recent: records.slice(0, 20) };
}
