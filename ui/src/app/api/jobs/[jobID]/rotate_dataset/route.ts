import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';

function parseTargetList(raw: unknown): string[] {
  if (raw == null) return [];
  if (Array.isArray(raw)) {
    return raw.map(v => String(v).trim()).filter(Boolean);
  }
  const str = String(raw).trim();
  if (!str) return [];
  if (str.startsWith('[')) {
    try {
      const parsed = JSON.parse(str);
      if (Array.isArray(parsed)) {
        return parsed.map(v => String(v).trim()).filter(Boolean);
      }
    } catch {
      // fall through to comma/single parsing
    }
  }
  if (str.includes(',')) {
    return str
      .split(',')
      .map(s => s.trim())
      .filter(Boolean);
  }
  return [str];
}

function mergeRotateTargets(existingRaw: string | null | undefined, incomingRaw: unknown): string {
  const incoming = parseTargetList(incomingRaw);
  const existing = parseTargetList(existingRaw);
  const normalizedIncoming = incoming.length > 0 ? incoming : ['all'];

  if (
    normalizedIncoming.some(t => t.toLowerCase() === 'all' || t === '*') ||
    existing.some(t => t.toLowerCase() === 'all' || t === '*')
  ) {
    return 'all';
  }

  const merged: string[] = [];
  for (const item of [...existing, ...normalizedIncoming]) {
    if (!merged.includes(item)) {
      merged.push(item);
    }
  }

  if (merged.length === 0) return 'all';
  if (merged.length === 1) return merged[0];
  return JSON.stringify(merged);
}

async function handleRotate(jobID: string, rawTarget: unknown) {
  const existingJob = await prisma.job.findUnique({
    where: { id: jobID },
    select: { id: true, rotate_dataset_now: true },
  });

  if (!existingJob) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }

  const nextTarget = mergeRotateTargets(existingJob.rotate_dataset_now, rawTarget);
  const job = await prisma.job.update({
    where: { id: jobID },
    data: {
      rotate_dataset_now: nextTarget,
    },
  });

  console.log(`Job ${jobID} marked to rotate dataset (${nextTarget}) on next step`);
  return NextResponse.json(job);
}

export async function POST(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  let target: unknown = request.nextUrl.searchParams.get('target') || 'all';
  try {
    const body = await request.json();
    if (body && body.target !== undefined) {
      target = body.target;
    }
  } catch {
    // empty body defaults to query param or "all"
  }
  return handleRotate(jobID, target);
}

export async function GET(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  const target = request.nextUrl.searchParams.get('target') || 'all';
  return handleRotate(jobID, target);
}
