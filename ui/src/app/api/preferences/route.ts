import { NextRequest, NextResponse } from 'next/server';
import path from 'path';
import prisma from '@/server/prisma';
import { getTrainingFolder } from '@/server/settings';
import { getPreferenceSummary, PreferenceSubmission, savePreference } from '@/server/preferenceStore';

export const dynamic = 'force-dynamic';
export const runtime = 'nodejs';

export async function GET() {
  try {
    return NextResponse.json(await getPreferenceSummary(await getTrainingFolder()));
  } catch (error: any) {
    return NextResponse.json({ error: error?.message || String(error) }, { status: 500 });
  }
}

export async function POST(request: NextRequest) {
  try {
    const body = (await request.json()) as PreferenceSubmission;
    const trainingFolder = path.resolve(await getTrainingFolder());
    const jobs = await prisma.job.findMany({ where: { job_type: 'inference' }, select: { name: true } });
    const outputRoots = jobs.map(job => path.join(trainingFolder, job.name, 'outputs'));
    const record = await savePreference(trainingFolder, outputRoots, body);
    return NextResponse.json({ ok: true, record });
  } catch (error: any) {
    const message = error?.message || String(error);
    const status = /required|invalid|outside|different|unique|exactly|belong/.test(message) ? 400 : 500;
    return NextResponse.json({ error: message }, { status });
  }
}
