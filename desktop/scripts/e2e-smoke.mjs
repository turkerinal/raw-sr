#!/usr/bin/env node
import assert from 'node:assert/strict'
import { access, mkdtemp, readFile, readdir, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout } from 'node:timers/promises'

const desktop = fileURLToPath(new URL('..', import.meta.url))
const fixtureDir = resolve(process.argv[2] ?? join(desktop, '../tests/fixtures/tauri_parity'))
const binary = resolve(process.env.RAW_SR_BINARY ?? join(desktop, 'src-tauri/target/release',
  process.platform === 'win32' ? 'raw-sr.exe' : 'raw-sr'))
const driver = process.env.RAW_SR_WEBDRIVER_URL ?? 'http://127.0.0.1:4444'

async function webdriver(path, method = 'GET', body) {
  const response = await fetch(`${driver}${path}`, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body)
  })
  const { value } = await response.json()
  if (!response.ok) throw new Error(value?.message ?? `WebDriver HTTP ${response.status}`)
  return value
}

async function smoke() {
  await access(binary).catch(() => {
    throw new Error(`Desktop binary not found at ${binary}. Build it with npm run package -- --no-bundle.`)
  })
  const paths = (await readdir(fixtureDir)).filter((name) => /\.dng$/i.test(name))
    .sort().slice(0, 4).map((name) => join(fixtureDir, name))
  assert.ok(paths.length >= 2, `Expected a DNG burst in ${fixtureDir}`)
  const { sessionId } = await webdriver('/session', 'POST', {
    capabilities: { alwaysMatch: { 'tauri:options': { application: binary } } }
  })
  const session = `/session/${sessionId}`

  async function invoke(command, body = {}) {
    const reply = await webdriver(`${session}/execute/async`, 'POST', {
      script: `
        const [command, body, done] = arguments;
        window.__TAURI_INTERNALS__.invoke(command, { body }).then(
          value => done({ value }),
          error => done({ error })
        );
      `,
      args: [command, body]
    })
    if ('error' in reply) throw new Error(`${command}: ${JSON.stringify(reply.error)}`)
    return reply.value
  }

  let outputDir
  try {
    const deadline = Date.now() + 10_000
    while (!await webdriver(`${session}/execute/sync`, 'POST', {
      script: 'return Boolean(window.__TAURI_INTERNALS__?.invoke && document.querySelector(".app-shell"));',
      args: []
    })) {
      assert.ok(Date.now() < deadline, 'Tauri renderer did not load')
      await setTimeout(100)
    }
    outputDir = await mkdtemp(join(tmpdir(), 'raw-sr-e2e-'))

    assert.equal((await invoke('health')).status, 'ok')
    assert.equal(typeof (await invoke('capabilities')).cpu_count, 'number')

    const invalid = await invoke('add_files', { paths: [join(outputDir, 'not-raw.png')] })
    assert.equal(invalid.frames.length, 0)
    assert.ok(invalid.rejected[0].reason)
    const files = await invoke('add_files', { paths })
    assert.equal(files.frames.length, paths.length)
    assert.equal(new Set(files.frames.map((frame) => frame.id)).size, paths.length)
    assert.match(files.frames[0].preview, /^data:image\/png;base64,/)

    const { width, height } = files.frames[0]
    const target_roi = [0, 0, Math.min(64, width), Math.min(52, height)]
    const analysis = await invoke('analyze', { paths, target_roi, sr_ratio: 2 })
    assert.equal(analysis.total_frames, paths.length)
    assert.equal(analysis.motion.shifts.length, paths.length)
    assert.equal((await invoke('quality', { paths })).flags.length, paths.length)

    const { job_id } = await invoke('process', { paths, target_roi, sr_ratio: 2, use_opencl: false })
    assert.ok(job_id)
    const jobDeadline = Date.now() + 120_000
    let status = await invoke('job_status', { job_id })
    while (status.state === 'queued' || status.state === 'running') {
      assert.ok(Date.now() < jobDeadline, `Job did not finish: ${status.message}`)
      await setTimeout(200)
      status = await invoke('job_status', { job_id })
    }
    assert.equal(status.state, 'done', status.error ?? status.message)

    const { report, images, alignment } = await invoke('result', { job_id })
    assert.deepEqual(report.hr_shape, [target_roi[3] * 2, target_roi[2] * 2, 3])
    assert.ok(alignment.score >= 0 && alignment.score <= 1)
    assert.equal(alignment.per_frame.length, paths.length)
    assert.match(alignment.map, /^data:image\/png;base64,/)
    assert.match(images.fused, /^data:image\/png;base64,/)
    assert.match(images.before, /^data:image\/png;base64,/)

    const view_transform = { gamma: 1.8, brightness: 0.1, contrast: 1.2 }
    const rendered = await invoke('render', { job_id, view_transform })
    assert.equal(rendered.width, images.width)
    assert.equal(rendered.height, images.height)
    assert.match(rendered.fused, /^data:image\/png;base64,/)
    assert.match(rendered.before, /^data:image\/png;base64,/)

    for (const kind of ['master', 'baked']) {
      const output_path = join(outputDir, `sr_${kind}.tiff`)
      const exported = await invoke('export', { job_id, kind, output_path, view_transform })
      assert.equal(exported.output_path, output_path)
      const bytes = await readFile(output_path)
      assert.ok(bytes.length > 8 && ['49492a00', '4d4d002a'].includes(bytes.subarray(0, 4).toString('hex')))
    }
    console.log(`Tauri IPC smoke passed with ${paths.length} DNG frames.`)
  } finally {
    try {
      await webdriver(session, 'DELETE')
    } finally {
      if (outputDir) await rm(outputDir, { recursive: true, force: true })
    }
  }
}

await smoke()
