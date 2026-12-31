import { defineConfig } from '@playwright/test'
import { existsSync } from 'node:fs'
import { join } from 'node:path'

const port = 18765
const baseURL = `http://127.0.0.1:${port}`
const chrome = process.platform === 'win32' &&
  [process.env.PROGRAMFILES, process.env['PROGRAMFILES(X86)'], process.env.LOCALAPPDATA]
    .some(dir => dir && existsSync(join(dir, 'Google', 'Chrome', 'Application', 'chrome.exe')))

export default defineConfig({
  testDir: './tests',
  globalTeardown: './tests/teardown.ts',
  workers: 1,
  use: {
    baseURL,
    channel: chrome ? 'chrome' : undefined,
    viewport: { width: 1440, height: 900 },
    trace: 'retain-on-failure',
  },
  webServer: {
    command: `uv run --project ../backend --locked python tests/server.py ${port}`,
    url: baseURL + '/api/config',
    reuseExistingServer: false,
    timeout: 60_000,
  },
})
