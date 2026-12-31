import type { FullConfig } from '@playwright/test'

// On Windows the server process tree is force-stopped without Python finalizers.
export default async function teardown(config: FullConfig) {
  const response = await fetch(new URL('/test/cleanup', config.projects[0].use.baseURL), {
    method: 'POST', signal: AbortSignal.timeout(5000),
  })
  if (!response.ok) throw new Error('临时测试数据库清理失败')
}
