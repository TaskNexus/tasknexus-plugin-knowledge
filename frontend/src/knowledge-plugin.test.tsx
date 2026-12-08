import knowledgePlugin from '@/index'

describe('tasknexus-plugin-knowledge frontend plugin', () => {
  it('registers dataset routes, navigation, global settings, and permissions', () => {
    expect(knowledgePlugin.id).toBe('knowledge')
    expect(knowledgePlugin.routes?.map((route) => route.path)).toEqual([
      'knowledge',
      'knowledge/create',
      'knowledge/:datasetId',
      'knowledge/:datasetId/documents/create',
      'knowledge/:datasetId/documents/:documentId',
    ])
    expect(knowledgePlugin.settings?.general?.map((section) => section.key)).toEqual(['knowledge'])
    expect(knowledgePlugin.permissionGroups?.[0].permissions.map((perm) => perm.key)).toEqual([
      'knowledge.view',
      'knowledge.manage',
    ])
  })

  it('ships matching zh and en locale keys', () => {
    const keys = (value: unknown, prefix = ''): string[] =>
      value && typeof value === 'object'
        ? Object.entries(value).flatMap(([key, item]) => keys(item, `${prefix}${key}.`))
        : [prefix.slice(0, -1)]
    const zh = knowledgePlugin.locales!.zh
    const en = knowledgePlugin.locales!.en
    expect(Object.keys(zh).sort()).toEqual(['knowledge'])
    expect(keys(en.knowledge).sort()).toEqual(keys(zh.knowledge).sort())
  })
})
