import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import i18next from 'i18next'
import type { ReactNode } from 'react'
import { I18nextProvider, initReactI18next } from 'react-i18next'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { confirm, pluginsApi } from '@tasknexus/plugin-sdk'
import { knowledgeLocale } from '@/locales'
import { knowledgeApi } from '@/service/knowledge'
import { GeneralKnowledgeSection } from './general-knowledge-section'

const i18n = i18next.createInstance()
void i18n.use(initReactI18next).init({
  lng: 'zh',
  resources: {
    zh: {
      knowledge: knowledgeLocale.zh,
    },
  },
  interpolation: { escapeValue: false, prefix: '{', suffix: '}' },
})

function renderWithProviders(node: ReactNode, queryClient?: QueryClient) {
  const client = queryClient ?? new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <I18nextProvider i18n={i18n}>
      <QueryClientProvider client={client}>{node}</QueryClientProvider>
    </I18nextProvider>,
  )
}

afterEach(() => {
  vi.clearAllMocks()
})

describe('GeneralKnowledgeSection', () => {
  it('renders sections, tests vector store via ConnectionTestBar, confirms provider removal, and saves defaults', async () => {
    vi.mocked(pluginsApi.getGlobalConfig).mockResolvedValue({
      plugin_id: 'knowledge',
      updated_at: null,
      config: {
        vector_store: {
          backend: 'qdrant',
          qdrant_url: 'http://qdrant:6333',
          qdrant_api_key: '***',
          has_qdrant_api_key: true,
          qdrant_collection_prefix: 'tasknexus_kb',
          pgvector_table: 'knowledge_pgvector_entries',
        },
        embedding_providers: [
          {
            id: 'openai-main',
            name: 'OpenAI Main',
            base_url: 'https://api.openai.com/v1',
            api_key: '***',
            has_api_key: true,
            models: ['text-embedding-3-small', 'text-embedding-3-large'],
            batch_size: 32,
            timeout_seconds: 30,
            enabled: true,
          },
        ],
        rerank_providers: [
          {
            id: 'siliconflow',
            name: 'SiliconFlow',
            base_url: 'https://api.siliconflow.cn/v1',
            api_key: '***',
            has_api_key: true,
            models: ['BAAI/bge-reranker-v2-m3'],
            timeout_seconds: 30,
            enabled: true,
          },
        ],
        default_embedding_provider: 'openai-main',
        default_embedding_model: 'text-embedding-3-small',
        default_rerank_provider: '',
        default_rerank_model: '',
        web_crawler: {
          block_private_networks: true,
          allowed_hosts: ['wiki.internal.local'],
          timeout_seconds: 20,
        },
        max_upload_file_mb: 30,
      },
    })
    vi.mocked(pluginsApi.updateGlobalConfig).mockImplementation(async (_id, config) => ({
      plugin_id: 'knowledge',
      config,
      updated_at: '2026-12-23T00:00:00Z',
    }))
    const testVectorSpy = vi
      .spyOn(knowledgeApi, 'testVectorStore')
      .mockResolvedValue({ ok: true, backend: 'qdrant', detail: 'Qdrant 连接正常' })

    const onDirtyChange = vi.fn()
    renderWithProviders(<GeneralKnowledgeSection onDirtyChange={onDirtyChange} />)

    expect(await screen.findByText('向量存储后端')).toBeTruthy()
    expect(screen.getByText('Embedding 模型源')).toBeTruthy()
    expect(screen.getByText('Rerank 精排模型源')).toBeTruthy()
    expect(screen.getByText('网页抓取安全与上传限额')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: '检测连接' }))
    await waitFor(() => {
      expect(testVectorSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          backend: 'qdrant',
          qdrant_api_key: '***',
        }),
      )
    })
    expect(screen.getByTestId('connection-test-bar').getAttribute('data-status')).toBe('success')

    const defaultRerankProvider = screen.getByLabelText('默认 Rerank 源') as HTMLSelectElement
    fireEvent.change(defaultRerankProvider, { target: { value: 'siliconflow' } })

    expect(screen.getByTestId('save-bar').getAttribute('data-dirty')).toBe('true')
    fireEvent.click(screen.getByRole('button', { name: '保存配置' }))

    await waitFor(() => {
      expect(pluginsApi.updateGlobalConfig).toHaveBeenCalledTimes(1)
    })
    const savedPayload = vi.mocked(pluginsApi.updateGlobalConfig).mock.calls[0][1] as Record<string, any>
    expect(savedPayload.vector_store.qdrant_api_key).toBe('***')
    expect(savedPayload.embedding_providers[0].api_key).toBe('***')
    expect(savedPayload.default_rerank_provider).toBe('siliconflow')
    expect(savedPayload.default_rerank_model).toBe('BAAI/bge-reranker-v2-m3')

    const removeButtons = screen.getAllByRole('button', { name: '移除' })
    fireEvent.click(removeButtons[0])
    await waitFor(() => {
      expect(confirm).toHaveBeenCalledTimes(1)
    })
  })

  it('shows query error alert with retry when config load fails', async () => {
    vi.mocked(pluginsApi.getGlobalConfig).mockRejectedValueOnce(new Error('网络错误'))
    renderWithProviders(<GeneralKnowledgeSection onDirtyChange={vi.fn()} />)

    expect(await screen.findByText('加载知识库引擎配置失败')).toBeTruthy()
    expect(screen.getByRole('button', { name: '重试' })).toBeTruthy()
  })
})
