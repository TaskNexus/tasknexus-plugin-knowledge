import { http } from '@tasknexus/plugin-sdk'

export type IndexingTechnique = 'high_quality' | 'economy'
export type DocForm = 'text_model' | 'hierarchical_model' | 'qa_model'
export type DatasetPermission = 'only_me' | 'project_members' | 'partial_members'
export type SearchMethod = 'semantic_search' | 'full_text_search' | 'hybrid_search' | 'keyword_search'

export interface RetrievalModel {
  search_method: SearchMethod
  reranking_enable: boolean
  reranking_mode: 'weighted_score' | 'reranking_model'
  reranking_model: {
    reranking_provider_name: string
    reranking_model_name: string
  }
  weights: {
    vector_weight: number
    keyword_weight: number
  }
  top_k: number
  score_threshold_enabled: boolean
  score_threshold: number
}

export interface ProcessRuleConfig {
  mode: 'automatic' | 'custom' | 'hierarchical'
  rules: {
    pre_processing_rules: Array<{ id: string; enabled: boolean }>
    segmentation: {
      separator: string
      max_tokens: number
      chunk_overlap: number
    }
    parent_mode: 'paragraph' | 'full_doc'
    subchunk_segmentation: {
      separator: string
      max_tokens: number
      chunk_overlap: number
    }
  }
}

export interface KnowledgeProjectOption {
  id: number
  name: string
  can_manage: boolean
}

export interface ProviderSummary {
  id: string
  name: string
  models: string[]
  enabled: boolean
}

export interface KnowledgeOptionsResponse {
  projects: KnowledgeProjectOption[]
  vector_backend: string
  embedding_providers: ProviderSummary[]
  rerank_providers: ProviderSummary[]
  default_embedding_provider: string
  default_embedding_model: string
  default_rerank_provider: string
  default_rerank_model: string
  integrations: {
    feishu_docs: boolean
    gitlab_repositories: boolean
  }
}

export interface ExternalKnowledgeInfo {
  external_knowledge_api_id: string
  external_knowledge_api_name: string
  external_knowledge_api_endpoint: string
  external_knowledge_id: string
}

export interface KnowledgeDataset {
  id: string
  project_id: number
  project_name: string
  name: string
  description: string
  provider: 'vendor' | 'external'
  permission: DatasetPermission
  is_shared: boolean
  indexing_technique: IndexingTechnique
  doc_form: DocForm
  embedding_provider: string
  embedding_model: string
  vector_dimension: number | null
  retrieval_model: RetrievalModel
  built_in_field_enabled: boolean
  enable_api: boolean
  document_count: number
  word_count: number
  external_knowledge_info: ExternalKnowledgeInfo | null
  can_manage: boolean
  created_by: { id: number; username: string; display_name: string; avatar_url?: string }
  created_at: string
  updated_at: string
  reindexing?: boolean
}

export interface KnowledgeDocument {
  id: string
  dataset_id: string
  position: number
  batch: string
  name: string
  data_source_type: 'upload_file' | 'manual_text' | 'feishu_doc' | 'gitlab_repo' | 'web_crawl'
  data_source_info: Record<string, unknown>
  doc_form: DocForm
  indexing_status: string
  display_status: string
  word_count: number
  tokens: number
  indexing_latency: number | null
  enabled: boolean
  archived: boolean
  is_paused: boolean
  error: string
  doc_metadata: Record<string, unknown>
  segment_count: number
  hit_count: number
  process_rule: { id: string; mode: string; rules: ProcessRuleConfig['rules']; created_at: string } | null
  created_by: { id: number; username: string; display_name: string; avatar_url?: string }
  last_synced_at: string | null
  completed_at: string | null
  created_at: string
  updated_at: string
}

export interface KnowledgeChildChunk {
  id: string
  segment_id: string
  position: number
  content: string
  word_count: number
  chunk_type: 'automatic' | 'customized'
  created_at: string
  updated_at: string
}

export interface KnowledgeSegment {
  id: string
  dataset_id: string
  document_id: string
  position: number
  content: string
  answer: string
  word_count: number
  tokens: number
  keywords: string[]
  enabled: boolean
  status: string
  hit_count: number
  error: string
  child_chunks: KnowledgeChildChunk[]
  created_at: string
  updated_at: string
}

export interface UploadedFileRecord {
  file_id: string
  file_name: string
  relative_path: string
  extension: string
  size_bytes: number
}

export interface ChunkPreviewResponse {
  total_segments: number
  total_words: number
  total_tokens: number
  preview: Array<{
    position: number
    content: string
    answer: string
    word_count: number
    tokens: number
    child_chunks: Array<{ position: number; content: string; word_count: number }>
  }>
}

export interface HitTestingRecord {
  dataset_id: string
  dataset_name: string
  document_id: string
  document_name: string
  segment_id: string
  position: number
  content: string
  answer: string
  score: number
  keywords: string[]
  word_count?: number
  hit_count?: number
  child_chunks: Array<{ id: string; position: number; content: string; score: number }>
  metadata: Record<string, unknown>
}

export interface QueryLogItem {
  id: string
  content: string
  source: string
  retrieval_params: Record<string, unknown>
  hit_count: number
  latency_ms: number
  created_by: string
  created_by_avatar_url?: string
  created_at: string
}

export interface MetadataFieldItem {
  id: string
  name: string
  field_type: 'string' | 'number' | 'time'
  is_built_in: boolean
}

export interface ExternalApiItem {
  id: string
  project_id: number | null
  name: string
  description: string
  endpoint: string
  has_api_key: boolean
  bindings: Array<{ dataset_id: string; dataset_name: string; external_knowledge_id: string }>
  created_at: string
  updated_at: string
}

export interface BatchStatusItem {
  id: string
  name: string
  indexing_status: string
  display_status: string
  completed_segments: number
  total_segments: number
  word_count: number
  error: string
}

export const knowledgeKeys = {
  all: ['knowledge-plugin'] as const,
  options: () => [...knowledgeKeys.all, 'options'] as const,
  datasets: (params: Record<string, unknown>) => [...knowledgeKeys.all, 'datasets', params] as const,
  dataset: (datasetId: string) => [...knowledgeKeys.all, 'dataset', datasetId] as const,
  documents: (datasetId: string, params?: Record<string, unknown>) =>
    [...knowledgeKeys.all, 'documents', datasetId, params ?? {}] as const,
  document: (datasetId: string, documentId: string) =>
    [...knowledgeKeys.all, 'document', datasetId, documentId] as const,
  segments: (datasetId: string, documentId: string, params?: Record<string, unknown>) =>
    [...knowledgeKeys.all, 'segments', datasetId, documentId, params ?? {}] as const,
  metadata: (datasetId: string) => [...knowledgeKeys.all, 'metadata', datasetId] as const,
  permissions: (datasetId: string) => [...knowledgeKeys.all, 'permissions', datasetId] as const,
  queries: (datasetId: string) => [...knowledgeKeys.all, 'queries', datasetId] as const,
  externalApis: (projectId?: number | null) => [...knowledgeKeys.all, 'external-apis', projectId ?? 'all'] as const,
}

export const knowledgeApi = {
  getOptions: () =>
    http.get<KnowledgeOptionsResponse>('/api/knowledge/options/').then((response) => response.data),

  listDatasets: (params: { project_id?: number | null; scope?: string; keyword?: string }) =>
    http.get<KnowledgeDataset[]>('/api/knowledge/datasets/', { params }).then((response) => response.data),

  createDataset: (payload: Record<string, unknown>) =>
    http.post<KnowledgeDataset>('/api/knowledge/datasets/', payload).then((response) => response.data),

  getDataset: (datasetId: string) =>
    http.get<KnowledgeDataset>(`/api/knowledge/datasets/${datasetId}/`).then((response) => response.data),

  updateDataset: (datasetId: string, payload: Record<string, unknown>) =>
    http.patch<KnowledgeDataset>(`/api/knowledge/datasets/${datasetId}/`, payload).then((response) => response.data),

  deleteDataset: (datasetId: string) =>
    http.delete(`/api/knowledge/datasets/${datasetId}/`).then(() => undefined),

  getPermissions: (datasetId: string) =>
    http
      .get<{
        permission: DatasetPermission
        is_shared: boolean
        selected_user_ids: number[]
        project_members: Array<{
          id: number
          username: string
          display_name: string
          avatar_url?: string
          role: string
        }>
      }>(`/api/knowledge/datasets/${datasetId}/permissions/`)
      .then((response) => response.data),

  updatePermissions: (datasetId: string, payload: { user_ids: number[]; permission?: DatasetPermission; is_shared?: boolean }) =>
    http.put(`/api/knowledge/datasets/${datasetId}/permissions/`, payload).then((response) => response.data),

  uploadFile: (file: File, datasetId?: string) => {
    const formData = new FormData()
    formData.append('file', file)
    if (datasetId) {
      formData.append('dataset_id', datasetId)
    }
    return http
      .post<UploadedFileRecord>('/api/knowledge/files/upload/', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      .then((response) => response.data)
  },

  previewChunks: (payload: Record<string, unknown>) =>
    http.post<ChunkPreviewResponse>('/api/knowledge/datasets/indexing-estimate/', payload).then((response) => response.data),

  listDocuments: (datasetId: string, params?: { keyword?: string; status?: string }) =>
    http.get<KnowledgeDocument[]>(`/api/knowledge/datasets/${datasetId}/documents/`, { params }).then((response) => response.data),

  getDocument: (datasetId: string, documentId: string) =>
    http.get<KnowledgeDocument>(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/`).then((response) => response.data),

  createDocumentsByFile: (datasetId: string, payload: Record<string, unknown>) =>
    http
      .post<{ batch: string; documents: KnowledgeDocument[] }>(`/api/knowledge/datasets/${datasetId}/documents/create-by-file/`, payload)
      .then((response) => response.data),

  createDocumentByText: (datasetId: string, payload: Record<string, unknown>) =>
    http
      .post<{ batch: string; documents: KnowledgeDocument[] }>(`/api/knowledge/datasets/${datasetId}/documents/create-by-text/`, payload)
      .then((response) => response.data),

  createDocumentsByFeishu: (datasetId: string, payload: Record<string, unknown>) =>
    http
      .post<{ batch: string; documents: KnowledgeDocument[] }>(`/api/knowledge/datasets/${datasetId}/documents/create-by-feishu/`, payload)
      .then((response) => response.data),

  createDocumentsByGitLab: (datasetId: string, payload: Record<string, unknown>) =>
    http
      .post<{ batch: string; documents: KnowledgeDocument[] }>(`/api/knowledge/datasets/${datasetId}/documents/create-by-gitlab/`, payload)
      .then((response) => response.data),

  createDocumentsByWeb: (datasetId: string, payload: Record<string, unknown>) =>
    http
      .post<{ batch: string; documents: KnowledgeDocument[] }>(`/api/knowledge/datasets/${datasetId}/documents/create-by-web/`, payload)
      .then((response) => response.data),

  getBatchStatus: (datasetId: string, batch: string) =>
    http
      .get<{ batch: string; data: BatchStatusItem[] }>(`/api/knowledge/datasets/${datasetId}/batch/${batch}/indexing-status/`)
      .then((response) => response.data),

  updateDocument: (datasetId: string, documentId: string, payload: Record<string, unknown>) =>
    http.patch<KnowledgeDocument>(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/`, payload).then((response) => response.data),

  deleteDocument: (datasetId: string, documentId: string) =>
    http.delete(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/`).then(() => undefined),

  documentAction: (datasetId: string, documentId: string, action: string) =>
    http
      .post<KnowledgeDocument>(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/action/`, { action })
      .then((response) => response.data),

  listSegments: (datasetId: string, documentId: string, params?: { keyword?: string; enabled?: string }) =>
    http
      .get<KnowledgeSegment[]>(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/segments/`, { params })
      .then((response) => response.data),

  createSegment: (datasetId: string, documentId: string, payload: { content: string; answer?: string; keywords?: string[] }) =>
    http
      .post<KnowledgeSegment>(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/segments/`, payload)
      .then((response) => response.data),

  updateSegment: (datasetId: string, documentId: string, segmentId: string, payload: Record<string, unknown>) =>
    http
      .patch<KnowledgeSegment>(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/segments/${segmentId}/`, payload)
      .then((response) => response.data),

  deleteSegment: (datasetId: string, documentId: string, segmentId: string) =>
    http.delete(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/segments/${segmentId}/`).then(() => undefined),

  createChildChunk: (datasetId: string, documentId: string, segmentId: string, content: string) =>
    http
      .post<KnowledgeChildChunk>(
        `/api/knowledge/datasets/${datasetId}/documents/${documentId}/segments/${segmentId}/child-chunks/`,
        { content },
      )
      .then((response) => response.data),

  updateChildChunk: (datasetId: string, documentId: string, segmentId: string, childId: string, content: string) =>
    http
      .patch<KnowledgeChildChunk>(
        `/api/knowledge/datasets/${datasetId}/documents/${documentId}/segments/${segmentId}/child-chunks/${childId}/`,
        { content },
      )
      .then((response) => response.data),

  deleteChildChunk: (datasetId: string, documentId: string, segmentId: string, childId: string) =>
    http
      .delete(`/api/knowledge/datasets/${datasetId}/documents/${documentId}/segments/${segmentId}/child-chunks/${childId}/`)
      .then(() => undefined),

  listMetadataFields: (datasetId: string) =>
    http
      .get<{
        built_in_field_enabled: boolean
        custom_fields: MetadataFieldItem[]
        built_in_fields: MetadataFieldItem[]
      }>(`/api/knowledge/datasets/${datasetId}/metadata/`)
      .then((response) => response.data),

  createMetadataField: (datasetId: string, payload: { name: string; field_type: 'string' | 'number' | 'time' }) =>
    http.post<MetadataFieldItem>(`/api/knowledge/datasets/${datasetId}/metadata/`, payload).then((response) => response.data),

  deleteMetadataField: (datasetId: string, fieldId: string) =>
    http.delete(`/api/knowledge/datasets/${datasetId}/metadata/${fieldId}/`).then(() => undefined),

  batchUpdateDocumentMetadata: (
    datasetId: string,
    operationData: Array<{ document_id: string; metadata: Record<string, unknown> }>,
  ) =>
    http.post(`/api/knowledge/datasets/${datasetId}/documents/metadata/`, { operation_data: operationData }).then((response) => response.data),

  hitTesting: (datasetId: string, payload: Record<string, unknown>) =>
    http
      .post<{ query: { content: string }; records: HitTestingRecord[] }>(`/api/knowledge/datasets/${datasetId}/hit-testing/`, payload)
      .then((response) => response.data),

  listQueryLogs: (datasetId: string) =>
    http.get<QueryLogItem[]>(`/api/knowledge/datasets/${datasetId}/queries/`).then((response) => response.data),

  listExternalApis: (projectId?: number | null) =>
    http
      .get<ExternalApiItem[]>('/api/knowledge/external-apis/', {
        params: projectId ? { project_id: projectId } : undefined,
      })
      .then((response) => response.data),

  createExternalApi: (payload: Record<string, unknown>) =>
    http.post<ExternalApiItem>('/api/knowledge/external-apis/', payload).then((response) => response.data),

  deleteExternalApi: (apiId: string) =>
    http.delete(`/api/knowledge/external-apis/${apiId}/`).then(() => undefined),

  createExternalDataset: (payload: Record<string, unknown>) =>
    http.post<KnowledgeDataset>('/api/knowledge/external-datasets/', payload).then((response) => response.data),

  browseGitLabRepositories: (projectId: number, search = '') =>
    http
      .get<{ items: Array<{ id: number; name: string; full_path: string; default_branch: string }> }>(
        '/api/knowledge/sources/gitlab/repositories/',
        { params: { project_id: projectId, search } },
      )
      .then((response) => response.data),

  browseGitLabTree: (projectId: number, repositoryId: number | string, ref = '', path = '') =>
    http
      .get<{ branches: string[]; entries: Array<{ path: string; name: string; type: string }> }>(
        '/api/knowledge/sources/gitlab/tree/',
        { params: { project_id: projectId, repository_id: repositoryId, ref, path } },
      )
      .then((response) => response.data),

  browseFeishuWikiChildren: (projectId: number, spaceId: string, parentNodeToken = '') =>
    http
      .get<{ nodes: Array<{ node_token: string; obj_token: string; obj_type: string; title: string; has_child: boolean }> }>(
        '/api/knowledge/sources/feishu/wiki-children/',
        { params: { project_id: projectId, space_id: spaceId, parent_node_token: parentNodeToken } },
      )
      .then((response) => response.data),

  testEmbedding: (payload: Record<string, unknown>) =>
    http.post<{ ok: boolean; dimension: number; detail: string }>('/api/knowledge/admin/test-embedding/', payload).then((response) => response.data),

  testRerank: (payload: Record<string, unknown>) =>
    http.post<{ ok: boolean; detail: string }>('/api/knowledge/admin/test-rerank/', payload).then((response) => response.data),

  testVectorStore: (payload: Record<string, unknown>) =>
    http.post<{ ok: boolean; backend: string; detail: string }>('/api/knowledge/admin/test-vector-store/', payload).then((response) => response.data),
}
