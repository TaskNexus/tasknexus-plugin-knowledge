import { definePlugin } from '@tasknexus/plugin-sdk'
import DatasetCreatePage from '@/features/datasets/pages/dataset-create'
import DatasetDetailPage from '@/features/datasets/pages/dataset-detail'
import DatasetListPage from '@/features/datasets/pages/dataset-list'
import DocumentSegmentsPage from '@/features/datasets/pages/document-segments'
import { GeneralKnowledgeSection } from '@/features/settings/general-knowledge-section'
import { knowledgeLocale } from '@/locales'
import './style.css'

const knowledgePlugin = definePlugin({
  id: 'knowledge',
  version: __TASKNEXUS_PLUGIN_VERSION__,
  routes: [
    {
      path: 'knowledge',
      handle: { name: 'knowledge-list' },
      element: <DatasetListPage />,
    },
    {
      path: 'knowledge/create',
      handle: { name: 'knowledge-create' },
      element: <DatasetCreatePage />,
    },
    {
      path: 'knowledge/:datasetId',
      handle: { name: 'knowledge-detail' },
      element: <DatasetDetailPage />,
    },
    {
      path: 'knowledge/:datasetId/documents/create',
      handle: { name: 'knowledge-document-create' },
      element: <DatasetCreatePage />,
    },
    {
      path: 'knowledge/:datasetId/documents/:documentId',
      handle: { name: 'knowledge-document-segments' },
      element: <DocumentSegmentsPage />,
    },
  ],
  navigation: [
    {
      id: 'ai-assistant',
      labelKey: 'navGroup',
      namespace: 'knowledge',
      order: 26,
      items: [
        {
          id: 'knowledge-base',
          to: '/knowledge',
          labelKey: 'title',
          namespace: 'knowledge',
          icon: 'icon-[ri--book-open-line]',
          activeIcon: 'icon-[ri--book-open-fill]',
          routeNames: [
            'knowledge-list',
            'knowledge-create',
            'knowledge-detail',
            'knowledge-document-create',
            'knowledge-document-segments',
          ],
          permission: 'knowledge.view',
          keywords: 'knowledge rag dataset document chunk hit testing zhishiku',
        },
      ],
    },
  ],
  settings: {
    general: [
      {
        key: 'knowledge',
        labelKey: 'settings.nav',
        titleKey: 'settings.title',
        descriptionKey: 'settings.description',
        namespace: 'knowledge',
        icon: 'icon-[ri--book-open-line]',
        wide: true,
        component: GeneralKnowledgeSection,
      },
    ],
  },
  permissionGroups: [
    {
      key: 'knowledge',
      labelZh: '知识库',
      labelEn: 'Knowledge Base',
      permissions: [
        {
          key: 'knowledge.view',
          defaultRole: 'REPORTER',
          labelZh: '查看与检索知识库',
          labelEn: 'View and retrieve knowledge bases',
        },
        {
          key: 'knowledge.manage',
          defaultRole: 'DEVELOPER',
          labelZh: '创建、维护与同步知识库',
          labelEn: 'Create, manage, and sync knowledge bases',
        },
      ],
    },
  ],
  locales: {
    zh: { knowledge: knowledgeLocale.zh },
    en: { knowledge: knowledgeLocale.en },
  },
})

export default knowledgePlugin
