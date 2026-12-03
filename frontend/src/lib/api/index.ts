export {
  API_BASE,
  ApiError,
  buildApiError,
  isLicenseRequiredError,
  parseApiError,
  requestJson,
} from "./client";
export {
  fetchDocuments,
  fetchDocument,
  uploadDocuments,
  approveClassification,
  approveBatchClassifications,
  updateDocumentMetadata,
  deleteDocument,
  fetchDocumentMarkdown,
  retryDocument,
  getDocumentRawUrl,
} from "./documents";
export type { ListDocumentsParams } from "./documents";
export {
  fetchChatThreads,
  fetchChatThread,
  deleteChatThread,
} from "./chat";
export {
  fetchDomains,
  createDomain,
  updateDomain,
  deleteDomain,
  createSubdomain,
  deleteSubdomain,
  fetchLexicon,
  upsertLexiconTerm,
  deleteLexiconTerm,
} from "./domains";
export {
  fetchSystemStats,
  pauseIngestion,
  resumeIngestion,
  fetchWorkspaceSettings,
  updateWorkspaceSettings,
  verifyLlmKey,
  fetchLicenseStatus,
  activateLicense,
  startFreeTrial,
  refreshLicense,
  deactivateLicense,
} from "./system";
