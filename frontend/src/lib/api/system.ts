import type {
  LicenseActionResponse,
  LicenseDeactivateResponse,
  LicenseStatus,
  SystemStats,
  VerifyKeyPayload,
  VerifyKeyResponse,
  WorkspaceSettings,
  WorkspaceSettingsUpdatePayload,
} from "../types";
import { jsonInit, requestJson } from "./client";

export async function fetchSystemStats(): Promise<SystemStats> {
  return requestJson<SystemStats>("/system/stats");
}

export async function pauseIngestion(): Promise<{
  status: string;
  ingestion_paused: boolean;
}> {
  return requestJson<{ status: string; ingestion_paused: boolean }>(
    "/system/ingestion/pause",
    { method: "POST" }
  );
}

export async function resumeIngestion(): Promise<{
  status: string;
  ingestion_paused: boolean;
}> {
  return requestJson<{ status: string; ingestion_paused: boolean }>(
    "/system/ingestion/resume",
    { method: "POST" }
  );
}

export async function fetchWorkspaceSettings(): Promise<WorkspaceSettings> {
  return requestJson<WorkspaceSettings>("/settings");
}

export async function updateWorkspaceSettings(
  payload: WorkspaceSettingsUpdatePayload
): Promise<WorkspaceSettings> {
  return requestJson<WorkspaceSettings>("/settings", jsonInit("PATCH", payload));
}

export async function verifyLlmKey(
  payload: VerifyKeyPayload
): Promise<VerifyKeyResponse> {
  return requestJson<VerifyKeyResponse>(
    "/settings/verify-key",
    jsonInit("POST", payload)
  );
}

export async function fetchLicenseStatus(): Promise<LicenseStatus> {
  return requestJson<LicenseStatus>("/system/license");
}

export async function activateLicense(
  licenseKey: string
): Promise<LicenseActionResponse> {
  return requestJson<LicenseActionResponse>(
    "/system/license/activate",
    jsonInit("POST", { license_key: licenseKey })
  );
}

export async function startFreeTrial(
  recover = false
): Promise<LicenseActionResponse> {
  return requestJson<LicenseActionResponse>(
    "/system/license/trial",
    jsonInit("POST", { recover })
  );
}

export async function refreshLicense(): Promise<LicenseActionResponse> {
  return requestJson<LicenseActionResponse>("/system/license/refresh", {
    method: "POST",
  });
}

export async function deactivateLicense(): Promise<LicenseDeactivateResponse> {
  return requestJson<LicenseDeactivateResponse>("/system/license/deactivate", {
    method: "POST",
  });
}
