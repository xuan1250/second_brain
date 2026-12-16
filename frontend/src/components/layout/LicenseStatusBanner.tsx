import React, { useState } from "react";
import { AlertTriangle, ExternalLink, KeyRound, RefreshCw } from "lucide-react";
import {
  useLicenseStatus,
  useRefreshLicenseMutation,
} from "../../hooks/useLicenseStatus";
import { useWorkspace } from "../../lib/workspaceStore";
import type { LicenseStatus } from "../../lib/types";

function describeReadOnlyReason(license: LicenseStatus): string {
  switch (license.reason) {
    case "missing":
      return "Read-Only Mode — Activate a license key or start a 14-day free trial to upload, ingest, or chat. Existing documents remain searchable and readable.";
    case "trial_expired":
    case "license_expired":
      return "Your trial or subscription has expired. Read-Only Mode active — search, document viewer, and thread history remain open.";
    case "lease_expired":
      return "Your 24-hour offline lease expired. Reconnect to refresh your lease or renew your license to resume ingestion and chat.";
    case "revoked":
      return "License revoked or refunded — Read-Only Mode active. Your existing corpus remains readable and exportable.";
    case "deactivated":
      return "This PC seat was deactivated. Activate a license key to re-enable ingestion and chat.";
    case "clock_tampered":
      return "System clock discrepancy detected — sync Windows time and click Refresh to restore write access.";
    case "corrupt_storage":
      return "Local license credentials could not be verified. Open License & Plan to re-activate this PC.";
    default:
      return "Read-Only Mode active. Search and document viewing remain available.";
  }
}

export const LicenseStatusBanner: React.FC = () => {
  const { data: license } = useLicenseStatus();
  const refreshMutation = useRefreshLicenseMutation();
  const { openSettingsModal } = useWorkspace();
  const [dismissedWarningKey, setDismissedWarningKey] = useState<string | null>(
    null
  );

  if (!license || !license.enforced) {
    return null;
  }

  const isReadOnly = !license.can_write;
  const isOfflineGrace = Boolean(license.offline_grace);
  const isExpiringSoon =
    license.can_write &&
    license.days_remaining != null &&
    license.days_remaining <= 7;

  if (!isReadOnly && !isOfflineGrace && !isExpiringSoon) {
    return null;
  }

  const warningKey = `${license.state}:${license.reason}:${license.days_remaining ?? ""}`;
  if (!isReadOnly && dismissedWarningKey === warningKey) {
    return null;
  }

  const copy = isReadOnly
    ? describeReadOnlyReason(license)
    : isOfflineGrace
    ? "Offline grace mode active — reconnect to verify your license before the lease expires."
    : `Your ${license.plan === "trial" ? "14-day trial" : "license"} expires in ${license.days_remaining} day(s).`;

  const bannerTone = isReadOnly
    ? "border-rose-500/40 bg-rose-950/60 text-rose-100"
    : "border-amber-500/40 bg-amber-950/50 text-amber-100";

  return (
    <div
      role="status"
      className={`flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-1.5 text-[11px] ${bannerTone}`}
    >
      <div className="flex items-center gap-2 min-w-0">
        <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
        <span className="truncate font-medium">{copy}</span>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        {(license.reason === "lease_expired" ||
          license.reason === "clock_tampered" ||
          isOfflineGrace) && (
          <button
            type="button"
            disabled={refreshMutation.isPending}
            onClick={() => void refreshMutation.mutate()}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900/90 hover:bg-slate-800 px-2 py-0.5 text-[10.5px] font-medium text-slate-200 transition"
          >
            <RefreshCw
              className={`h-3 w-3 ${
                refreshMutation.isPending ? "animate-spin" : ""
              }`}
            />
            <span>Refresh</span>
          </button>
        )}

        <button
          type="button"
          onClick={() => openSettingsModal("license")}
          className="inline-flex items-center gap-1 rounded-md bg-indigo-600 hover:bg-indigo-500 px-2.5 py-0.5 text-[10.5px] font-semibold text-white transition"
        >
          <KeyRound className="h-3 w-3" />
          <span>Activate / Renew License</span>
        </button>

        {isReadOnly && license.purchase_url && (
          <a
            href={license.purchase_url}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 text-[10.5px] text-indigo-300 hover:text-indigo-200 underline"
          >
            <span>Buy Online</span>
            <ExternalLink className="h-2.5 w-2.5" />
          </a>
        )}

        {!isReadOnly && (
          <button
            type="button"
            onClick={() => setDismissedWarningKey(warningKey)}
            className="text-[10.5px] opacity-75 hover:opacity-100 px-1"
            aria-label="Dismiss license notice"
          >
            ×
          </button>
        )}
      </div>
    </div>
  );
};
