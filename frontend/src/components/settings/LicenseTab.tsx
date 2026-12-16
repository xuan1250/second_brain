import React, { useState } from "react";
import {
  CheckCircle2,
  ExternalLink,
  KeyRound,
  Laptop,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Unplug,
} from "lucide-react";
import {
  useActivateLicenseMutation,
  useDeactivateLicenseMutation,
  useLicenseStatus,
  useRefreshLicenseMutation,
  useStartTrialMutation,
} from "../../hooks/useLicenseStatus";
import type { LicenseStatus } from "../../lib/types";
import { AlertBanner } from "../common/AlertBanner";
import { ConfirmDialog } from "../common/ConfirmDialog";

function formatPlanLabel(license: LicenseStatus): string {
  switch ((license.plan || "").toLowerCase()) {
    case "trial":
      return "14-Day Free Trial";
    case "monthly":
      return "Pro Monthly";
    case "yearly":
      return "Pro Annual";
    case "perpetual":
      return "Lifetime / Perpetual";
    default:
      return "Standard";
  }
}

function formatLeaseRemaining(iso: string | null | undefined): string | null {
  if (!iso) return null;
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return null;
  const diffMin = Math.round((ts - Date.now()) / 60_000);
  if (diffMin <= 0) return "Expired";
  if (diffMin < 60) return `${diffMin}m remaining`;
  const hours = Math.floor(diffMin / 60);
  const mins = diffMin % 60;
  return `${hours}h ${mins}m remaining`;
}

export const LicenseTab: React.FC = () => {
  const { data: license, isLoading, isError, error } = useLicenseStatus();
  const activateMutation = useActivateLicenseMutation();
  const trialMutation = useStartTrialMutation();
  const refreshMutation = useRefreshLicenseMutation();
  const deactivateMutation = useDeactivateLicenseMutation();

  const [licenseKeyInput, setLicenseKeyInput] = useState("");
  const [feedback, setFeedback] = useState<{
    variant: "success" | "error" | "info" | "warning";
    text: string;
  } | null>(null);
  const [showDeactivateConfirm, setShowDeactivateConfirm] = useState(false);

  if (isLoading && !license) {
    return (
      <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs text-slate-400">
        <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
        <span>Loading desktop license details...</span>
      </div>
    );
  }

  if (isError && !license) {
    return (
      <AlertBanner
        variant="error"
        title="Unable to check license status"
        message={
          error instanceof Error
            ? error.message
            : "Failed to query /api/v1/system/license."
        }
      />
    );
  }

  if (!license || !license.enforced) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-2 text-xs">
        <div className="flex items-center gap-2 text-emerald-300 font-semibold">
          <CheckCircle2 className="h-4 w-4" />
          <span>Self-Hosted / Developer Mode — License Not Enforced</span>
        </div>
        <p className="text-slate-400 leading-relaxed">
          Desktop license enforcement is disabled in this runtime environment
          (Docker Compose or local developer mode). All document ingestion and
          conversational RAG capabilities are unrestricted.
        </p>
      </div>
    );
  }

  const isBusy =
    activateMutation.isPending ||
    trialMutation.isPending ||
    refreshMutation.isPending ||
    deactivateMutation.isPending;

  const isActive = license.can_write;
  const leaseCountdown = formatLeaseRemaining(license.lease_expires_at);
  const canStartTrial =
    !isActive &&
    (license.state === "unlicensed" ||
      license.reason === "missing" ||
      license.reason === "corrupt_storage");
  const canRecoverTrial =
    !isActive && (canStartTrial || license.plan === "trial");

  const handleActivate = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = licenseKeyInput.trim();
    if (!trimmed) return;
    setFeedback(null);
    try {
      const res = await activateMutation.mutateAsync(trimmed);
      if (res.ok) {
        setLicenseKeyInput("");
        setFeedback({
          variant: "success",
          text: `Activated ${formatPlanLabel(res.license)} on this PC (${
            res.license.masked_key || "key verified"
          }).`,
        });
      } else {
        setFeedback({
          variant: "error",
          text: res.message || "License activation failed.",
        });
      }
    } catch (err: unknown) {
      setFeedback({
        variant: "error",
        text: err instanceof Error ? err.message : "License activation failed.",
      });
    }
  };

  const handleStartTrial = async (recover = false) => {
    setFeedback(null);
    try {
      const res = await trialMutation.mutateAsync(recover);
      if (res.ok) {
        setFeedback({
          variant: "success",
          text: "14-day free trial is now active on this PC.",
        });
      } else {
        setFeedback({
          variant: "error",
          text: res.message || "Could not start free trial.",
        });
      }
    } catch (err: unknown) {
      setFeedback({
        variant: "error",
        text: err instanceof Error ? err.message : "Could not start free trial.",
      });
    }
  };

  const handleRefresh = async () => {
    setFeedback(null);
    try {
      const res = await refreshMutation.mutateAsync();
      if (res.ok) {
        setFeedback({
          variant: res.offline_grace ? "warning" : "success",
          text: res.offline_grace
            ? "Offline grace active: keeping local access while license server is unreachable."
            : "License lease refreshed online.",
        });
      } else {
        setFeedback({
          variant: "error",
          text: res.message || "Online lease verification returned an error.",
        });
      }
    } catch (err: unknown) {
      setFeedback({
        variant: "error",
        text: err instanceof Error ? err.message : "Failed to refresh lease.",
      });
    }
  };

  const handleConfirmDeactivate = async () => {
    setFeedback(null);
    try {
      const res = await deactivateMutation.mutateAsync();
      if (res.ok) {
        setShowDeactivateConfirm(false);
        const seatsMsg =
          typeof res.seats_used === "number" &&
          typeof res.license.max_devices === "number"
            ? ` Seats used is now ${res.seats_used}/${res.license.max_devices}.`
            : "";
        setFeedback({
          variant: "info",
          text: `Deactivated this PC on the license server.${seatsMsg} Local workspace is now in Read-Only Mode.`,
        });
      } else {
        setFeedback({
          variant: "error",
          text:
            res.message ||
            "Could not confirm seat release with the license server.",
        });
      }
    } catch (err: unknown) {
      setFeedback({
        variant: "error",
        text: err instanceof Error ? err.message : "Seat deactivation failed.",
      });
    }
  };

  return (
    <div className="space-y-4 text-xs">
      {feedback && (
        <AlertBanner
          variant={feedback.variant}
          message={feedback.text}
          onDismiss={() => setFeedback(null)}
        />
      )}

      {/* Status Card */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            {isActive ? (
              <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0" />
            ) : (
              <ShieldAlert className="h-5 w-5 text-amber-400 shrink-0" />
            )}
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-bold text-white">
                  {isActive
                    ? `Active — ${formatPlanLabel(license)}`
                    : license.state === "unlicensed"
                    ? "Unlicensed"
                    : "Read-Only Mode"}
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                    isActive
                      ? license.offline_grace
                        ? "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                        : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                      : "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                  }`}
                >
                  {isActive
                    ? license.offline_grace
                      ? "Offline Grace"
                      : "Licensed"
                    : license.reason.replace(/_/g, " ")}
                </span>
              </div>
              <p className="text-[11px] text-slate-400 mt-0.5">
                {isActive
                  ? "Document uploads, indexing, and AI chat are enabled."
                  : "Existing documents, viewer, search, metadata edits, and thread history remain readable."}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isBusy}
              onClick={() => void handleRefresh()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50 transition"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${
                  refreshMutation.isPending ? "animate-spin" : ""
                }`}
              />
              <span>Refresh Status</span>
            </button>

            {license.purchase_url && (
              <a
                href={license.purchase_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 px-3 py-1.5 text-[11px] font-semibold text-white transition"
              >
                <span>Buy / Renew</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-2 border-t border-slate-800/80 text-[11px]">
          <div className="rounded-lg bg-slate-950/60 px-2.5 py-2 border border-slate-800/70">
            <div className="text-slate-500">License Key</div>
            <div className="font-mono text-slate-200 mt-0.5 truncate">
              {license.masked_key || "None"}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 px-2.5 py-2 border border-slate-800/70">
            <div className="text-slate-500">Account</div>
            <div className="text-slate-200 mt-0.5 truncate">
              {license.customer_email_masked || "—"}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 px-2.5 py-2 border border-slate-800/70">
            <div className="text-slate-500 flex items-center gap-1">
              <Laptop className="h-3 w-3" />
              <span>Device Seats</span>
            </div>
            <div className="text-slate-200 mt-0.5">
              {license.seats_used != null && license.max_devices != null
                ? `${license.seats_used} / ${license.max_devices} PCs`
                : "—"}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/60 px-2.5 py-2 border border-slate-800/70">
            <div className="text-slate-500">Offline Lease / Plan</div>
            <div className="text-slate-200 mt-0.5 truncate">
              {leaseCountdown || "—"}
              {license.days_remaining != null
                ? ` · ${license.days_remaining}d left`
                : ""}
            </div>
          </div>
        </div>
      </div>

      {/* Activate / Switch Key Form */}
      <form
        onSubmit={(e) => void handleActivate(e)}
        className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-2.5"
      >
        <div className="flex items-center gap-2 font-semibold text-slate-200">
          <KeyRound className="h-4 w-4 text-indigo-400" />
          <span>Activate or Switch License Key</span>
        </div>
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="text"
            value={licenseKeyInput}
            onChange={(e) => setLicenseKeyInput(e.target.value)}
            placeholder="Enter license key (e.g. SB-XXXX-XXXX-XXXX-XXXX)"
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none font-mono"
          />
          <button
            type="submit"
            disabled={isBusy || !licenseKeyInput.trim()}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 px-4 py-2 text-xs font-semibold text-white disabled:opacity-50 transition shrink-0"
          >
            {activateMutation.isPending && (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            )}
            <span>Activate Key</span>
          </button>
        </div>
        <p className="text-[11px] text-slate-400 leading-relaxed">
          Switching to a different key replaces the stored license on this PC
          and does not automatically release the previous key&apos;s seat. Click{" "}
          <strong>Deactivate This PC</strong> first if you want to free that
          seat for another machine.
        </p>
      </form>

      {/* Trial & Deactivation Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/50 p-3.5">
        <div className="flex flex-wrap items-center gap-2">
          {canStartTrial && (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => void handleStartTrial(false)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 px-3 py-1.5 text-[11px] font-semibold text-white disabled:opacity-50 transition"
            >
              <Sparkles className="h-3.5 w-3.5" />
              <span>Start 14-Day Free Trial</span>
            </button>
          )}
          {canRecoverTrial && (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => void handleStartTrial(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 px-3 py-1.5 text-[11px] font-medium text-slate-200 disabled:opacity-50 transition"
            >
              <span>Recover Existing Trial</span>
            </button>
          )}
        </div>

        {license.masked_key && license.status !== "deactivated" && (
          <button
            type="button"
            disabled={isBusy}
            onClick={() => setShowDeactivateConfirm(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-950/30 hover:bg-rose-900/50 px-3 py-1.5 text-[11px] font-medium text-rose-300 disabled:opacity-50 transition ml-auto"
          >
            <Unplug className="h-3.5 w-3.5" />
            <span>Deactivate This PC</span>
          </button>
        )}
      </div>

      <ConfirmDialog
        open={showDeactivateConfirm}
        onOpenChange={setShowDeactivateConfirm}
        zIndexClass="z-60"
        variant="danger"
        title="Deactivate License Seat on This PC?"
        description="Releasing this seat online frees one device activation for another PC and places Second Brain on this machine into Read-Only Mode. Your existing documents, notes, and chat history stay intact."
        confirmLabel="Deactivate This PC"
        isPending={deactivateMutation.isPending}
        onConfirm={handleConfirmDeactivate}
      />
    </div>
  );
};
