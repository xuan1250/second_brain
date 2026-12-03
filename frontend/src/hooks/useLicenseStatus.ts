import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  activateLicense,
  deactivateLicense,
  fetchLicenseStatus,
  refreshLicense,
  startFreeTrial,
} from "../lib/api";
import { queryKeys } from "../lib/queryKeys";

export function useLicenseStatus() {
  return useQuery({
    queryKey: queryKeys.license(),
    queryFn: () => fetchLicenseStatus(),
    staleTime: 60_000,
    refetchInterval: 300_000,
  });
}

export function useActivateLicenseMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (licenseKey: string) => activateLicense(licenseKey),
    onSuccess: (data) => {
      if (data?.license) {
        queryClient.setQueryData(queryKeys.license(), data.license);
      }
      void queryClient.invalidateQueries({ queryKey: queryKeys.license() });
    },
  });
}

export function useStartTrialMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (recover?: boolean) => startFreeTrial(Boolean(recover)),
    onSuccess: (data) => {
      if (data?.license) {
        queryClient.setQueryData(queryKeys.license(), data.license);
      }
      void queryClient.invalidateQueries({ queryKey: queryKeys.license() });
    },
  });
}

export function useRefreshLicenseMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => refreshLicense(),
    onSuccess: (data) => {
      if (data?.license) {
        queryClient.setQueryData(queryKeys.license(), data.license);
      }
      void queryClient.invalidateQueries({ queryKey: queryKeys.license() });
    },
  });
}

export function useDeactivateLicenseMutation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => deactivateLicense(),
    onSuccess: (data) => {
      if (data?.license) {
        queryClient.setQueryData(queryKeys.license(), data.license);
      }
      void queryClient.invalidateQueries({ queryKey: queryKeys.license() });
    },
  });
}
