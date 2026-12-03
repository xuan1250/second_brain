export const API_BASE = "/api/v1";

export class ApiError extends Error {
  readonly status: number;
  readonly errorCode?: string;
  readonly detail?: unknown;

  constructor(
    message: string,
    status: number,
    options?: { errorCode?: string; detail?: unknown }
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = options?.errorCode;
    this.detail = options?.detail;
  }
}

export function isLicenseRequiredError(err: unknown): err is ApiError {
  return (
    err instanceof ApiError &&
    (err.status === 402 || err.errorCode === "license_required")
  );
}

interface ParsedErrorInfo {
  message: string;
  errorCode?: string;
  detail?: unknown;
}

async function extractApiErrorInfo(response: Response): Promise<ParsedErrorInfo> {
  let message = `HTTP ${response.status}: ${response.statusText}`;
  let errorCode: string | undefined;
  let detail: unknown;

  try {
    const payload = (await response.json()) as {
      detail?: unknown;
      message?: unknown;
      code?: unknown;
      error_code?: unknown;
    };

    if (payload && typeof payload === "object") {
      if (typeof payload.error_code === "string") {
        errorCode = payload.error_code;
      } else if (typeof payload.code === "string") {
        errorCode = payload.code;
      }

      if (payload.detail !== undefined && payload.detail !== null) {
        detail = payload.detail;
        if (typeof payload.detail === "string") {
          message = payload.detail;
        } else if (typeof payload.detail === "object") {
          const detailObj = payload.detail as {
            code?: unknown;
            error_code?: unknown;
            message?: unknown;
          };
          if (typeof detailObj.code === "string") {
            errorCode = detailObj.code;
          } else if (typeof detailObj.error_code === "string") {
            errorCode = detailObj.error_code;
          }
          if (typeof detailObj.message === "string" && detailObj.message.trim()) {
            message = detailObj.message;
          } else {
            message = JSON.stringify(payload.detail);
          }
        } else {
          message = String(payload.detail);
        }
      } else if (typeof payload.message === "string" && payload.message.trim()) {
        message = payload.message;
      }
    }
  } catch {
    // Fallback to HTTP status text when body is empty or malformed JSON
  }

  return { message, errorCode, detail };
}

export async function buildApiError(response: Response): Promise<ApiError> {
  const info = await extractApiErrorInfo(response);
  return new ApiError(info.message, response.status, {
    errorCode: info.errorCode,
    detail: info.detail,
  });
}

export async function parseApiError(response: Response): Promise<string> {
  const info = await extractApiErrorInfo(response);
  return info.message;
}

export async function requestJson<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const url = path.startsWith("/") ? `${API_BASE}${path}` : `${API_BASE}/${path}`;
  const response = await fetch(url, init);
  if (!response.ok) {
    throw await buildApiError(response);
  }
  return (await response.json()) as T;
}

export function jsonInit(method: string, body?: unknown): RequestInit {
  if (body === undefined) {
    return { method };
  }
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}
