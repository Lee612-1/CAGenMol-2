/** Standalone local mode requires no authentication or CSRF session cookies. */
export async function authHeaders(): Promise<Record<string, string>> {
  return {};
}
