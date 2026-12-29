// Thin fetch wrapper and shared formatting helpers for the launcher UI.

export async function api(path: string, options: RequestInit = {}): Promise<any> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data: any = null;
  try {
    data = await response.json();
  } catch {
    /* not JSON */
  }
  if (!response.ok) {
    const detail = data && data.detail;
    const list = detail && detail.errors
      ? detail.errors
      : (typeof detail === "string" ? [detail] : ["请求失败"]);
    throw new Error(list.join("\n"));
  }
  return data;
}

export function debounce<T extends (...args: any[]) => any>(fn: T, ms: number): (...args: Parameters<T>) => void {
  let timer: ReturnType<typeof setTimeout> | null = null;
  return (...args: Parameters<T>) => {
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

export function fmtNum(value: any, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  const n = Number(value);
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (Math.abs(n) >= 1e4) return (n / 1e3).toFixed(1) + "k";
  return n.toFixed(digits);
}

export function fmtExact(value: any): string {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toLocaleString("en-US");
}

export function fmtBytes(bytes: any): string {
  const n = Number(bytes) || 0;
  if (n >= 1024 ** 3) return (n / 1024 ** 3).toFixed(2) + " GiB";
  if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MiB";
  if (n >= 1024) return (n / 1024).toFixed(0) + " KiB";
  return n + " B";
}

export function fmtDuration(seconds: any): string {
  if (seconds === null || seconds === undefined) return "—";
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
}

export function fmtRate(tokens: any, seconds: any): string {
  const sec = Number(seconds) || 0;
  if (sec <= 0) return "—";
  return fmtNum(Number(tokens) / sec, 1) + " tok/s";
}

export function clock(ts: any): string {
  const d = new Date((Number(ts) || 0) * 1000);
  return d.toLocaleTimeString("zh-CN", { hour12: false });
}

export function fmtGiB(bytes: any): string {
  return fmtBytes(bytes);
}

export function findFlag(argv: any[], flag: string): any {
  const index = (argv || []).indexOf(flag);
  return index >= 0 && index + 1 < argv.length ? argv[index + 1] : null;
}
