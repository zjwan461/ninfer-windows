// Central reactive store and all launcher actions (the same logic the old app.js carried).

import { reactive } from "vue";
import { api, debounce, findFlag } from "./api";

function readTableChoice(): Record<string, string> {
  try {
    const parsed = JSON.parse(localStorage.getItem("ninfer.downloadTableChoice") || "{}");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

export const state = reactive<any>({
  schema: null,
  fields: [],
  fieldByKey: {},
  groups: [],
  values: {},
  artifactInfo: null,
  visionOptOut: new Set<string>(),
  visionAutoArmed: false,
  profiles: [],
  arch: null,
  vramGb: null,
  ramGb: null,
  ramAvailableGb: null,
  archSupported: true,
  hardwareNote: null,
  showAllProfiles: localStorage.getItem("ninfer.showAllProfiles") === "1",
  profileName: null,
  profileStatus: "",
  profileStatusWarn: false,
  profilesShown: 0,
  status: null,
  monitor: null,
  preview: null,
  estimate: null,
  logs: [],
  logFilter: "",
  paused: false,
  charts: {
    prefill: [] as (number | null)[],
    decode: [] as (number | null)[],
    accept: [] as (number | null)[],
    kv: [] as (number | null)[],
    gpu: [] as (number | null)[],
  },
  eventSource: null as EventSource | null,
  busy: false,
  downloads: null,
  dlLoaded: false,
  models: [],
  tab: "overview",
  toasts: [] as { id: number; kind: string; message: string }[],
  dlForm: {
    catalogKey: "",
    kitKey: "",
    customRepo: "",
    customFile: "",
    destRoot: "",
    endpoint: "",
    endpointCustom: "",
    proxy: "",
    proxyEnabled: false,
    connections: 8,
    tableChoice: readTableChoice(),
  },
  dlQuery: "",
  chat: {
    loaded: false,
    sending: false,
    messages: [] as any[],
    images: [] as any[],
    capabilities: {
      ok: false,
      serve_ready: false,
      vision: false,
      model_id: "",
      reason: "正在检测当前模型的图片输入能力…",
      image_types: ["image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"],
      max_images: 4,
      max_image_bytes: 8 * 1024 * 1024,
      max_total_bytes: 16 * 1024 * 1024,
    },
    tools: true,
    maxTokens: 8192,
    temperature: 0.7,
    draft: "",
    status: "",
    error: "",
    startedAt: 0,
    elapsed: 0,
  },
});

let toastId = 0;
export function toast(message: string, kind = ""): void {
  const id = ++toastId;
  state.toasts.push({ id, kind, message });
  const ms = kind === "err" ? 8000 : 3500;
  setTimeout(() => {
    const index = state.toasts.findIndex((t: any) => t.id === id);
    if (index >= 0) state.toasts.splice(index, 1);
  }, ms);
}

/* ------------------------------------------------------------ formatting UI */

export const STATE_LABEL: Record<string, [string, string]> = {
  stopped: ["已停止", "idle"],
  starting: ["加载中…", "starting"],
  ready: ["运行中", "ready"],
  crashed: ["已崩溃", "crashed"],
  external: ["外部实例", "external"],
};

export const VRAM_WARN_PCT = 75;
export const VRAM_DANGER_PCT = 90;

export function statusLabel(): [string, string] {
  const s = state.status;
  if (!s) return ["读取中…", "idle"];
  return STATE_LABEL[s.state] || [s.state, "idle"];
}

export function statusDetail(): string {
  const status = state.status;
  if (!status) return "";
  const detail: string[] = [];
  if (status.pid) detail.push(`PID ${status.pid}`);
  if (status.external_pid && status.state === "external") detail.push(`占用 PID ${status.external_pid}`);
  if (status.state === "ready") detail.push(`就绪 ${fmtUptime(status.uptime_s)}`);
  if (status.state === "starting") detail.push(`已等待 ${fmtUptime(status.uptime_s)}（加载权重）`);
  if (status.exit_code !== null && status.exit_code !== undefined && status.state === "crashed") {
    detail.push(`退出码 ${status.exit_code}`);
  }
  return detail.join(" · ");
}

function fmtUptime(seconds: any): string {
  if (seconds === null || seconds === undefined) return "—";
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
}

export function modelName(): string {
  const argv = (state.status && state.status.argv) || [];
  const artifact = argv[1] || "";
  return findFlag(argv, "--model-id") || (artifact ? artifact.split(/[\\/]/).pop() : "—");
}

export function running(): boolean {
  const s = state.status;
  return !!s && (s.state === "starting" || s.state === "ready");
}

/* ------------------------------------------------------------------- init */

export async function init(): Promise<void> {
  try {
    const [schema, settings] = await Promise.all([api("/api/schema"), api("/api/settings")]);
    state.schema = schema;
    state.fields = schema.fields;
    state.fieldByKey = Object.fromEntries(schema.fields.map((f: any) => [f.key, f]));
    state.groups = schema.groups;
    state.values = { ...schema.defaults };
    if (settings.last_values && Object.keys(settings.last_values).length) {
      Object.assign(state.values, settings.last_values);
    }
    await refreshArtifactInfo();
    await refreshProfiles();
    // The first visit without a saved "last profile" auto-loads one; on later visits the profile
    // name is restored, but its values only live in settings.last_values (saved on start/stop).
    // Load it explicitly when the form is still empty so a reload does not show a stale half-form.
    if (state.profileName && !state.values.artifact) {
      await loadProfile(state.profileName);
    }
    await refreshModels();
    await refreshStatus();
    await loadChatHistory();
    schedulePreview();
    scheduleEstimate();
    connectLogs();
    setInterval(refreshStatus, 1000);
    setInterval(refreshMonitor, 2000);
    setInterval(sampleCharts, 2000);
    setInterval(() => { refreshDownloads(false); }, 1000);
    refreshDownloads(true);
    const hashTab = location.hash.slice(1);
    if (["overview", "config", "download", "logs", "chat"].includes(hashTab)) switchTab(hashTab);
  } catch (error: any) {
    toast("初始化失败：" + error.message, "err");
  }
}

/* ------------------------------------------------------------------ tabs */

export const TABS: { id: string; title: string }[] = [
  { id: "overview", title: "总览" },
  { id: "config", title: "配置" },
  { id: "download", title: "下载" },
  { id: "logs", title: "日志" },
  { id: "chat", title: "对话" },
];

export function switchTab(name: string): void {
  state.tab = name;
  if (name === "config") schedulePreview();
  if (name === "download") refreshDownloads(true);
  if (name === "chat" && !state.chat.loaded) void loadChatHistory();
  if (location.hash.slice(1) !== name) history.replaceState(null, "", `#${name}`);
}

/* ---------------------------------------------------------------- fields */

const scheduleArtifactInfo = debounce(() => { refreshArtifactInfo(); }, 350);
const schedulePreview = debounce(() => { renderPreview(); }, 280);
let estimateTimer: ReturnType<typeof setTimeout> | null = null;
const scheduleEstimate = debounce(() => { refreshEstimate(); }, 500);

export function valueOf(key: string): any {
  return state.values[key];
}

export function fieldVisible(field: any): boolean {
  const rule = field.show_if;
  if (!rule) return true;
  const value = state.values[rule.key];
  if (Array.isArray(rule.values)) return rule.values.includes(value);
  if (rule.nonempty) return value !== null && value !== undefined && String(value).trim() !== "";
  return true;
}

export function specNote(): string {
  const spec = String(state.values.spec || "");
  const field = state.fieldByKey.spec;
  const info = field && field.choice_info ? field.choice_info[spec] || null : null;
  return (info && info.note) || "";
}

export function specChoicesDisabled(): Set<string> {
  const info = state.artifactInfo;
  if (!info || !info.ok) return new Set<string>();
  const allowed = new Set<string>([...(info.speculative_backends || []), "dspine", "dmtp", "none"]);
  const disabled = new Set<string>();
  for (const choice of state.fieldByKey.spec.choices || []) {
    if (!allowed.has(choice)) disabled.add(choice);
  }
  return disabled;
}

export function lmHeadDraftDisabled(): { disabled: boolean; title: string } {
  const spec = String(state.values.spec || "");
  const artifact = state.artifactInfo;
  const proposal = !(artifact && artifact.ok) || artifact.proposal;
  const specAllows = spec !== "dspine" && spec !== "none";
  return {
    disabled: !(proposal && specAllows),
    title: spec === "none"
      ? "--spec none 时不能启用 --lm-head-draft"
      : !specAllows
        ? "DSpine 使用全词表 head，不接受 --lm-head-draft"
      : (!proposal ? "该 artifact 不含 proposal 组件" : ""),
  };
}

export function visionAvailable(): boolean {
  const info = state.artifactInfo;
  if (!info) return true;
  return info.ok ? info.components.includes("vision") : true;
}

export function visionTitle(): string {
  const info = state.artifactInfo;
  return info && info.ok && !info.components.includes("vision") ? "该 artifact 不含 vision 组件" : "";
}

export function artifactSummary(): string {
  const info = state.artifactInfo;
  if (!state.values.artifact) return "";
  if (!info) return "";
  if (!info.ok) return "无法读取 artifact：" + (info.error || "未知错误");
  const parts = ["组件：" + (info.components.join(", ") || "无")];
  if (info.speculative_backends.length) {
    parts.push("可用投机：" + info.speculative_backends.map((b: string) => b.toUpperCase()).join("/"));
  } else {
    parts.push("不支持投机解码");
  }
  if (!info.components.includes("vision")) parts.push("无视觉");
  if (info.architecture) parts.push("架构 " + info.architecture);
  if (info.max_context) parts.push("上下文上限 " + info.max_context);
  if (info.parts && info.parts.length) {
    parts.push(`拆分产物：入口 + ${info.parts.length} 个续卷（${info.parts.join("、")}）`);
    if (info.missing_parts && info.missing_parts.length) {
      parts.push(`缺少续卷：${info.missing_parts.join("、")}（入口和续卷必须放在同一目录）`);
    }
  }
  if (info.name) parts.push(info.name);
  return parts.join(" · ");
}

export function artifactOkState(): "" | "warn" {
  const info = state.artifactInfo;
  if (!info) return "";
  if (!info.ok) return "warn";
  return info.missing_parts && info.missing_parts.length ? "warn" : "";
}

export function onFieldChange(key: string): void {
  const field = state.fieldByKey[key];
  if (!field) return;
  const previous = key === "spec" ? String(state.values.spec || "") : "";
  if (key === "vision") rememberVisionChoice(Boolean(state.values.vision));
  if (key === "spec") applySpecDefaults(previous);
  if (key === "artifact") {
    state.visionAutoArmed = true;
    scheduleArtifactInfo();
  }
  // The lm_head_draft flag can be disabled; writing values happens in the component.
  if (key === "lm_head_draft") {
    const rule = lmHeadDraftDisabled();
    if (rule.disabled && state.values.lm_head_draft) state.values.lm_head_draft = false;
  }
  schedulePreview();
  scheduleEstimate();
}

function applySpecDefaults(previousSpec: string): void {
  const spec = String(state.values.spec || "");
  if (spec === "none") {
    state.values.draft_tokens = null;
    state.values.lm_head_draft = false;
    return;
  }
  if (!spec || spec === previousSpec) return;
  const field = state.fieldByKey.spec;
  const info = field && field.choice_info ? field.choice_info[spec] || null : null;
  if (info && info.draft_tokens) state.values.draft_tokens = info.draft_tokens;
}

function rememberVisionChoice(enabled: boolean): void {
  const info = state.artifactInfo;
  if (!info || !info.ok || !info.path) return;
  if (enabled) state.visionOptOut.delete(info.path);
  else state.visionOptOut.add(info.path);
}

export function applyValues(values: any): void {
  for (const field of state.fields) {
    if (values[field.key] === undefined) continue;
    state.values[field.key] = values[field.key];
  }
  state.values.custom_args = Array.isArray(values.custom_args)
    ? values.custom_args.map((row: any) => ({ flag: row.flag || "", value: row.value || "" }))
    : [];
  scheduleArtifactInfo();
  schedulePreview();
  scheduleEstimate();
}

export function addCustomArg(): void {
  state.values.custom_args = [...(state.values.custom_args || []), { flag: "", value: "" }];
  schedulePreview();
}

export function removeCustomArg(index: any): void {
  (state.values.custom_args || []).splice(Number(index), 1);
  schedulePreview();
}

export function onCustomArgInput(): void {
  schedulePreview();
}

/* --------------------------------------------------- artifact & preview */

export async function refreshArtifactInfo(): Promise<void> {
  const path = state.values.artifact;
  if (!path) {
    state.artifactInfo = null;
    return;
  }
  try {
    const info = await api("/api/artifact?path=" + encodeURIComponent(path));
    const previous = state.artifactInfo;
    // Keep `path` on the info so vision-opt-out is keyed by the artifact path.
    const withPath = { ...info, path: info.path || path };
    state.artifactInfo = withPath;
    applyArtifactCapabilities(withPath);
    void previous;
  } catch (error: any) {
    state.artifactInfo = { ok: false, error: error.message, path };
  }
}

function applyArtifactCapabilities(info: any): void {
  const known = Boolean(info && info.ok);
  // spec: keep external drafters selectable; switch an unsupported current spec to mtp (or off).
  if (known) {
    const allowed = new Set<string>([...(info.speculative_backends || []), "dspine", "dmtp", "none"]);
    const current = String(state.values.spec || "");
    if (current && !allowed.has(current)) {
      const fallback = allowed.has("mtp") ? "mtp" : ([...allowed][0] || "");
      state.values.spec = fallback || null;
      if (!fallback) state.values.draft_tokens = null;
      toast(fallback ? `该模型不支持 --spec ${current}，已切换为 --spec ${fallback}`
        : `该模型没有投机解码组件，已关闭 --spec ${current}`, "err");
      schedulePreview();
    }
  }
  for (const [key, supported, label] of [
    ["vision", known ? info.components.includes("vision") : true, "vision"],
    ["lm_head_draft", known ? info.proposal : true, "proposal"],
  ] as [string, boolean, string][]) {
    if (known && !supported && state.values[key]) {
      state.values[key] = false;
      toast(`该 artifact 不含 ${label} 组件，已关闭对应选项`, "err");
      schedulePreview();
    } else if (
      key === "vision" && known && supported && !state.values.vision
      && state.visionAutoArmed && !state.visionOptOut.has(info.path)
    ) {
      state.values.vision = true;
      state.visionAutoArmed = false;
      toast("该 artifact 含 vision 组件，已自动启用 --vision");
      schedulePreview();
    }
  }
}

export async function renderPreview(): Promise<void> {
  try {
    const result = await api("/api/preview", {
      method: "POST",
      body: JSON.stringify({ values: state.values }),
    });
    state.preview = result;
  } catch (error: any) {
    state.preview = { argv: [], display: "—", errors: [error.message], warnings: [] };
  }
}

export async function refreshEstimate(): Promise<void> {
  if (!state.values.artifact) {
    state.estimate = null;
    return;
  }
  try {
    state.estimate = await api("/api/estimate", {
      method: "POST",
      body: JSON.stringify({ values: state.values }),
    });
  } catch {
    state.estimate = null;
  }
}

export function estimateText(): string {
  const result = state.estimate;
  if (!result) return "";
  if (!result.artifact_ok) return "预检不可用";
  const need = Number(result.need_mib);
  const free = result.free_mib;
  let text = (free === null || free === undefined)
    ? `预检 ${(need / 1024).toFixed(1)} GiB`
    : `预检 ${(need / 1024).toFixed(1)}/${(Number(free) / 1024).toFixed(1)} GiB`;
  const hostNeed = Number(result.host_need_mib) || 0;
  if (hostNeed > 0) {
    const hostFree = result.host_free_mib;
    text += (hostFree === null || hostFree === undefined)
      ? ` · 内存 ${(hostNeed / 1024).toFixed(1)} GiB`
      : ` · 内存 ${(hostNeed / 1024).toFixed(1)}/${(Number(hostFree) / 1024).toFixed(1)} GiB`;
  }
  return text;
}

export function estimateOk(): boolean {
  return Boolean(state.estimate && state.estimate.ok);
}

export function estimateTitle(): string {
  const r = state.estimate;
  if (!r) return "";
  if (!r.artifact_ok) return "读不到 artifact 大小，无法估算权重占用";
  const lines: string[] = [];
  const weights = Number(r.weights_mib) || 0;
  const hostNeed = Number(r.host_need_mib) || 0;
  lines.push(
    `常驻显存权重 ${(weights / 1024).toFixed(1)} GiB（${r.moe ? "MoE" : "稠密模型"}）`
    + (Number(r.table_mib) > 0 ? `；n-gram 表 ${(Number(r.table_mib) / 1024).toFixed(1)} GiB` : ""),
  );
  if (r.free_mib === null || r.free_mib === undefined) {
    lines.push("读不到显卡余量，只显示估算需求");
  } else if (r.ok) {
    lines.push(`估算显存够用（当前空闲 ${(r.free_now_mib / 1024).toFixed(1)} GiB）`);
  }
  if (hostNeed > 0) {
    const avail = (r.host_available_mib === null || r.host_available_mib === undefined)
      ? "未知"
      : `${(Number(r.host_available_mib) / 1024).toFixed(1)} GiB`;
    lines.push(`主机内存常驻数据 ${(hostNeed / 1024).toFixed(1)} GiB，当前可用 ${avail}`);
  }
  if (r.ok === false && r.note) lines.push(r.note);
  else if (r.ok === false) lines.push("估算显存或内存不足");
  return lines.join("\n");
}

/* -------------------------------------------------------------- status */

export async function refreshStatus(): Promise<void> {
  try {
    state.status = await api("/api/status");
  } catch { /* launcher restarting */ }
}

export async function refreshMonitor(): Promise<void> {
  const status = state.status;
  if (!status || (status.state !== "ready" && status.state !== "external")) {
    state.monitor = null;
    return;
  }
  try {
    const data = await api("/api/monitor");
    state.monitor = data && data.ok === false ? null : data;
  } catch { /* transient */ }
}

export async function startServe(): Promise<void> {
  if (state.busy) return;
  state.busy = true;
  try {
    await api("/api/start", { method: "POST", body: JSON.stringify({ values: state.values }) });
    toast("serve 启动中，正在加载权重…", "ok");
    switchTab("overview");
    await refreshStatus();
  } catch (error: any) {
    toast(error.message, "err");
    await renderPreview();
  } finally {
    state.busy = false;
    await refreshStatus();
  }
}

export async function stopServe(): Promise<void> {
  if (state.busy) return;
  state.busy = true;
  try {
    const result = await api("/api/stop", { method: "POST" });
    if (result && result.pid !== null && result.pid !== undefined) {
      toast(`serve 仍在运行（PID ${result.pid}），请查看日志`, "err");
    } else {
      toast("serve 已停止", "ok");
    }
  } catch (error: any) {
    toast(error.message, "err");
  } finally {
    state.busy = false;
    await refreshStatus();
  }
}

export async function killExternal(): Promise<void> {
  const pid = state.status && state.status.external_pid;
  if (!pid) return;
  if (!window.confirm(`结束占用端口的进程 PID ${pid}？`)) return;
  try {
    const result = await api("/api/kill-external", { method: "POST", body: JSON.stringify({ pid }) });
    toast(result.message, "ok");
  } catch (error: any) {
    toast(error.message, "err");
  }
  await refreshStatus();
}

/* ------------------------------------------------------------- profiles */

const GROUP_RULES: [RegExp, string][] = [
  [/^Bonsai2\.5-27B VL/, "Bonsai 2.5 27B"],
  [/^GSQ-RCO /, "Qwen3.8-27B GSQ-RCO"],
  [/^Qwen3\.8-27B/, "Qwen3.8-27B"],
  [/^Qwen4-35B-A3B Uncensored/, "Qwen4-35B-A3B Uncensored"],
  [/^Qwen4-35B-A3B/, "Qwen4-35B-A3B"],
];

export function profileGroup(profile: any): string {
  if (profile.group) return profile.group;
  const base = String(profile.name || "").replace(/（≥\d+ GB）$/, "");
  for (const [pattern, group] of GROUP_RULES) {
    if (pattern.test(base)) return group;
  }
  return "其他";
}

export function profileFits(profile: any): boolean {
  if (!profile.builtin) return true;
  if (profile.arch && state.arch && profile.arch !== state.arch) return false;
  if (profile.min_vram_gb != null && state.vramGb != null && profile.min_vram_gb > state.vramGb) return false;
  if (profile.min_ram_gb != null && state.ramGb != null && profile.min_ram_gb > state.ramGb) return false;
  return true;
}

export function visibleProfiles(keep = ""): any[] {
  const knowsHardware = Boolean(state.arch || state.vramGb != null || state.ramGb != null);
  return state.profiles.filter((profile: any) => {
    if (!profile.builtin) return true;
    if (state.showAllProfiles || !knowsHardware) return true;
    if (profile.name === keep || profile.name === state.profileName) return true;
    return profileFits(profile);
  });
}

export function groupedProfiles(keep = ""): { group: string; items: any[] }[] {
  const map = new Map<string, any[]>();
  for (const profile of visibleProfiles(keep)) {
    const group = profileGroup(profile);
    if (!map.has(group)) map.set(group, []);
    map.get(group)!.push(profile);
  }
  return [...map.entries()].map(([group, items]) => ({ group, items }))
    .sort((a, b) => a.group.localeCompare(b.group, "en"));
}

export async function refreshProfiles(): Promise<void> {
  try {
    const result = await api("/api/profiles");
    state.profiles = result.profiles;
    state.arch = result.arch || null;
    state.vramGb = result.vram_gb ?? null;
    state.ramGb = result.ram_gb ?? null;
    state.ramAvailableGb = result.ram_available_gb ?? null;
    state.archSupported = result.arch_supported !== false;
    state.hardwareNote = result.hardware_note || null;
    const desired = result.last || result.suggested || "";
    if (desired) state.profileName = desired;
    if (result.auto && desired && !state.sawAutoProfile) {
      state.sawAutoProfile = true;
      await loadProfile(desired);
      const card = result.gpu && result.gpu.name ? `（${result.gpu.name}）` : "";
      state.profileStatus = `已按显卡自动选择${card}`;
      toast(`已按显卡自动载入档案「${desired}」${card}`);
    } else {
      updateProfileStatus();
    }
  } catch (error: any) {
    state.profileStatus = "读取档案失败：" + error.message;
  }
}

export function updateProfileStatus(extra = ""): void {
  const total = state.profiles.length;
  const shown = visibleProfiles().length;
  let text = shown < total ? `${shown}/${total} 个档案` : `${total} 个档案`;
  if (shown < total) {
    const hidden = state.profiles.filter((p: any) => !visibleProfiles().some((v: any) => v.name === p.name));
    const archHidden = hidden.filter((p: any) => p.arch && state.arch && p.arch !== state.arch).length;
    const vramHidden = hidden.filter((p: any) =>
      p.min_vram_gb != null && state.vramGb != null && p.min_vram_gb > state.vramGb).length;
    const ramHidden = hidden.filter((p: any) =>
      p.min_ram_gb != null && state.ramGb != null && p.min_ram_gb > state.ramGb).length;
    const reasons: string[] = [];
    if (vramHidden) reasons.push(`显存不足 ${vramHidden}`);
    if (ramHidden) reasons.push(`内存不足 ${ramHidden}`);
    if (archHidden) reasons.push(`架构不符 ${archHidden}`);
    text += ` · 已隐藏 ${total - shown} 个不适用本机的预设`;
    if (reasons.length) text += `（${reasons.join("、")}）`;
  }
  const hw: string[] = [];
  if (state.vramGb != null) hw.push(`显存 ${state.vramGb} GB`);
  if (state.ramGb != null) hw.push(`内存 ${state.ramGb} GB`);
  if (hw.length) text += ` · 本机 ${hw.join(" / ")}`;
  if (state.hardwareNote) text += ` · ${state.hardwareNote}`;
  if (extra) text += ` · ${extra}`;
  state.profileStatus = text;
  state.profileStatusWarn = Boolean(state.hardwareNote);
}

export function toggleProfileScope(): void {
  state.showAllProfiles = !state.showAllProfiles;
  localStorage.setItem("ninfer.showAllProfiles", state.showAllProfiles ? "1" : "0");
  updateProfileStatus();
}

export async function loadProfile(name?: string): Promise<void> {
  const target = name !== undefined ? name : state.profileName;
  if (!target) {
    state.profileName = null;
    state.profileStatus = "未载入档案";
    return;
  }
  api("/api/settings", { method: "POST", body: JSON.stringify({ last_profile: target }) }).catch(() => {});
  const profile = state.profiles.find((item: any) => item.name === target);
  if (!profile) return;
  state.profileName = target;
  // The engine is machine-level: keep a usable path rather than clearing the form.
  const values = { ...profile.values };
  if (!values.engine_binary) delete values.engine_binary;
  applyValues(values);
  state.profileStatus = `已载入：${target}`;
  toast(`已载入档案「${target}」`);
}

function planValueText(value: any): string {
  if (value === null || value === undefined || value === "") return "默认";
  return String(value);
}

export function describePlanChanges(changes: any[]): string {
  return (changes || []).map((change: any) => {
    const field = state.fieldByKey[change.key];
    const label = (field && field.label ? field.label : change.key)
      .replace(/\s*（--[^）]*）\s*$/, "");
    return `${label} ${planValueText(change.from)} → ${planValueText(change.to)}`;
  }).join("；");
}

/** Ask the backend for the best plan on this machine and adopt it.
 *
 * This is deliberately manual only: loading a preset, refreshing the page or applying a download
 * never rewrites the user's values. The top-bar 自动最佳配置 button is the single entry point.
 */
export async function autoTunePlan(): Promise<boolean> {
  if (!state.values.artifact) {
    toast("先选择模型文件，才能按本机硬件自动调优", "err");
    return false;
  }
  const profile = state.profiles.find((p: any) => p.name === state.profileName);
  const minVramGb = profile && profile.builtin ? (profile.min_vram_gb ?? null) : null;
  try {
    const result = await api("/api/plan", {
      method: "POST",
      body: JSON.stringify({ values: state.values, min_vram_gb: minVramGb }),
    });
    if (!result || !result.artifact_ok) {
      toast("模型文件可用后才能自动调优", "err");
      return false;
    }
    if (!result.changed) {
      toast(result.note || "当前配置已是本机最佳方案");
      return false;
    }
    applyValues(result.values);
    await refreshArtifactInfo();
    schedulePreview();
    scheduleEstimate();
    toast("已按本机硬件采用最佳配置：" + describePlanChanges(result.changes), "ok");
    return true;
  } catch (error: any) {
    toast("自动调优失败：" + error.message, "err");
    return false;
  }
}

export async function saveProfile(name: string): Promise<void> {
  if (!name || !name.trim()) return;
  try {
    await api("/api/profiles", {
      method: "POST",
      body: JSON.stringify({ name: name.trim(), values: state.values }),
    });
    state.profileName = name.trim();
    await refreshProfiles();
    toast(`已保存档案「${state.profileName}」`, "ok");
  } catch (error: any) {
    toast("保存失败：" + error.message, "err");
  }
}

export async function deleteProfile(name: string): Promise<void> {
  if (!name) return;
  if (!window.confirm(`删除档案「${name}」？`)) return;
  try {
    await api("/api/profiles?name=" + encodeURIComponent(name), { method: "DELETE" });
    if (state.profileName === name) state.profileName = null;
    await refreshProfiles();
    toast(`已删除「${name}」`, "ok");
  } catch (error: any) {
    toast("删除失败：" + error.message, "err");
  }
}

export function exportBat(): void {
  const name = state.profileName;
  if (!name) { toast("先选择一个档案", "err"); return; }
  window.location.href = "/api/profiles/bat?name=" + encodeURIComponent(name);
}

export async function restorePresets(): Promise<void> {
  if (!window.confirm("重新导入内置预设？同名档案会被覆盖。")) return;
  try {
    const result = await api("/api/profiles/presets?overwrite=true", { method: "POST" });
    await refreshProfiles();
    toast(`已恢复 ${result.added.length} 个预设`, "ok");
  } catch (error: any) {
    toast("恢复失败：" + error.message, "err");
  }
}

/* --------------------------------------------------------------- models */

export async function refreshModels(): Promise<void> {
  try {
    const result = await api("/api/models");
    state.models = result.models || [];
  } catch { /* optional helper */ }
}

/* ----------------------------------------------------------------- logs */

export function connectLogs(): void {
  if (state.eventSource) state.eventSource.close();
  const source = new EventSource("/api/logs?history=400");
  state.eventSource = source;
  source.onmessage = (event) => {
    let item: any;
    try { item = JSON.parse(event.data); } catch { return; }
    if (!item || typeof item.text !== "string") return;
    state.logs.push(item);
    if (state.logs.length > 3000) state.logs.splice(0, state.logs.length - 3000);
  };
}

export async function clearLogs(): Promise<void> {
  state.logs = [];
  try { await api("/api/logs/clear", { method: "POST" }); } catch { /* ignore */ }
}

/* ------------------------------------------------------------ downloads */

export async function refreshDownloads(force = false): Promise<void> {
  const busy = state.downloads && state.downloads.jobs.some(
    (job: any) => job.state === "running" || job.state === "queued");
  if (!force && state.tab !== "download" && !busy) return;
  try {
    const data = await api("/api/downloads");
    state.downloads = data;
    if (!state.dlLoaded) {
      state.dlForm.destRoot = (data.roots && data.roots[0]) || "";
      state.dlForm.endpoint = data.endpoint || (data.mirrors && data.mirrors[0] && data.mirrors[0].value) || "";
      state.dlForm.proxy = data.proxy || "";
      state.dlForm.proxyEnabled = Boolean(data.proxy);
      state.dlForm.connections = data.connections || 8;
      state.dlLoaded = true;
    }
  } catch (error) {
    // Launcher restarting; keep the previous render.
    console.error("下载页刷新失败", error);
  }
}

export function catalogKey(item: any): string {
  return item.repo + "|" + item.filename;
}

export function catalogSelected(): any | null {
  const info = state.downloads;
  if (!info) return null;
  return (info.catalog || []).find((entry: any) => catalogKey(entry) === state.dlForm.catalogKey) || null;
}

export function catalogIsModel(item: any): boolean {
  return !item || !item.kind || item.kind === "model";
}

export function catalogKitLabel(item: any): string {
  const labels: Record<string, string> = {
    table: "n-gram / Engram 表",
    drafter: "drafter 草稿模型",
    adapter: "loop 适配器",
  };
  return labels[item && item.kind] || "配套组件";
}

export function catalogItemKey(item: any): string {
  return item && item.key ? String(item.key) : catalogKey(item);
}

export function catalogKitSelected(): any | null {
  const info = state.downloads;
  if (!info || !state.dlForm.kitKey) return null;
  return (info.catalog || []).find((entry: any) => catalogItemKey(entry) === state.dlForm.kitKey) || null;
}

/** Required companion artifacts of a catalog entry (resolved recursively, deduplicated). */
export function catalogRequires(item: any): any[] {
  const info = state.downloads;
  if (!info || !item) return [];
  const out: any[] = [];
  const seen = new Set<string>();
  const visit = (entry: any, depth: number): void => {
    for (const ref of entry.requires || []) {
      const dep = typeof ref === "string"
        ? (info.catalog || []).find((e: any) => e.key === ref)
        : ref;
      if (!dep || depth > 4) continue;
      const key = catalogItemKey(dep);
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(dep);
      visit(dep, depth + 1);
    }
  };
  visit(item, 0);
  return out;
}

/** Tables of one table family are row-format alternatives for the same required weight table. */
export function catalogTableAlternatives(baseDep: any): any[] {
  if (!baseDep) return [];
  if (baseDep.kind !== "table" || !baseDep.table_family) return [baseDep];
  const info = state.downloads;
  const matching = ((info && info.catalog) || []).filter(
    (entry: any) => entry.kind === "table" && entry.table_family === baseDep.table_family);
  return matching.length ? matching : [baseDep];
}

/** Some builds cannot use a lower-bit table even though its geometry matches. */
export function catalogTableCompatible(item: any, table: any): boolean {
  if (!table) return false;
  const tags = Array.isArray(table.incompatible_tags) ? table.incompatible_tags : [];
  if (!tags.length) return true;
  const haystack = `${(item && item.key) || ""} ${(item && item.label) || ""}`.toLowerCase();
  return !tags.some((tag: any) => haystack.includes(String(tag).toLowerCase()));
}

export function catalogTableChoice(item: any, baseDep: any, alternatives?: any[]): any {
  const options = alternatives || catalogTableAlternatives(baseDep);
  const key = state.dlForm.tableChoice && state.dlForm.tableChoice[catalogItemKey(baseDep)];
  const chosen = options.find((alt: any) => catalogItemKey(alt) === key);
  return chosen && catalogTableCompatible(item, chosen) ? chosen : baseDep;
}

/** Required artifacts resolved to the row format the user selected for this model. */
export function catalogRequirementSlots(item: any): any[] {
  if (!item) return [];
  return catalogRequires(item).map((base: any) => {
    if (base.kind !== "table") {
      return { base, selected: base, alternatives: [base], compatible: [true] };
    }
    const alternatives = catalogTableAlternatives(base);
    return {
      base,
      selected: catalogTableChoice(item, base, alternatives),
      alternatives,
      compatible: alternatives.map((alt: any) => catalogTableCompatible(item, alt)),
    };
  });
}

export function catalogResolvedRequires(item: any): any[] {
  return catalogRequirementSlots(item).map((slot: any) => slot.selected);
}

export function setCatalogTableChoice(baseDep: any, tableKey: string): void {
  const item = catalogSelected();
  if (!item || !baseDep) return;
  const target = catalogTableAlternatives(baseDep).find(
    (alt: any) => catalogItemKey(alt) === tableKey);
  if (!target || !catalogTableCompatible(item, target)) return;
  if (!state.dlForm.tableChoice) state.dlForm.tableChoice = {};
  state.dlForm.tableChoice[catalogItemKey(baseDep)] = tableKey;
  try {
    localStorage.setItem("ninfer.downloadTableChoice", JSON.stringify(state.dlForm.tableChoice));
  } catch {
    /* storage may be unavailable in a private context; the in-memory choice still works */
  }
}

/** A group header note when every model in the group requires the same table(s). */
export function catalogGroupHint(items: any[]): string {
  if (!items || items.length < 2) return "";
  const entries = items.map((item: any) => {
    const deps = catalogRequires(item);
    return { deps, signature: deps.map((dep: any) => catalogItemKey(dep)).join("|") };
  }).filter((entry: any) => entry.signature);
  if (!entries.length) return "";
  const signature = entries[0].signature;
  if (!entries.every((entry: any) => entry.signature === signature)) return "";
  const deps = entries[0].deps;
  const prefix = entries.length === items.length ? "共用" : "部分型号需要";
  if (deps.length === 1 && deps[0].kind === "table") {
    const format = deps[0].format ? `${deps[0].format} · ` : "";
    return `${prefix}必需查表权重 · ${format}${deps[0].size_gb} GB`;
  }
  return `${prefix} ${deps.length} 个必需数据文件`;
}

export function catalogTableWhy(table: any): string {
  const key = String((table && table.key) || "");
  if (key.startsWith("qwen4-35b-a3b-ngram-")) {
    return "这是 Qwen4-35B-A3B 的必需 PLE 查表权重，约 205 亿个值（BF16 格式为 40.96 GB）；"
      + "不是加速用的小 n-gram 表。运行时可从磁盘按需读取，不必全部放进显存。";
  }
  return "这是模型运行必需的查表权重，不是可选的加速组件。";
}

const CATALOG_GROUP_RULES: [RegExp, string][] = [
  [/^Ternary Bonsai/, "Bonsai 2.5 27B"],
  [/^Qwen3\.8-27B GSQ-RCO/, "Qwen3.8-27B GSQ-RCO"],
  [/^Qwen3\.8-27B/, "Qwen3.8-27B"],
  [/^Qwen4-35B-A3B Uncensored/, "Qwen4-35B-A3B Uncensored"],
  [/^Qwen4-35B-A3B/, "Qwen4-35B-A3B"],
];

export function catalogGroupFor(item: any): string {
  if (item.group) return item.group;
  const label = String(item.label || "");
  for (const [pattern, group] of CATALOG_GROUP_RULES) {
    if (pattern.test(label)) return group;
  }
  return "其他";
}

function catalogGrouped(mode: "models" | "kits"): { group: string; items: any[] }[] {
  const info = state.downloads;
  if (!info) return [];
  const query = state.dlQuery.trim().toLowerCase();
  const map = new Map<string, any[]>();
  for (const item of info.catalog || []) {
    const isModel = catalogIsModel(item);
    if (mode === "models" && !isModel) continue;
    if (mode === "kits" && isModel) continue;
    if (query) {
      const deps = catalogRequires(item).map((dep: any) => `${dep.label} ${dep.filename}`).join(" ");
      const hay = `${item.label} ${item.repo} ${item.filename} ${item.note || ""} ${item.group || ""} ${deps}`.toLowerCase();
      if (!hay.includes(query)) continue;
    }
    const group = mode === "kits" ? catalogKitLabel(item) : catalogGroupFor(item);
    if (!map.has(group)) map.set(group, []);
    map.get(group)!.push(item);
  }
  return [...map.entries()].map(([group, items]) => ({ group, items }))
    .sort((a, b) => {
      if (mode === "kits") {
        const order = ["n-gram / Engram 表", "drafter 草稿模型", "loop 适配器", "配套组件"];
        return order.indexOf(a.group) - order.indexOf(b.group);
      }
      return a.group.localeCompare(b.group, "en");
    });
}

export function catalogGroups(): { group: string; items: any[] }[] {
  return catalogGrouped("models");
}

export function catalogKitGroups(): { group: string; items: any[] }[] {
  return catalogGrouped("kits");
}

export function currentEndpoint(): string {
  return state.dlForm.endpoint === "custom" ? state.dlForm.endpointCustom.trim() : state.dlForm.endpoint;
}

export function downloadConnections(): number {
  const max = (state.downloads && state.downloads.max_connections) || 32;
  const value = Math.round(Number(state.dlForm.connections));
  if (!Number.isFinite(value)) return 8;
  return Math.min(max, Math.max(1, value));
}

async function requestDownload(
  entry: any,
  meta: { bundle?: string; role?: string; tableKey?: string } = {},
): Promise<void> {
  await api("/api/downloads", {
    method: "POST",
    body: JSON.stringify({
      repo: entry.repo,
      filename: entry.filename,
      dest_root: state.dlForm.destRoot || null,
      endpoint: currentEndpoint() || null,
      proxy: state.dlForm.proxyEnabled ? (state.dlForm.proxy.trim() || "") : "",
      connections: downloadConnections(),
      ...(meta.bundle ? { bundle: meta.bundle } : {}),
      ...(meta.role ? { role: meta.role } : {}),
      ...(meta.tableKey ? { table_key: meta.tableKey } : {}),
    }),
  });
}

function parentDir(path: string): string {
  return String(path || "")
    .replace(/[\\/][^\\/]*$/, "")
    .replace(/\\/g, "/")
    .replace(/\/+$/, "")
    .toLowerCase();
}

function newBundleId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `b-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function catalogEntryForJob(job: any): any | null {
  const info = state.downloads;
  return ((info && info.catalog) || []).find(
    (entry: any) => entry.repo === job.repo && entry.filename === job.filename) || null;
}

function downloadRootForDest(dest: any): string {
  const info = state.downloads;
  const files = (info && info.files) || {};
  const directory = parentDir(String(dest || ""));
  return Object.keys(files).find((root) => parentDir(root) === directory)
    || String(dest || "").replace(/[\\/][^\\/]*$/, "");
}

/** Disk + task status of one catalog artifact in a save root. */
export function downloadArtifactStatus(entry: any, root: string): any {
  const info = state.downloads;
  const directory = parentDir(`${root || ""}\\${(entry && entry.filename) || ""}`);
  const jobs = (info && info.jobs) || [];
  const job = [...jobs].reverse().find((candidate: any) =>
    candidate.repo === entry.repo && candidate.filename === entry.filename
    && parentDir(candidate.dest) === directory) || null;
  const record = info && info.files && info.files[root] && info.files[root][entry.filename];
  const expected = Number(entry.size_bytes || 0);
  const complete = Boolean(record && record.exists
    && (!expected || Number(record.size) === expected));
  if (complete) return { state: "present", job, percent: 100 };
  if (job && ["running", "queued", "paused"].includes(job.state)) {
    return { state: job.state, job, percent: job.percent };
  }
  if (job && job.state === "failed") return { state: "failed", job, percent: job.percent };
  if (job && job.state === "cancelled") return { state: "cancelled", job, percent: job.percent };
  if (record && record.exists) return { state: "partial", job, percent: null };
  return { state: "missing", job, percent: null };
}

export function downloadArtifactPath(entry: any, root: string): string {
  const status = downloadArtifactStatus(entry, root);
  if (status.job && status.job.dest) return String(status.job.dest);
  const directory = String(root || "").replace(/[\\/]+$/, "");
  const separator = directory.includes("\\") ? "\\" : "/";
  return directory + separator + entry.filename;
}

/** True for a model artifact (or a custom file); false for a companion-only catalog entry. */
export function downloadIsModel(job: any): boolean {
  return catalogIsModel(catalogEntryForJob(job));
}

export function downloadJobRoleLabel(job: any): string {
  const item = catalogEntryForJob(job);
  if (!item) return job.role === "model" ? "模型文件" : "";
  if (catalogIsModel(item)) return "模型文件";
  if (item.kind === "table") return "必需共享表";
  if (item.kind === "drafter") return "草稿模型";
  if (item.kind === "adapter") return "适配器";
  return "必需组件";
}

export function downloadJobIsShared(job: any): boolean {
  const item = catalogEntryForJob(job);
  return Boolean(item && item.kind === "table");
}

/** One card per started download action (model + its dependencies); legacy jobs stand alone. */
export function downloadJobGroups(): any[] {
  const jobs = (state.downloads && state.downloads.jobs) || [];
  const groups = new Map<string, { id: string; jobs: any[] }>();
  for (const job of jobs) {
    const key = job.bundle ? `bundle:${job.bundle}` : `job:${job.id}`;
    if (!groups.has(key)) groups.set(key, { id: key, jobs: [] });
    groups.get(key)!.jobs.push(job);
  }
  return [...groups.values()].map((group) => {
    const modelJob = group.jobs.find((job: any) => job.role === "model")
      || group.jobs.find((job: any) => downloadIsModel(job));
    if (modelJob) {
      const item = catalogEntryForJob(modelJob);
      return { ...group, kind: "model", label: item ? item.label : modelJob.filename };
    }
    const first = group.jobs[0];
    const item = catalogEntryForJob(first);
    return { ...group, kind: "component", label: item ? item.label : first.filename };
  });
}

export async function startDownload(): Promise<void> {
  const info = state.downloads;
  let item: any = null;
  let entries: any[] = [];
  let chosenTableKey = "";
  if (state.dlForm.catalogKey && state.dlForm.catalogKey !== "custom") {
    item = info && (info.catalog || []).find((e: any) => catalogKey(e) === state.dlForm.catalogKey);
    if (!item) return;
    const slots = catalogRequirementSlots(item);
    entries = [item, ...slots.map((slot: any) => slot.selected)];
    const tableDeps = slots.filter((slot: any) => slot.selected.kind === "table");
    if (tableDeps.length === 1) chosenTableKey = catalogItemKey(tableDeps[0].selected);
  } else {
    const repo = state.dlForm.customRepo.trim();
    const filename = state.dlForm.customFile.trim();
    if (!repo || !filename) { toast("填写仓库 owner/name 与文件名", "err"); return; }
    entries = [{ repo, filename }];
  }
  const bundle = newBundleId();
  try {
    const skipped: string[] = [];
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      if (i > 0) {
        const status = downloadArtifactStatus(entry, state.dlForm.destRoot);
        if (["present", "running", "queued", "paused"].includes(status.state)) {
          skipped.push(entry.filename);
          continue;  // already on disk, or shared with another task that is still active
        }
      }
      await requestDownload(entry, {
        bundle,
        role: i === 0 ? "model" : "dependency",
        tableKey: i === 0 ? chosenTableKey : "",
      });
    }
    const label = entries[0].label || entries[0].filename;
    toast(entries.length > 1
      ? `已开始下载 ${label}（含 ${entries.length - 1} 个必需数据文件`
        + (skipped.length ? `，其中 ${skipped.length} 个已存在或已有任务，未重复创建` : "") + "）"
      : `开始下载 ${entries[0].filename}`, "ok");
    await refreshDownloads(true);
  } catch (error: any) {
    toast(error.message, "err");
    await refreshDownloads(true);
  }
}

export async function startKitDownload(): Promise<void> {
  const entry = catalogKitSelected();
  if (!entry) { toast("先选择要单独下载的配套组件", "err"); return; }
  try {
    await requestDownload(entry, { bundle: newBundleId(), role: "dependency" });
    toast(`开始下载 ${entry.filename}`, "ok");
    await refreshDownloads(true);
  } catch (error: any) {
    toast(error.message, "err");
    await refreshDownloads(true);
  }
}

export async function downloadAction(act: string, id: string): Promise<void> {
  try {
    if (act === "pause") {
      await api(`/api/downloads/${id}/pause`, { method: "POST" });
      toast("已暂停，可随时继续（断点保留）");
    } else if (act === "resume") {
      await api(`/api/downloads/${id}/resume`, { method: "POST" });
      toast("继续下载，从断点续传", "ok");
    } else if (act === "cancel") {
      await api(`/api/downloads/${id}/cancel`, { method: "POST" });
    } else if (act === "clear") {
      await api(`/api/downloads/${id}/clear`, { method: "POST" });
    } else if (act === "use") {
      const job = (state.downloads.jobs || []).find((entry: any) => entry.id === id);
      if (job) {
        const info = state.downloads;
        const item = catalogEntryForJob(job);
        if (item && !catalogIsModel(item)) {
          toast("这是配套组件，不能设为当前模型", "err");
          return;
        }
        let deps = item ? catalogRequires(item) : [];
        if (job.table_key) {
          const chosen = ((info && info.catalog) || []).find(
            (entry: any) => catalogItemKey(entry) === job.table_key);
          if (chosen && chosen.kind === "table") {
            deps = [chosen, ...deps.filter((dep: any) => dep.kind !== "table")];
          }
        }
        const root = downloadRootForDest(job.dest);
        const depRows = deps.map((dep: any) => ({
          dep, status: downloadArtifactStatus(dep, root),
        }));
        const unavailable = depRows.filter((row: any) => row.status.state !== "present");
        if (unavailable.length) {
          const active = unavailable.some((row: any) =>
            row.status.job && ["running", "queued", "paused"].includes(row.status.job.state));
          toast(`${active ? "必需数据尚未下载完成" : "缺少必需数据"}`
            + `（${unavailable.map((row: any) => row.dep.filename).join("、")}），完成后才能设为当前模型`, "err");
          return;
        }
        if (item && item.preset && state.profiles.some((p: any) => p.name === item.preset)) {
          await loadProfile(item.preset);
          toast(`已应用预设「${item.preset}」`, "ok");
        }
        state.values.artifact = job.dest;
        for (const row of depRows) {
          const path = downloadArtifactPath(row.dep, root);
          if (row.dep.kind === "table") state.values.ngram_table = path;
          else if (row.dep.kind === "drafter" && "draft_model" in state.values) state.values.draft_model = path;
          else if (row.dep.kind === "adapter" && "loop_adapter" in state.values) state.values.loop_adapter = path;
        }
        await refreshArtifactInfo();
        schedulePreview();
        scheduleEstimate();
        switchTab("config");
        toast(`已把 ${job.filename} 设为当前模型`);
      }
      return;
    }
    await refreshDownloads(true);
  } catch (error: any) {
    toast(error.message, "err");
  }
}

/* ---------------------------------------------------------------- chat */

let chatTimer: ReturnType<typeof setInterval> | null = null;
let chatImageSeq = 0;

export async function loadChatCapabilities(): Promise<void> {
  try {
    state.chat.capabilities = await api("/api/chat/capabilities");
  } catch (error: any) {
    state.chat.capabilities = {
      ...state.chat.capabilities,
      ok: false,
      serve_ready: false,
      vision: false,
      reason: "检测图片输入能力失败：" + error.message,
    };
  }
}

export function addChatImages(files: File[]): void {
  const capability = state.chat.capabilities || {};
  if (state.chat.sending) return;
  if (!capability.vision) {
    toast(capability.reason || "当前模型不支持图片输入", "err");
    return;
  }
  const allowed: string[] = Array.isArray(capability.image_types) && capability.image_types.length
    ? capability.image_types
    : ["image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"];
  const maxImages = Number(capability.max_images) || 4;
  const maxBytes = Number(capability.max_image_bytes) || 8 * 1024 * 1024;
  const maxTotal = Number(capability.max_total_bytes) || 16 * 1024 * 1024;
  const next = [...(state.chat.images || [])];
  let total = next.reduce((sum, image: any) => sum + Number(image.size || 0), 0);
  for (const file of files) {
    if (next.length >= maxImages) {
      toast(`每条消息最多添加 ${maxImages} 张图片`, "err");
      break;
    }
    if (!allowed.includes(file.type)) {
      toast(`${file.name}：仅支持 PNG、JPEG、WebP、GIF、BMP 图片`, "err");
      continue;
    }
    if (!file.size) {
      toast(`${file.name} 是空文件`, "err");
      continue;
    }
    if (file.size > maxBytes) {
      toast(`${file.name} 超过 ${(maxBytes / (1024 * 1024)).toFixed(0)} MiB`, "err");
      continue;
    }
    if (total + file.size > maxTotal) {
      toast(`单条消息的图片合计不能超过 ${(maxTotal / (1024 * 1024)).toFixed(0)} MiB`, "err");
      continue;
    }
    next.push({
      id: `local-${++chatImageSeq}`,
      file,
      preview: URL.createObjectURL(file),
      name: file.name || "image",
      mime: file.type,
      size: file.size,
    });
    total += file.size;
  }
  state.chat.images = next;
}

export function removeChatImage(id: string): void {
  const images = state.chat.images || [];
  const index = images.findIndex((image: any) => image.id === id);
  if (index < 0) return;
  const [removed] = images.splice(index, 1);
  if (removed && removed.preview) URL.revokeObjectURL(removed.preview);
}

export function clearChatImages(): void {
  for (const image of state.chat.images || []) {
    if (image && image.preview) URL.revokeObjectURL(image.preview);
  }
  state.chat.images = [];
}

function readFileAsDataURL(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("读取图片失败"));
    reader.readAsDataURL(file);
  });
}

export async function loadChatHistory(): Promise<void> {
  try {
    const result = await api("/api/chat/history");
    state.chat.messages = result.messages || [];
    state.chat.loaded = true;
    state.chat.error = "";
  } catch (error: any) {
    state.chat.error = error.message;
  }
}

export async function sendChat(): Promise<void> {
  const text = String(state.chat.draft || "").trim();
  const pendingImages = [...(state.chat.images || [])];
  if ((!text && !pendingImages.length) || state.chat.sending) return;
  const vision = Boolean(state.chat.capabilities && state.chat.capabilities.vision);
  if (pendingImages.length && !vision) {
    toast(state.chat.capabilities?.reason || "当前模型不支持图片输入", "err");
    return;
  }
  state.chat.sending = true;
  state.chat.error = "";
  state.chat.status = pendingImages.length ? "读取图片…" : "思考中…";
  let imagesPayload: { name: string; data_url: string }[] = [];
  if (pendingImages.length) {
    try {
      imagesPayload = await Promise.all(pendingImages.map(async (image: any) => ({
        name: image.name || "image",
        data_url: await readFileAsDataURL(image.file),
      })));
    } catch (error: any) {
      state.chat.sending = false;
      state.chat.status = "";
      state.chat.error = error.message;
      toast("读取图片失败：" + error.message, "err");
      return;
    }
  }
  state.chat.startedAt = Date.now();
  state.chat.elapsed = 0;
  if (chatTimer) clearInterval(chatTimer);
  chatTimer = setInterval(() => {
    state.chat.elapsed = Math.floor((Date.now() - state.chat.startedAt) / 1000);
  }, 500);
  state.chat.status = "思考中…";
  // Show the user's message right away, plus a live assistant bubble that the SSE events fill in.
  const optimisticImages = pendingImages.map((image: any) => ({
    id: image.id,
    url: image.preview,
    name: image.name,
    mime: image.mime,
    size: image.size,
  }));
  const userMsg: any = reactive({
    role: "user",
    content: text,
    pending: true,
    ...(optimisticImages.length ? { images: optimisticImages } : {}),
  });
  state.chat.messages.push(userMsg);
  // reactive proxies, so every SSE delta re-renders the live bubble.
  const live: any = reactive({ role: "assistant", content: "", reasoning: "", steps: [], streaming: true });
  state.chat.messages.push(live);
  state.chat.draft = "";
  state.chat.images = [];
  let succeeded = false;
  try {
    const response = await fetch("/api/chat/send", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        content: text,
        ...(imagesPayload.length ? { images: imagesPayload } : {}),
        tools: state.chat.tools,
        max_tokens: Number(state.chat.maxTokens) || 8192,
        temperature: Number(state.chat.temperature),
      }),
    });
    if (!response.ok) {
      let detail: any = null;
      try { detail = await response.json(); } catch { /* not JSON */ }
      const message = detail && detail.detail && detail.detail.errors
        ? detail.detail.errors.join("\n")
        : `请求失败（HTTP ${response.status}）`;
      throw new Error(message);
    }
    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finished = false;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        for (const line of block.split("\n")) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const raw = trimmed.slice(5).trim();
          if (!raw) continue;
          let event: any;
          try { event = JSON.parse(raw); } catch { continue; }
          if (userMsg.pending) userMsg.pending = false;
          if (event.type === "reasoning") {
            live.reasoning += String(event.delta || "");
            if (state.chat.status !== "思考中…") state.chat.status = "思考中…";
          } else if (event.type === "content") {
            live.content += String(event.delta || "");
            state.chat.status = "生成中…";
          } else if (event.type === "round") {
            state.chat.status = event.round > 1 ? `第 ${event.round} 轮…` : "思考中…";
          } else if (event.type === "tool_call") {
            live.steps.push(reactive({
              tool: event.tool, args: event.args || {}, result_preview: "", ms: 0, running: true,
            }));
            state.chat.status = `调用工具 ${event.tool}…`;
          } else if (event.type === "tool_result") {
            const step = [...live.steps].reverse().find((s: any) => s.running && s.tool === event.tool);
            if (step) {
              step.result_preview = String(event.result_preview || "");
              step.ms = event.ms || 0;
              step.running = false;
            }
            state.chat.status = "生成中…";
          } else if (event.type === "done") {
            state.chat.messages = event.messages || [];
            state.chat.status = "";
            finished = true;
          } else if (event.type === "error") {
            throw new Error(String(event.error || "对话失败"));
          }
        }
      }
    }
    if (!finished) throw new Error("连接提前结束");
    succeeded = true;
  } catch (error: any) {
    state.chat.messages = state.chat.messages.filter((m: any) => m !== live && m !== userMsg);
    state.chat.draft = text;
    state.chat.images = pendingImages;
    state.chat.status = "失败";
    state.chat.error = error.message;
    toast("对话失败：" + error.message, "err");
  } finally {
    if (chatTimer) { clearInterval(chatTimer); chatTimer = null; }
    state.chat.sending = false;
    if (succeeded) {
      for (const image of pendingImages) {
        if (image && image.preview) URL.revokeObjectURL(image.preview);
      }
    }
  }
}

export async function clearChat(): Promise<void> {
  if (!window.confirm("清空对话历史？此操作不可撤销。")) return;
  try {
    const result = await api("/api/chat/clear", { method: "POST" });
    state.chat.messages = result.messages || [];
    clearChatImages();
    state.chat.error = "";
    toast("对话已清空", "ok");
  } catch (error: any) {
    toast("清空失败：" + error.message, "err");
  }
}

/* -------------------------------------------------------------- overview */

export function monitorTotals(): any {
  return (state.monitor && state.monitor.totals) || {};
}

export function monitorWindow(): number {
  return Number(state.monitor && state.monitor.window_seconds) || 2;
}

/* ----------------------------------------------------------- history charts */

export const CHART_SAMPLES = 120; // 2 s per sample → 4 minutes

function pushChart(name: keyof typeof state.charts, value: number | null): void {
  const series = state.charts[name] as (number | null)[];
  series.push(value);
  if (series.length > CHART_SAMPLES) series.splice(0, series.length - CHART_SAMPLES);
}

export function sampleCharts(): void {
  const monitor = state.monitor;
  const totals = (monitor && monitor.totals) || {};
  const kv = (monitor && monitor.kv) || {};
  const prefillSeconds = Number(totals.prefill_seconds) || 0;
  const decodeSeconds = Number(totals.decode_seconds) || 0;
  pushChart("prefill", monitor && prefillSeconds > 0
    ? (Number(totals.prefill_tokens) || 0) / prefillSeconds : null);
  pushChart("decode", monitor && decodeSeconds > 0
    ? (Number(totals.decode_tokens) || 0) / decodeSeconds : null);
  const drafted = Number(totals.drafted) || 0;
  pushChart("accept", monitor && drafted > 0
    ? (Number(totals.accepted) || 0) / drafted * 100 : null);
  const pages = Number(kv.pages) || 0;
  pushChart("kv", monitor && pages > 0
    ? (Number(kv.occupied_pages) || 0) / pages * 100 : null);
  const gpu = state.status && state.status.gpu;
  const total = gpu && gpu.ok ? Number(gpu.total_mib) || 0 : 0;
  pushChart("gpu", total > 0 ? (Number(gpu.used_mib) || 0) / total * 100 : null);
}
