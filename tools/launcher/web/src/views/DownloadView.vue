<script setup lang="ts">
import { computed, watch } from "vue";
import SelectField from "../components/SelectField.vue";
import {
  state, catalogGroups, catalogKitGroups, catalogSelected, catalogKitSelected, catalogKey,
  catalogItemKey, catalogRequires, catalogSizeLabel, catalogKitLabel, catalogGroupFor,
  startDownload, startKitDownload, downloadAction, downloadIsModel, currentEndpoint,
  downloadConnections, refreshDownloads,
} from "../store";
import { fmtDuration, fmtGiB } from "../api";

const info = computed(() => state.downloads);
const groups = computed(() => catalogGroups());
const kitGroups = computed(() => catalogKitGroups());
const selected = computed(() => catalogSelected());
const kitSelected = computed(() => catalogKitSelected());
const custom = computed(() => state.dlForm.catalogKey === "custom");
const notes = computed(() => {
  const item = selected.value;
  if (!item) return "填写 Hugging Face 仓库 owner/name 与仓库内的文件名";
  const deps = catalogRequires(item);
  const extra = deps.length ? " · 必需的配套表/组件会随模型一起下载，已完整存在的文件不会重复传输" : "";
  return (item.preset ? `${item.note} · 对应预设：${item.preset}` : (item.note || "")) + extra;
});
const proxyHint = "代理留空时直连；如果启动器进程本身带着 HTTPS_PROXY 环境变量，会自动沿用。";
const CONNECTION_NOTE = computed(() => {
  const d = info.value || {};
  return `每个文件同时用 N 路 HTTP Range 连接（1–${d.max_connections || 32}，默认 8；任务最多同时 ${d.job_concurrency || 2} 个）。改动只影响新任务，进行中的任务用开始时的值。`;
});

const catalogOptions = computed(() => [
  ...groups.value.flatMap((g) => g.items.map((item: any) => ({
    value: catalogKey(item),
    label: `${item.label}（${catalogSizeLabel(item)}）`,
    group: g.group,
  }))),
  { value: "custom", label: "自定义仓库 / 文件…" },
]);

const kitOptions = computed(() => [
  ...kitGroups.value.flatMap((g) => g.items.map((item: any) => ({
    value: catalogItemKey(item),
    label: `${item.label}（${item.size_gb} GB）`,
    group: g.group,
  }))),
]);

const rootOptions = computed(() => {
  const roots = (info.value && info.value.roots) || [];
  return roots.length
    ? roots.map((path: string) => ({ value: path, label: path }))
    : [{ value: "", label: "（先在上方配置模型目录）" }];
});

const endpointOptions = computed(() => [
  ...(((info.value && info.value.mirrors) || []).map((mirror: any) => ({
    value: mirror.value, label: mirror.label,
  }))),
  { value: "custom", label: "自定义镜像…" },
]);

function onCatalogPick(value: string): void {
  state.dlForm.catalogKey = value;
  state.dlForm.kitKey = "";
}

function onKitPick(value: string): void {
  state.dlForm.kitKey = value;
  if (value) state.dlForm.catalogKey = "";
}

function onEndpointPick(value: string): void {
  state.dlForm.endpoint = value;
}

const JOB_LABELS: Record<string, [string, string]> = {
  queued: ["排队中", "idle"],
  running: ["下载中", "starting"],
  paused: ["已暂停", "paused"],
  done: ["已完成", "ready"],
  failed: ["失败", "crashed"],
  cancelled: ["已取消", "idle"],
};

function jobLabel(stateName: string): [string, string] {
  return JOB_LABELS[stateName] || [stateName, "idle"];
}

function jobPercent(job: any): number | null {
  return job.percent === null || job.percent === undefined ? null : Number(job.percent);
}

function jobSize(job: any): string {
  return job.total ? `${fmtGiB(job.done)} / ${fmtGiB(job.total)}` : fmtGiB(job.done);
}

function jobSpeed(job: any): string {
  if (job.state !== "running" || !(job.speed_bps > 0)) return "";
  return `${fmtGiB(job.speed_bps)}/s · 剩余 ${fmtDuration(job.eta_s)}`;
}

watch(() => state.tab, (tab) => {
  if (tab === "download") refreshDownloads(true);
});
</script>

<template>
  <article class="card">
    <div class="card-head">
      <h3>下载模型</h3>
      <span class="grow"></span>
      <input
        class="input"
        type="search"
        v-model="state.dlQuery"
        placeholder="搜索模型 / 仓库 / 文件…"
        aria-label="搜索模型"
        style="max-width: 320px"
      />
    </div>
    <div class="dl-form">
      <div class="row">
        <label class="inline">模型</label>
        <SelectField
          class="dl-catalog"
          :model-value="state.dlForm.catalogKey"
          :options="catalogOptions"
          :allow-empty="true"
          empty-label="（选择要下载的模型…）"
          :searchable="true"
          filter-placeholder="搜索模型 / 仓库 / 文件…"
          @update:model-value="onCatalogPick"
        />
      </div>

      <div v-if="selected" class="dl-detail">
        <div class="label">{{ selected.label }}</div>
        <div class="sub mono">{{ selected.repo }} / {{ selected.filename }}</div>
        <div class="sub">{{ catalogSizeLabel(selected) }} · 模型族：{{ catalogGroupFor(selected) }}</div>
        <template v-if="catalogRequires(selected).length">
          <div class="sub" style="margin-top: 6px"><strong>必需配套（随模型一起下载）：</strong></div>
          <div v-for="dep in catalogRequires(selected)" :key="catalogItemKey(dep)" class="sub mono">
            + {{ dep.label }}（{{ dep.size_gb }} GB） · {{ dep.repo }} / {{ dep.filename }}
          </div>
        </template>
        <div class="sub" style="margin-top: 4px">{{ selected.note }}</div>
        <div v-if="selected.preset" class="sub">对应预设：{{ selected.preset }}</div>
      </div>

      <div v-if="custom" class="row">
        <label class="inline">仓库 <input class="input mono" v-model="state.dlForm.customRepo" placeholder="owner/name" /></label>
        <label class="inline">文件 <input class="input mono" v-model="state.dlForm.customFile" placeholder="model.ninfer" /></label>
      </div>

      <details class="advanced-box" :open="Boolean(state.dlForm.kitKey)">
        <summary>单独下载配套组件（n-gram / Engram 表、drafter、适配器）</summary>
        <div class="row" style="margin-top: 8px">
          <label class="inline">组件</label>
          <SelectField
            class="dl-catalog"
            :model-value="state.dlForm.kitKey"
            :options="kitOptions"
            :allow-empty="true"
            empty-label="（选择要单独下载的组件…）"
            :searchable="true"
            filter-placeholder="搜索组件 / 仓库 / 文件…"
            @update:model-value="onKitPick"
          />
          <button class="btn" :disabled="!kitSelected" @click="startKitDownload">下载组件</button>
        </div>
        <div v-if="kitSelected" class="dl-detail">
          <div class="label">{{ kitSelected.label }}</div>
          <div class="sub mono">{{ kitSelected.repo }} / {{ kitSelected.filename }}</div>
          <div class="sub">{{ kitSelected.size_gb }} GB · 类型：{{ catalogKitLabel(kitSelected) }}</div>
          <div class="sub" style="margin-top: 4px">{{ kitSelected.note }}</div>
        </div>
      </details>

      <div class="dl-grid">
        <div class="dl-field">
          <span class="dl-label">保存到</span>
          <SelectField
            :model-value="state.dlForm.destRoot"
            :options="rootOptions"
            :searchable="false"
            @update:model-value="(v: string) => (state.dlForm.destRoot = v)"
          />
        </div>
        <div class="dl-field">
          <span class="dl-label">镜像</span>
          <SelectField
            :model-value="state.dlForm.endpoint"
            :options="endpointOptions"
            :searchable="false"
            @update:model-value="onEndpointPick"
          />
          <input v-if="state.dlForm.endpoint === 'custom'" class="input mono" v-model="state.dlForm.endpointCustom" placeholder="https://your-mirror.example" />
        </div>
      </div>

      <div class="row">
        <label class="inline">
          <input type="checkbox" v-model="state.dlForm.proxyEnabled" />
          使用代理
        </label>
        <input
          class="input mono"
          v-model="state.dlForm.proxy"
          :disabled="!state.dlForm.proxyEnabled"
          placeholder="http://127.0.0.1:7897（留空=直连）"
          style="max-width: 320px"
        />
        <label class="inline">下载线程
          <input class="input num" type="number" min="1" :max="(info && info.max_connections) || 32" step="1" v-model.number="state.dlForm.connections" style="width: 5.5em" @change="state.dlForm.connections = downloadConnections()" />
        </label>
        <button class="btn btn-primary" :disabled="!selected && !custom" @click="startDownload">开始下载</button>
      </div>
      <div class="muted small">{{ CONNECTION_NOTE }}</div>
      <div class="muted small">{{ notes }}</div>
      <div class="muted small">{{ proxyHint }}</div>
    </div>
  </article>

  <article class="card">
    <h3>下载任务</h3>
    <div v-if="!(info && info.jobs && info.jobs.length)" class="muted">暂无任务</div>
    <div v-for="job in (info && info.jobs) || []" :key="job.id" class="dl-job">
      <div class="dl-job-head">
        <span class="mono">{{ job.repo }}/{{ job.filename }}</span>
        <span class="pill" :class="'pill-' + jobLabel(job.state)[1]">{{ jobLabel(job.state)[0] }}</span>
        <span class="grow"></span>
        <template v-if="job.state === 'running' || job.state === 'queued'">
          <button class="btn btn-mini" @click="downloadAction('pause', job.id)">暂停</button>
          <button class="btn btn-mini" @click="downloadAction('cancel', job.id)">取消</button>
        </template>
        <template v-else-if="job.state === 'paused'">
          <button class="btn btn-mini btn-primary" @click="downloadAction('resume', job.id)">继续</button>
          <button class="btn btn-mini" @click="downloadAction('cancel', job.id)">取消</button>
        </template>
        <template v-else-if="job.state === 'done'">
          <button v-if="downloadIsModel(job)" class="btn btn-mini btn-primary" @click="downloadAction('use', job.id)">设为当前模型</button>
          <button class="btn btn-mini" @click="downloadAction('clear', job.id)">清除</button>
        </template>
        <template v-else>
          <button class="btn btn-mini" @click="downloadAction('resume', job.id)">继续续传</button>
          <button class="btn btn-mini" @click="downloadAction('clear', job.id)">清除</button>
        </template>
      </div>
      <div class="bar">
        <div class="bar-fill" :style="{ width: (jobPercent(job) === null ? 0 : jobPercent(job)) + '%' }"></div>
      </div>
      <div class="sub mono">
        {{ jobSize(job) }}<template v-if="jobSpeed(job)"> · {{ jobSpeed(job) }}</template><template v-if="jobPercent(job) !== null"> · {{ jobPercent(job)!.toFixed(1) }}%</template><template v-if="job.state === 'paused'"> · 已暂停，点「继续」从断点续传</template>
      </div>
      <div class="sub mono">{{ job.dest }}</div>
      <div v-if="job.parts && job.parts.length" class="sub mono">拆分产物：入口 + {{ job.parts.length }} 个续卷（{{ job.parts.join("、") }}）</div>
      <div v-if="job.proxy" class="sub mono">代理 {{ job.proxy }}</div>
      <div v-if="job.error" class="sub" style="color: var(--red)">{{ job.error }}</div>
    </div>
  </article>
</template>
