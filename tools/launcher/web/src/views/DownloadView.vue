<script setup lang="ts">
import { computed, watch } from "vue";
import SelectField from "../components/SelectField.vue";
import {
  state, catalogGroups, catalogKitGroups, catalogSelected, catalogKitSelected, catalogKey,
  catalogItemKey, catalogRequires, catalogRequirementSlots, catalogKitLabel, catalogGroupFor, catalogGroupHint,
  catalogTableWhy, setCatalogTableChoice, downloadArtifactStatus, downloadJobGroups,
  downloadJobRoleLabel, downloadJobIsShared,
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
  const note = String(item.note || "").replace(/；需要配套表 [^；]+/g, "");
  return [note, item.preset ? `对应预设：${item.preset}` : ""].filter(Boolean).join(" · ");
});
const proxyHint = "代理留空时直连；如果启动器进程本身带着 HTTPS_PROXY 环境变量，会自动沿用。";
const CONNECTION_NOTE = computed(() => {
  const d = info.value || {};
  return `每个文件同时用 N 路 HTTP Range 连接（1–${d.max_connections || 32}，默认 8；任务最多同时 ${d.job_concurrency || 2} 个）。改动只影响新任务，进行中的任务用开始时的值。`;
});

const catalogOptions = computed(() => [
  ...groups.value.flatMap((g) => {
    const groupHint = catalogGroupHint(g.items);
    return g.items.map((item: any) => ({
      value: catalogKey(item),
      label: `${item.label}（${item.size_gb} GB）`,
      group: g.group,
      groupHint,
      tag: groupHint.startsWith("部分型号") && catalogRequires(item).length ? "需共享表" : "",
    }));
  }),
  { value: "custom", label: "自定义仓库 / 文件…" },
]);

const requirementSlots = computed(() => selected.value ? catalogRequirementSlots(selected.value) : []);
const requirementRows = computed(() => requirementSlots.value.map((slot: any) => ({
  base: slot.base,
  selected: slot.selected,
  alternatives: slot.alternatives.map((alt: any, index: number) => ({
    ...alt,
    compatible: slot.compatible[index],
    status: downloadArtifactStatus(alt, state.dlForm.destRoot),
  })),
  status: downloadArtifactStatus(slot.selected, state.dlForm.destRoot),
  why: slot.selected.kind === "table" ? catalogTableWhy(slot.selected) : "",
})));

function gb(value: any): string {
  return `${Number(value || 0).toFixed(2)} GB`;
}

const bill = computed(() => {
  const item = selected.value;
  if (!item) return null;
  const rows = requirementRows.value;
  const modelGb = Number(item.size_gb) || 0;
  const fullGb = modelGb + rows.reduce(
    (sum: number, row: any) => sum + Number(row.selected.size_gb || 0), 0);
  // Present files, active jobs and paused jobs already exist as separate resources: they are
  // shown in the package total but do not add new bytes to this click.
  const reused = ["present", "running", "queued", "paused"];
  const newDepGb = rows.reduce(
    (sum: number, row: any) => sum + (reused.includes(row.status.state) ? 0 : Number(row.selected.size_gb || 0)), 0);
  const newGb = modelGb + newDepGb;
  let headline = `本次下载模型 ${gb(modelGb)}`;
  if (rows.length) {
    if (rows.every((row: any) => row.status.state === "present")) {
      headline = `必需数据已存在，本次仅下载模型 ${gb(modelGb)}`;
    } else if (rows.every((row: any) => reused.includes(row.status.state))) {
      const active = rows.some((row: any) => ["running", "queued"].includes(row.status.state));
      headline = (active ? "必需表已有下载任务，本次仅需模型 " : "必需表任务已暂停，本次仅需模型 ")
        + gb(modelGb);
    } else if (rows.every((row: any) => ["missing", "partial", "failed", "cancelled"].includes(row.status.state))) {
      headline = `首次下载合计 ${gb(newGb)}`;
    } else {
      headline = `本次下载合计 ${gb(newGb)}`;
    }
  }
  const parts = [`模型 ${gb(modelGb)}`];
  if (newDepGb > 0) parts.push(`还需下载必需数据 ${gb(newDepGb)}`);
  const freeBytesMap = (info.value && info.value.free_bytes) || {};
  const rawFree = freeBytesMap[state.dlForm.destRoot];
  const freeBytes = rawFree === null || rawFree === undefined ? null : Number(rawFree);
  return {
    fullGb, newGb, newDepGb, headline,
    breakdown: parts.join(" + "),
    freeBytes,
    freeGb: freeBytes === null ? null : freeBytes / 1e9,
    enough: freeBytes === null ? null : freeBytes / 1e9 >= newGb,
  };
});

const STATUS_TEXT: Record<string, string> = {
  missing: "未下载", partial: "文件不完整", running: "下载中", queued: "排队中",
  paused: "已暂停", failed: "上次失败", cancelled: "已取消", present: "已存在",
};

function statusText(status: any): string {
  if (status && status.state === "running" && status.percent !== null && status.percent !== undefined) {
    return `下载中 ${Number(status.percent).toFixed(0)}%`;
  }
  return (status && STATUS_TEXT[status.state]) || "未下载";
}

function statusTone(status: any): string {
  if (!status) return "";
  if (status.state === "present") return "ok";
  if (status.state === "running" || status.state === "queued") return "active";
  if (status.state === "paused") return "warn";
  if (status.state === "failed") return "bad";
  return "";
}

function chooseTable(baseDep: any, tableKey: string): void {
  setCatalogTableChoice(baseDep, tableKey);
}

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

const jobGroups = computed(() => downloadJobGroups());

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

      <div v-if="selected && bill" class="dl-bom">
        <div class="dl-bom-head">
          <div class="dl-bom-title">
            <span class="label">{{ selected.label }}</span>
            <span class="dl-model-size">{{ selected.size_gb }} GB</span>
          </div>
          <div class="sub mono">{{ selected.repo }} / {{ selected.filename }}</div>
        </div>
        <div v-for="row in requirementRows" :key="catalogItemKey(row.base)" class="dl-require">
          <div class="dl-require-head">
            <div class="dl-require-name">
              <span class="dl-require-kind">{{ row.selected.kind === "table" ? "必需共享表" : catalogKitLabel(row.selected) }}</span>
              <span v-if="row.selected.format" class="dl-format-badge">{{ row.selected.format }}</span>
              <span class="dl-state" :class="statusTone(row.status)">{{ statusText(row.status) }}</span>
            </div>
            <span class="dl-require-size">{{ row.selected.size_gb }} GB</span>
          </div>
          <div class="sub">{{ row.selected.label }}</div>
          <div class="sub mono dl-require-file">{{ row.selected.filename }}</div>
          <div v-if="row.selected.kind === 'table'" class="dl-shared-note">
            此目录中的 {{ catalogGroupFor(selected) }} 模型共用这张表，只需下载一次。
          </div>
          <div v-if="row.why" class="dl-why">
            <span class="dl-why-icon">i</span><span>{{ row.why }}</span>
          </div>
          <details v-if="row.alternatives.length > 1" class="dl-table-options" :open="row.selected.key !== row.base.key">
            <summary>磁盘紧张？更换表格式（当前 {{ row.selected.format || "默认" }}）</summary>
            <div class="dl-table-option-list">
              <button
                v-for="alt in row.alternatives"
                :key="catalogItemKey(alt)"
                type="button"
                class="dl-table-option"
                :class="{ selected: alt.key === row.selected.key }"
                :disabled="!alt.compatible"
                @click="chooseTable(row.base, alt.key)"
              >
                <span class="dl-opt-head">
                  <span class="dl-opt-format">{{ alt.format || "默认" }}</span>
                  <span v-if="alt.status && alt.status.state === 'present'" class="dl-opt-present">已存在</span>
                </span>
                <span class="dl-opt-size">{{ alt.size_gb }} GB</span>
                <span class="dl-opt-note">{{ alt.variant_note || (alt.key === row.base.key ? "默认" : "") }}</span>
              </button>
            </div>
          </details>
        </div>
        <div class="dl-bom-total">
          <div class="dl-total-main">{{ bill.headline }}</div>
          <div class="sub">{{ bill.breakdown }}</div>
          <div v-if="bill.fullGb > bill.newGb" class="sub">本目录完整模型包共 {{ bill.fullGb.toFixed(2) }} GB</div>
          <div v-if="bill.freeGb !== null" class="dl-disk" :class="{ warn: bill.enough === false }">
            <span>保存目录可用 {{ bill.freeGb.toFixed(1) }} GB<template v-if="bill.enough === false">，可能不足（本次还需 {{ bill.newGb.toFixed(2) }} GB）</template><template v-else>，本次下载可用 ✓</template></span>
          </div>
        </div>
      </div>

      <div v-if="custom" class="row">
        <label class="inline">仓库 <input class="input mono" v-model="state.dlForm.customRepo" placeholder="owner/name" /></label>
        <label class="inline">文件 <input class="input mono" v-model="state.dlForm.customFile" placeholder="model.ninfer" /></label>
      </div>

      <details class="advanced-box" :open="Boolean(state.dlForm.kitKey)">
        <summary>单独下载共享表、drafter、适配器（已有模型时可单独补齐）</summary>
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
    <div v-if="!jobGroups.length" class="muted">暂无任务</div>
    <div v-for="group in jobGroups" :key="group.id" class="dl-bundle">
      <div class="dl-bundle-head">
        <span class="dl-bundle-title">{{ group.label }}</span>
        <span class="muted small">{{ group.kind === "model" ? "下载包" : "单独组件" }}</span>
        <span class="grow"></span>
        <span v-if="group.jobs.length > 1" class="muted small">{{ group.jobs.length }} 个文件</span>
      </div>
      <div v-for="job in group.jobs" :key="job.id" class="dl-job">
        <div class="dl-job-head">
          <span v-if="downloadJobRoleLabel(job)" class="dl-role">{{ downloadJobRoleLabel(job) }}</span>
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
        <div v-if="downloadJobIsShared(job)" class="sub dl-shared-job-note">
          共享表：同一保存目录中的相关模型复用；已有完整文件或进行中的任务时不会重复创建。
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
    </div>
  </article>
</template>
