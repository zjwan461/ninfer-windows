<script setup lang="ts">
import { computed, ref } from "vue";
import FieldRow from "../components/FieldRow.vue";
import SelectField from "../components/SelectField.vue";
import {
  state, groupedProfiles, loadProfile, saveProfile, deleteProfile, exportBat, restorePresets,
  toggleProfileScope, addCustomArg, removeCustomArg, onCustomArgInput,
  startServe, stopServe, running,
} from "../store";

const advancedOpen = ref<Record<string, boolean>>({});
const form = computed(() => state.schema && state.fields.length);
const groups = computed(() => {
  const out: { id: string; title: string; base: any[]; advanced: any[] }[] = [];
  for (const group of state.groups || []) {
    const fields = state.fields.filter((f: any) => f.group === group.id);
    if (!fields.length) continue;
    out.push({
      id: group.id,
      title: group.title,
      base: fields.filter((f: any) => !f.advanced),
      advanced: fields.filter((f: any) => f.advanced),
    });
  }
  return out;
});

const options = computed(() => groupedProfiles(state.profileName || ""));
const profileOptions = computed(() => options.value.flatMap((g) =>
  g.items.map((p: any) => ({ value: p.name, label: p.name, group: g.group }))));
const preview = computed(() => state.preview);
const dirty = computed(() => {
  const status = state.status;
  if (!(status && status.argv && status.argv.length)) return false;
  if (!preview.value) return false;
  return JSON.stringify(status.argv) !== JSON.stringify(preview.value.argv);
});

function onProfilePick(name: string): void {
  state.profileName = name || null;
  loadProfile(name);
}

async function saveAs(): Promise<void> {
  const suggestion = state.profileName || "我的配置";
  const name = window.prompt("档案名（同名覆盖）", suggestion);
  if (!name || !name.trim()) return;
  await saveProfile(name.trim());
}

async function removeCurrent(): Promise<void> {
  if (!state.profileName) return;
  await deleteProfile(state.profileName);
}
</script>

<template>
  <article class="card">
    <div class="profile-bar">
      <span class="muted small">档案</span>
      <SelectField
        class="profile-select"
        :model-value="state.profileName || ''"
        :options="profileOptions"
        :allow-empty="true"
        empty-label="（未命名配置）"
        :searchable="true"
        filter-placeholder="筛选模型族 / 档案名…"
        @update:model-value="onProfilePick"
      />
      <button class="btn btn-mini" :disabled="!(state.arch || state.vramGb != null || state.ramGb != null)" :title="`内置预设按本机硬件（架构 / 显存 / 内存）过滤，自己保存的档案始终显示`" @click="toggleProfileScope">{{ state.showAllProfiles ? "只看本机" : "显示全部" }}</button>
      <button class="btn btn-mini" @click="loadProfile()">载入</button>
      <button class="btn btn-mini" @click="saveAs">另存为…</button>
      <button class="btn btn-mini" :disabled="!state.profileName" @click="removeCurrent">删除</button>
      <button class="btn btn-mini" :disabled="!state.profileName" @click="exportBat">导出 .bat</button>
      <button class="btn btn-mini" @click="restorePresets">恢复内置预设</button>
    </div>
    <div class="sub" :class="{ warn: state.profileStatusWarn }">{{ state.profileStatus }}</div>
    <div class="sub muted" style="margin-top: 4px">
      档案名里的“≥N GB”是该配置实测/标注的显卡档位，不是模型文件大小；把 input embedding 放主机（--embedding-residency host）或把 MoE 专家放主机/磁盘后，显存占用会低于下载体积。实际显存与内存看顶栏“预检”。
    </div>
  </article>

  <template v-if="form">
    <template v-for="g in groups" :key="g.id">
      <article class="card">
        <div class="group-title">{{ g.title }}</div>
        <FieldRow v-for="f in g.base" :key="f.key" :field="f" />
        <details v-if="g.advanced.length" class="advanced-box" :open="advancedOpen[g.id]" @toggle="advancedOpen[g.id] = ($event.target as HTMLDetailsElement).open">
          <summary>高级选项（{{ g.advanced.length }}）</summary>
          <FieldRow v-for="f in g.advanced" :key="f.key" :field="f" />
        </details>
      </article>
    </template>
  </template>

  <article class="card">
    <div class="card-head">
      <h3>自定义参数</h3>
      <span class="grow"></span>
      <button class="btn btn-mini" @click="addCustomArg">+ 新增参数</button>
    </div>
    <div class="muted small" style="margin-bottom: 10px">
      按 <span class="mono">--flag [value]</span> 原样追加到命令行末尾（排在表单参数之后、额外参数之前）。
      未知的 flag 会让 serve 启动时报错，删掉即可。用于 UI 还没收录的新开关。
    </div>
    <div v-if="!(state.values.custom_args || []).length" class="muted small">还没有自定义参数</div>
    <div v-for="(row, index) in state.values.custom_args || []" :key="index" class="custom-row">
      <input class="input mono" v-model="row.flag" placeholder="--flag" @input="onCustomArgInput" />
      <input class="input mono" v-model="row.value" placeholder="值（开关类可留空）" @input="onCustomArgInput" />
      <button class="btn btn-mini" @click="removeCustomArg(index)">删除</button>
    </div>
  </article>

  <article class="card">
    <h3>校验</h3>
    <div class="validation">
      <template v-if="preview">
        <div v-for="(e, i) in preview.errors" :key="'e' + i" class="err">{{ e }}</div>
        <div v-for="(w, i) in preview.warnings" :key="'w' + i" class="warn">{{ w }}</div>
        <div v-if="!preview.errors.length && !preview.warnings.length" class="ok">参数校验通过</div>
      </template>
      <div v-else class="muted">—</div>
    </div>
    <details class="advanced-box" open>
      <summary>命令行预览</summary>
      <pre class="code">{{ (preview && preview.display) || "—" }}</pre>
    </details>
    <div class="form-actions" style="margin-top: 12px">
      <button class="btn btn-primary" :disabled="running() || (state.status && state.status.state === 'external') || state.busy" @click="startServe">启动 serve</button>
      <button class="btn" :disabled="!running() || state.busy" @click="stopServe">停止 serve</button>
      <span class="muted small">{{ dirty ? "配置与正在运行的实例不同，重启后生效" : "" }}</span>
    </div>
  </article>

  <datalist id="models-list">
    <option v-for="m in state.models" :key="m.path" :value="m.path">
      {{ m.name }} · {{ (m.size / 1024 ** 3).toFixed(1) }} GiB{{ m.parts ? ` · 入口 + ${m.parts} 个续卷` : "" }}
    </option>
  </datalist>
  <datalist id="auto-list">
    <option value="auto"></option>
  </datalist>
</template>
