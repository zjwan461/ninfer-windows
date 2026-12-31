<script setup lang="ts">
import { computed, onMounted } from "vue";
import {
  state, init, switchTab, TABS, statusLabel, statusDetail, estimateText, estimateOk,
  estimateTitle, autoTunePlan, startServe, stopServe,
  killExternal, running, toast,
} from "./store";
import OverviewView from "./views/OverviewView.vue";
import ConfigView from "./views/ConfigView.vue";
import DownloadView from "./views/DownloadView.vue";
import LogsView from "./views/LogsView.vue";
import ChatView from "./views/ChatView.vue";

const ICONS: Record<string, string> = {
  overview: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
  config: "M4 7h16M4 12h16M4 17h16M9 5a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM14 10a2 2 0 1 0 0 4 2 2 0 0 0 0-4zM7 15a2 2 0 1 0 0 4 2 2 0 0 0 0-4z",
  download: "M12 4v10M8 10l4 4 4-4M5 19h14",
  logs: "M5 5h14v14H5zM8 9h8M8 12h8M8 15h5",
  chat: "M4 5h16v11H9l-5 4z",
};

const title = computed(() => TABS.find((t) => t.id === state.tab)?.title || "");
const pill = computed(() => statusLabel());
const detail = computed(() => statusDetail());
const build = computed(() => state.schema && state.schema.build);
const showPreflight = computed(() => Boolean(state.values.artifact && state.estimate));
const preflightClass = computed(() => {
  const r = state.estimate;
  if (!r) return "preflight";
  if (!r.artifact_ok) return "preflight warn";
  if (r.ok === false) return "preflight bad";
  if (r.free_mib === null || r.free_mib === undefined) return "preflight";
  return r.ok ? "preflight ok" : "preflight";
});
const externalPid = computed(() => state.status && state.status.state === "external" && state.status.external_pid);

async function copyCommand(): Promise<void> {
  const argv = (state.status && state.status.argv) || [];
  try {
    await navigator.clipboard.writeText(argv.join(" "));
    toast("命令行已复制", "ok");
  } catch {
    toast("复制失败", "err");
  }
}

async function runAutoTune(): Promise<void> {
  await autoTunePlan();
}

onMounted(() => { init(); });
</script>

<template>
  <div class="app">
    <aside class="sidebar">
      <div class="brand">
        <span class="logo">N</span>
        <span class="brand-text">
          <span class="name">NInfer</span>
          <span class="sub">Launcher <span class="ver" v-if="build">引擎 {{ build }}</span></span>
        </span>
      </div>

      <nav class="nav">
        <button
          v-for="tab in TABS"
          :key="tab.id"
          class="nav-btn"
          :class="{ active: state.tab === tab.id }"
          @click="switchTab(tab.id)"
        >
          <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS[tab.id]" /></svg>
          <span>{{ tab.title }}</span>
        </button>
      </nav>

      <div class="sidebar-foot">
        <span class="pill" :class="'pill-' + pill[1]">{{ pill[0] }}</span>
        <span class="muted small truncate" :title="detail">{{ detail }}</span>
      </div>
    </aside>

    <div class="main">
      <header class="topbar">
        <h1 class="page-title">{{ title }}</h1>
        <div class="actions">
          <span
            v-if="showPreflight"
            :class="preflightClass"
            :title="estimateTitle()"
          >{{ estimateText() }}</span>
          <button
            class="btn"
            :disabled="!state.values.artifact || state.busy"
            title="按当前空闲显存与可用内存，自动选择专家/embedding/表驻留，并把最大上下文调到最大；只在你点击时执行，可随后手动修改"
            @click="runAutoTune"
          >自动最佳配置</button>
          <button
            class="btn btn-primary"
            :disabled="running() || (state.status && state.status.state === 'external') || state.busy"
            @click="startServe"
          >启动</button>
          <button class="btn" :disabled="!running() || state.busy" @click="stopServe">停止</button>
          <button v-if="externalPid" class="btn btn-danger" @click="killExternal">终止占用进程</button>
          <button v-if="state.tab === 'overview'" class="btn btn-ghost" title="复制当前命令行" @click="copyCommand">复制命令</button>
        </div>
      </header>

      <main class="page">
        <div class="page-inner">
          <OverviewView v-if="state.tab === 'overview'" />
          <ConfigView v-else-if="state.tab === 'config'" />
          <DownloadView v-else-if="state.tab === 'download'" />
          <LogsView v-else-if="state.tab === 'logs'" />
          <ChatView v-else-if="state.tab === 'chat'" />
        </div>
      </main>
    </div>

    <div class="toast-host">
      <div v-for="t in state.toasts" :key="t.id" class="toast" :class="t.kind">{{ t.message }}</div>
    </div>
  </div>
</template>
