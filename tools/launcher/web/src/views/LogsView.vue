<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { state, clearLogs } from "../store";
import { clock } from "../api";
import { useStickyScroll } from "../useStickyScroll";

const view = ref<HTMLElement | null>(null);
const pausedLength = ref<number | null>(null);

const filtered = computed(() => {
  const query = state.logFilter.trim().toLowerCase();
  if (!query) return state.logs;
  return state.logs.filter((item: any) => String(item.text).toLowerCase().includes(query));
});
const display = computed(() =>
  pausedLength.value === null ? filtered.value : filtered.value.slice(0, pausedLength.value));

watch(() => state.paused, (paused) => {
  pausedLength.value = paused ? filtered.value.length : null;
});
watch(() => state.logFilter, () => {
  if (state.paused) pausedLength.value = filtered.value.length;
});

const { follow, onScroll, resume, scrollToBottom } = useStickyScroll(view, () => display.value.length);

function download(): void {
  const text = state.logs.map((item: any) => `[${clock(item.ts)}] ${item.text}`).join("\r\n");
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `ninfer-serve-${new Date().toISOString().replace(/[:.]/g, "-")}.log`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}

void scrollToBottom;
</script>

<template>
  <article class="card">
    <div class="log-bar">
      <input class="input" type="search" v-model="state.logFilter" placeholder="过滤关键字…" />
      <label class="inline"><input type="checkbox" v-model="state.paused" /> 暂停</label>
      <button class="btn btn-mini" @click="clearLogs">清空</button>
      <button class="btn btn-mini" @click="download">下载</button>
      <span class="grow"></span>
      <button v-if="!follow" class="btn btn-mini btn-primary" @click="resume">回到底部 ↓</button>
      <span class="muted small">{{ display.length }} / {{ state.logs.length }} 行</span>
    </div>
    <pre ref="view" id="log-view" class="code log-full" @scroll="onScroll"><span
      v-for="(item, index) in display"
      :key="index"
      class="log-line"
      :class="{ launcher: item.stream === 'launcher' }"
    >[{{ clock(item.ts) }}] {{ item.stream === "launcher" ? "● " : "  " }}{{ item.text }}
</span></pre>
  </article>
</template>
