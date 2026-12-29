<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { state, clearLogs } from "../store";
import { clock } from "../api";

const view = ref<HTMLElement | null>(null);

const filtered = computed(() => {
  const query = state.logFilter.trim().toLowerCase();
  if (!query) return state.logs;
  return state.logs.filter((item: any) => String(item.text).toLowerCase().includes(query));
});

function scrollToBottom(): void {
  const el = view.value;
  if (el) el.scrollTop = el.scrollHeight;
}

watch(() => state.logs.length, async () => {
  if (state.tab === "logs" && state.autoScroll && !state.paused) {
    await nextTick();
    scrollToBottom();
  }
});

watch(() => state.logFilter, async () => {
  await nextTick();
  if (state.autoScroll) scrollToBottom();
});

onMounted(async () => {
  await nextTick();
  scrollToBottom();
});

function download(): void {
  const text = state.logs.map((item: any) => `[${clock(item.ts)}] ${item.text}`).join("\r\n");
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `ninfer-serve-${new Date().toISOString().replace(/[:.]/g, "-")}.log`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
}
</script>

<template>
  <article class="card">
    <div class="log-bar">
      <input class="input" type="search" v-model="state.logFilter" placeholder="过滤关键字…" />
      <label class="inline"><input type="checkbox" v-model="state.autoScroll" /> 自动滚动</label>
      <label class="inline"><input type="checkbox" v-model="state.paused" /> 暂停</label>
      <button class="btn btn-mini" @click="clearLogs">清空</button>
      <button class="btn btn-mini" @click="download">下载</button>
      <span class="muted small">{{ filtered.length }} / {{ state.logs.length }} 行</span>
    </div>
    <pre ref="view" id="log-view" class="code log-full"><span
      v-for="(item, index) in filtered"
      :key="index"
      class="log-line"
      :class="{ launcher: item.stream === 'launcher' }"
    >[{{ clock(item.ts) }}] {{ item.stream === "launcher" ? "● " : "  " }}{{ item.text }}
</span></pre>
  </article>
</template>
