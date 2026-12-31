<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { state, sendChat, clearChat, toast } from "../store";
import { clock, fmtNum } from "../api";
import { useStickyScroll } from "../useStickyScroll";
import StickyPre from "../components/StickyPre.vue";
import MarkdownContent from "../components/MarkdownContent.vue";
import { copyToClipboard } from "../clipboard";

const listEl = ref<HTMLElement | null>(null);
const inputEl = ref<HTMLTextAreaElement | null>(null);
const openSteps = ref<Record<string, boolean>>({});
const openThink = ref<Record<string, boolean>>({});

const SUGGESTIONS = [
  "现在 serve 在跑什么模型？显存和吞吐怎么样？",
  "本地有哪些 .ninfer 模型？",
  "读一下最近的 serve 日志，有没有报错？",
  "下载目录里有没有 Qwen4 的量化？",
];

const TOOL_LABELS: Record<string, string> = {
  launcher_status: "运行状态",
  launcher_metrics: "实时指标",
  launcher_logs: "最近日志",
  launcher_models: "本地模型",
  launcher_catalog: "下载目录",
};

// The list grows without its length changing while a message streams (deltas append to the last
// assistant bubble), so follow on content sizes and tool-step state too.
const followKey = computed(() => {
  const list = state.chat.messages;
  const last: any = list[list.length - 1];
  return [
    list.length,
    state.chat.sending ? 1 : 0,
    last ? String(last.content || "").length : 0,
    last ? String(last.reasoning || "").length : 0,
    last && last.steps ? last.steps.length : 0,
    last && last.steps ? last.steps.filter((s: any) => s.running).length : 0,
  ].join(":");
});
const { follow, onScroll, resume, scrollToBottom } = useStickyScroll(
  listEl, () => followKey.value);

function timingsOf(msg: any): any {
  return msg && msg.timings ? msg.timings : null;
}

function onKeydown(event: KeyboardEvent): void {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    void sendChat();
  }
}

function send(): void {
  void sendChat();
}

function toolLabel(name: string): string {
  return TOOL_LABELS[name] || "工具调用";
}

function stepArgs(args: any): string {
  try {
    return JSON.stringify(args ?? {}, null, 2);
  } catch {
    return String(args);
  }
}

function prettyPreview(text: any): string {
  const raw = String(text ?? "");
  try {
    return JSON.stringify(JSON.parse(raw), null, 2);
  } catch {
    return raw;
  }
}

function msText(ms: any): string {
  const value = Number(ms) || 0;
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
}

function thinkOpen(msg: any): boolean {
  return msg.streaming ? true : Boolean(openThink.value[msg.id]);
}

function onThinkToggle(msg: any, event: Event): void {
  if (msg.streaming) return;
  openThink.value[msg.id] = (event.target as HTMLDetailsElement).open;
}

function stepOpen(msg: any, index: any): boolean {
  return msg.streaming ? true : Boolean(openSteps.value[`${msg.id}:${index}`]);
}

function onStepToggle(msg: any, index: any, event: Event): void {
  if (msg.streaming) return;
  openSteps.value[`${msg.id}:${index}`] = (event.target as HTMLDetailsElement).open;
}

async function copyMessage(msg: any): Promise<void> {
  const ok = await copyToClipboard(String(msg.content || ""));
  toast(ok ? "已复制回答" : "复制失败", ok ? "ok" : "err");
}

function autoGrow(): void {
  const el = inputEl.value;
  if (!el) return;
  el.style.height = "auto";
  el.style.height = Math.min(Math.max(el.scrollHeight, 62), 220) + "px";
}

function useSuggestion(text: string): void {
  state.chat.draft = text;
  void nextTick(() => {
    autoGrow();
    inputEl.value?.focus();
  });
}

watch(() => state.chat.draft, () => {
  void nextTick(autoGrow);
}, { flush: "post" });

onMounted(async () => {
  await nextTick();
  autoGrow();
  void scrollToBottom();
});
</script>

<template>
  <article class="card">
    <div class="chat-toolbar">
      <label class="inline">
        <input type="checkbox" v-model="state.chat.tools" :disabled="state.chat.sending" />
        启用工具（只读：状态 / 指标 / 日志 / 本地模型 / 下载目录）
      </label>
      <label class="inline">max_tokens
        <input class="input num" type="number" min="1" v-model.number="state.chat.maxTokens"
               :disabled="state.chat.sending" style="width: 6.5em" />
      </label>
      <label class="inline">temperature
        <input class="input num" type="number" step="0.05" min="0" v-model.number="state.chat.temperature"
               :disabled="state.chat.sending" style="width: 6em" />
      </label>
      <span class="grow"></span>
      <span v-if="state.chat.sending" class="muted small">{{ state.chat.status || "思考中…" }} · {{ state.chat.elapsed }} s</span>
      <span v-else-if="state.chat.status" class="muted small">{{ state.chat.status }}</span>
      <button class="btn btn-mini" :disabled="!state.chat.messages.length || state.chat.sending" @click="clearChat">清空对话</button>
    </div>
    <div class="muted small" style="margin: 6px 2px 0">
      单会话：历史保存在本机 <span class="mono">chat/session.json</span>（launcher 数据目录下），刷新或重启后自动恢复；发给模型的是最近 30 条、8 万字符以内的历史。
    </div>
  </article>

  <article class="card chat-card">
    <div class="card-head">
      <h3>对话</h3>
      <span class="grow"></span>
      <button v-if="!follow" class="btn btn-mini btn-primary" @click="resume">回到底部 ↓</button>
    </div>
    <div ref="listEl" class="chat-list" @scroll="onScroll">
      <div v-if="!state.chat.messages.length && !state.chat.sending" class="chat-empty muted">
        <div class="chat-empty-title">还没有对话，可以试试：</div>
        <div class="chat-suggestions">
          <button
            v-for="suggestion in SUGGESTIONS"
            :key="suggestion"
            type="button"
            class="chat-suggestion"
            @click="useSuggestion(suggestion)"
          >{{ suggestion }}</button>
        </div>
        <div class="chat-empty-hint">回答按 Markdown 渲染，代码块可一键复制；历史自动保存在本机。</div>
      </div>
      <template v-for="(msg, index) in state.chat.messages" :key="msg.id || 'pending-' + index">
        <div class="chat-msg" :class="msg.role">
          <div class="chat-role">
            <span class="chat-who">
              {{ msg.role === "user" ? "你" : "助手" }}
              <span v-if="msg.created_at" class="chat-time">{{ clock(msg.created_at) }}</span>
            </span>
            <span class="chat-role-actions">
              <span v-if="msg.pending" class="muted small">发送中…</span>
              <span v-if="msg.streaming" class="chat-live"><i class="dot"></i>生成中</span>
              <button
                v-if="msg.role === 'assistant' && msg.content"
                type="button"
                class="chat-copy-msg"
                title="复制 Markdown 原文"
                @click="copyMessage(msg)"
              >复制</button>
            </span>
          </div>
          <template v-if="msg.role === 'assistant'">
            <details
              v-if="msg.reasoning"
              class="chat-think"
              :open="thinkOpen(msg)"
              @toggle="onThinkToggle(msg, $event)"
            >
              <summary>思考过程</summary>
              <StickyPre :text="msg.reasoning" class="chat-reasoning" />
            </details>
            <div v-if="msg.steps && msg.steps.length" class="chat-steps">
              <details
                v-for="(step, i) in msg.steps"
                :key="i"
                class="chat-step"
                :open="stepOpen(msg, i)"
                @toggle="onStepToggle(msg, i, $event)"
              >
                <summary>
                  <span class="chat-step-index">#{{ Number(i) + 1 }}</span>
                  <span class="mono">{{ step.tool }}</span>
                  <span class="chat-step-label">{{ toolLabel(step.tool) }}</span>
                  <span class="grow"></span>
                  <span v-if="step.running" class="chat-step-running"><i class="dot"></i>执行中…</span>
                  <span v-else class="muted small">{{ msText(step.ms) }}</span>
                </summary>
                <div class="muted small">参数</div>
                <pre class="code">{{ stepArgs(step.args) }}</pre>
                <template v-if="!step.running">
                  <div class="muted small">结果（摘要）</div>
                  <pre class="code">{{ prettyPreview(step.result_preview) }}</pre>
                </template>
              </details>
            </div>
            <MarkdownContent
              v-if="msg.content && msg.content.trim()"
              class="chat-markdown"
              :text="msg.content"
            />
            <pre v-else-if="!msg.streaming" class="code chat-content">（空回答）</pre>
            <div v-else class="chat-pending">
              <span class="chat-typing"><i></i><i></i><i></i></span>正在生成…
            </div>
            <div v-if="timingsOf(msg)" class="stat-grid chat-timings">
              <div>
                <div class="k">prefill</div>
                <div class="v">{{ timingsOf(msg).prompt_per_second ? fmtNum(timingsOf(msg).prompt_per_second, 1) + " tok/s" : "—" }}</div>
              </div>
              <div>
                <div class="k">decode</div>
                <div class="v">{{ timingsOf(msg).predicted_per_second ? fmtNum(timingsOf(msg).predicted_per_second, 1) + " tok/s" : "—" }}</div>
              </div>
              <div>
                <div class="k">缓存复用</div>
                <div class="v">{{ timingsOf(msg).cache_n !== undefined ? fmtNum(timingsOf(msg).cache_n) + " tok" : "—" }}</div>
              </div>
              <div>
                <div class="k">草稿接受</div>
                <div class="v">{{ timingsOf(msg).draft_n ? `${timingsOf(msg).draft_n_accepted || 0}/${timingsOf(msg).draft_n}` : "—" }}</div>
              </div>
            </div>
          </template>
          <pre v-else class="code chat-content">{{ msg.content }}</pre>
        </div>
      </template>
    </div>
    <div v-if="state.chat.error" class="chat-error">{{ state.chat.error }}</div>
    <div class="chat-input">
      <textarea
        ref="inputEl"
        class="input chat-textarea"
        rows="2"
        v-model="state.chat.draft"
        :disabled="state.chat.sending"
        placeholder="输入消息…（支持 Markdown；Ctrl+Enter 发送）"
        @keydown="onKeydown"
        @input="autoGrow"
      ></textarea>
      <div class="chat-send-row">
        <button class="btn btn-primary" :disabled="state.chat.sending || !state.chat.draft.trim()" @click="send">发送</button>
        <span class="muted small">Ctrl+Enter 发送 · 单会话历史自动保存</span>
      </div>
    </div>
  </article>
</template>
