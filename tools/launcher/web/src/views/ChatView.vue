<script setup lang="ts">
import { onMounted, nextTick, ref } from "vue";
import { state, sendChat, clearChat } from "../store";
import { fmtNum } from "../api";
import { useStickyScroll } from "../useStickyScroll";

const listEl = ref<HTMLElement | null>(null);
const openSteps = ref<Record<string, boolean>>({});
const openThink = ref<Record<string, boolean>>({});
const { follow, onScroll, resume, scrollToBottom } = useStickyScroll(
  listEl, () => state.chat.messages.length + (state.chat.sending ? 1 : 0));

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

function stepArgs(args: any): string {
  try {
    return JSON.stringify(args ?? {});
  } catch {
    return String(args);
  }
}

onMounted(async () => {
  await nextTick();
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
      <span v-if="state.chat.sending" class="muted small">已等待 {{ state.chat.elapsed }} s</span>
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
        还没有对话。可以问：<br>
        “现在 serve 在跑什么模型？显存和吞吐怎么样？”<br>
        “本地有哪些模型？” “下载目录里有没有 Qwen4 的量化？”
      </div>
      <template v-for="(msg, index) in state.chat.messages" :key="msg.id || 'pending-' + index">
        <div class="chat-msg" :class="msg.role">
          <div class="chat-role">
            {{ msg.role === "user" ? "你" : "助手" }}
            <span v-if="msg.pending" class="muted small"> · 发送中…</span>
          </div>
          <template v-if="msg.role === 'assistant'">
            <details v-if="msg.reasoning" class="chat-think" :open="openThink[msg.id]">
              <summary>思考过程</summary>
              <pre class="code">{{ msg.reasoning }}</pre>
            </details>
            <div v-if="msg.steps && msg.steps.length" class="chat-steps">
              <details v-for="(step, i) in msg.steps" :key="i" class="chat-step" :open="openSteps[msg.id + ':' + i]">
                <summary>
                  工具调用 #{{ Number(i) + 1 }}：<span class="mono">{{ step.tool }}</span>
                  <span class="muted small">{{ step.ms }} ms</span>
                </summary>
                <div class="muted small">参数</div>
                <pre class="code">{{ stepArgs(step.args) }}</pre>
                <div class="muted small">结果（摘要）</div>
                <pre class="code">{{ step.result_preview }}</pre>
              </details>
            </div>
            <pre class="code chat-content">{{ msg.content || "（空回答）" }}</pre>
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
      <div v-if="state.chat.sending" class="chat-msg assistant">
        <div class="chat-role">助手</div>
        <div class="chat-pending">思考中… {{ state.chat.elapsed }} s（需要工具调用时会有几轮请求）</div>
      </div>
    </div>
    <div v-if="state.chat.error" class="chat-error">{{ state.chat.error }}</div>
    <div class="chat-input">
      <textarea
        class="input"
        rows="3"
        v-model="state.chat.draft"
        :disabled="state.chat.sending"
        placeholder="输入消息…（Ctrl+Enter 发送）"
        @keydown="onKeydown"
      ></textarea>
      <div class="chat-send-row">
        <button class="btn btn-primary" :disabled="state.chat.sending || !state.chat.draft.trim()" @click="send">发送</button>
        <span class="muted small">Ctrl+Enter 发送 · 单会话历史自动保存</span>
      </div>
    </div>
  </article>
</template>
