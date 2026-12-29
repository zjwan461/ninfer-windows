<script setup lang="ts">
import { computed, ref } from "vue";
import { state, sendTest } from "../store";
import { fmtNum } from "../api";
import { useStickyScroll } from "../useStickyScroll";

const timings = computed(() => state.test.timings);
const answerText = computed(() => {
  const t = state.test;
  return t.reasoning ? `⟨思考⟩\n${t.reasoning}\n\n⟨回答⟩\n${t.answer}` : t.answer;
});
const answerEl = ref<HTMLElement | null>(null);
const { follow, onScroll, resume } = useStickyScroll(answerEl, () => answerText.value.length);
</script>

<template>
  <article class="card">
    <h3>发送一次聊天请求</h3>
    <div class="test-form" style="display: flex; flex-direction: column; gap: 10px">
      <textarea
        class="input"
        rows="3"
        v-model="state.test.prompt"
        placeholder="用一句话解释前缀缓存。"
        @keydown.ctrl.enter="sendTest"
        @keydown.meta.enter="sendTest"
      ></textarea>
      <div class="row" style="display: flex; gap: 12px; align-items: center; flex-wrap: wrap">
        <label class="inline">max_tokens
          <input class="input num" type="number" min="1" v-model.number="state.test.maxTokens" style="width: 6em" />
        </label>
        <label class="inline">temperature
          <input class="input num" type="number" step="0.05" min="0" v-model.number="state.test.temperature" style="width: 6em" />
        </label>
        <button class="btn btn-primary" :disabled="state.test.running" @click="sendTest">发送</button>
        <span class="muted small">{{ state.test.status }}</span>
      </div>
    </div>
  </article>
  <article class="card">
    <div class="card-head">
      <h3>回答</h3>
      <span class="grow"></span>
      <button v-if="!follow" class="btn btn-mini btn-primary" @click="resume">回到底部 ↓</button>
    </div>
    <pre ref="answerEl" class="code answer test-answer" @scroll="onScroll">{{ answerText || "—" }}</pre>
    <div class="stat-grid" style="margin-top: 12px">
      <div>
        <div class="k">prefill</div>
        <div class="v">{{ timings && timings.prompt_per_second ? fmtNum(timings.prompt_per_second, 1) + " tok/s" : "—" }}</div>
      </div>
      <div>
        <div class="k">decode</div>
        <div class="v">{{ timings && timings.predicted_per_second ? fmtNum(timings.predicted_per_second, 1) + " tok/s" : "—" }}</div>
      </div>
      <div>
        <div class="k">缓存复用</div>
        <div class="v">{{ timings && timings.cache_n !== undefined ? fmtNum(timings.cache_n) + " tok" : "—" }}</div>
      </div>
      <div>
        <div class="k">草稿接受</div>
        <div class="v">{{ timings && timings.draft_n ? `${timings.draft_n_accepted || 0}/${timings.draft_n}` : "—" }}</div>
      </div>
    </div>
  </article>
</template>
