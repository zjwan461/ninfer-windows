<script setup lang="ts">
import { computed, ref } from "vue";
import { state, statusLabel, modelName, switchTab, toast } from "../store";
import {
  clock, fmtBytes, fmtDuration, fmtExact, fmtNum, fmtRate, findFlag,
} from "../api";
import SparkChart from "../components/SparkChart.vue";
import { useStickyScroll } from "../useStickyScroll";

const status = computed(() => state.status || {});
const monitor = computed(() => state.monitor);
const pill = computed(() => statusLabel());

const argv = computed(() => status.value.argv || []);
const artifact = computed(() => argv.value[1] || "");
const model = computed(() => modelName());
const gpu = computed(() => status.value.gpu || {});

const vram = computed(() => {
  const g = gpu.value;
  if (!g.ok) return null;
  const used = g.used_mib / 1024;
  const total = g.total_mib / 1024;
  const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
  return {
    used, total, pct,
    level: pct >= 90 ? "danger" : pct >= 75 ? "warn" : "ok",
    free: g.free_mib / 1024,
    util: g.util_percent, temp: g.temp_c, name: g.name,
  };
});

const baseUrl = computed(() => `http://${status.value.host || "127.0.0.1"}:${status.value.port || 8080}`);
const links = computed(() => [
  { label: "/v1", href: baseUrl.value + "/v1" },
  { label: "/monitor", href: baseUrl.value + "/stats" },
  { label: "/metrics", href: baseUrl.value + "/metrics" },
  { label: "/health", href: baseUrl.value + "/health" },
]);

const uptimeText = computed(() => {
  const s = status.value;
  if (s.started_at) return `启动于 ${clock(s.started_at)} · ${fmtDuration(s.uptime_s)}`;
  return s.state === "external" ? "由外部进程启动" : "—";
});

const totals = computed(() => (monitor.value && monitor.value.totals) || {});
const kv = computed(() => (monitor.value && monitor.value.kv) || {});
const scheduler = computed(() => (monitor.value && monitor.value.scheduler) || {});
const slots = computed(() => (monitor.value && monitor.value.slots) || []);
const recent = computed(() => ((monitor.value && monitor.value.recent) || []).slice(0, 8));
const lanes = computed(() => Number(monitor.value && monitor.value.lanes) || 0);
const busySlots = computed(() => slots.value.filter((s: any) => s.processing).length);
const promptTokens = computed(() => Number(totals.value.prompt_tokens) || 0);
const cachedTokens = computed(() => Number(totals.value.cached_prompt_tokens) || 0);
const drafted = computed(() => Number(totals.value.drafted) || 0);
const accepted = computed(() => Number(totals.value.accepted) || 0);
const monitorModel = computed(() => (monitor.value && monitor.value.model) || "");
const windowSeconds = computed(() => Number(monitor.value && monitor.value.window_seconds) || 2);

const instance = computed(() => {
  const s = status.value;
  const parts: string[] = [];
  const pid = s.state === "external" ? s.external_pid : s.pid;
  if (pid) parts.push(`PID ${pid}`);
  if (s.port) parts.push(`端口 ${s.port}`);
  if (s.state === "ready" && s.uptime_s !== null && s.uptime_s !== undefined) parts.push(`已运行 ${fmtDuration(s.uptime_s)}`);
  if (s.log_path) parts.push(`日志 ${String(s.log_path).split(/[\\/]/).pop()}`);
  return parts.join(" · ") || "—";
});

const logTail = computed(() => state.logs.slice(-40));
const logEl = ref<HTMLElement | null>(null);
const { onScroll: onLogScroll } = useStickyScroll(logEl, () => state.logs.length);

const prefillText = computed(() => fmtRate(totals.value.prefill_tokens, totals.value.prefill_seconds));
const decodeText = computed(() => fmtRate(totals.value.decode_tokens, totals.value.decode_seconds));
const acceptText = computed(() =>
  drafted.value > 0 ? ((accepted.value / drafted.value) * 100).toFixed(1) + "%" : "—");
const kvText = computed(() => (kv.value.pages
  ? ((Number(kv.value.occupied_pages || 0) / Math.max(1, Number(kv.value.pages))) * 100).toFixed(1) + "%"
  : "—"));
const gpuMemText = computed(() => (vram.value ? vram.value.pct.toFixed(0) + "%" : "—"));

async function copyCommand(): Promise<void> {
  try {
    await navigator.clipboard.writeText(argv.value.join(" "));
    toast("命令行已复制", "ok");
  } catch {
    toast("复制失败", "err");
  }
}
</script>

<template>
  <div class="grid grid-4">
    <article class="card">
      <h3>状态</h3>
      <div class="metric">{{ pill[0] }}</div>
      <div class="sub">{{ uptimeText }}</div>
    </article>
    <article class="card">
      <h3>模型</h3>
      <div class="metric small" :title="model">{{ model }}</div>
      <div class="sub mono truncate" :title="artifact">{{ artifact || "—" }}</div>
    </article>
    <article class="card">
      <h3>显存</h3>
      <template v-if="vram">
        <div class="sub">{{ vram.name || "—" }}</div>
        <div class="metric">{{ vram.used.toFixed(1) }} / {{ vram.total.toFixed(0) }} GiB</div>
        <div class="bar" :title="`已用 ${vram.used.toFixed(1)} GiB / ${vram.total.toFixed(0)} GiB（${vram.pct.toFixed(0)}%）`">
          <div class="bar-fill" :data-level="vram.level" :style="{ width: vram.pct.toFixed(1) + '%' }"></div>
        </div>
        <div class="sub">
          空闲 {{ vram.free.toFixed(1) }} GiB
          <template v-if="vram.util !== null && vram.util !== undefined"> · 利用率 {{ vram.util }}%</template>
          <template v-if="vram.temp !== null && vram.temp !== undefined"> · {{ vram.temp }}°C</template>
        </div>
      </template>
      <template v-else>
        <div class="sub">—</div>
        <div class="metric">—</div>
        <div class="bar"><div class="bar-fill" style="width: 0%"></div></div>
        <div class="sub">{{ gpu.error || "无数据" }}</div>
      </template>
    </article>
    <article class="card">
      <h3>服务</h3>
      <div class="links">
        <a v-for="link in links" :key="link.label" :href="link.href" target="_blank" rel="noopener">{{ link.label }}</a>
      </div>
      <div class="sub mono">{{ baseUrl }}</div>
    </article>
  </div>

  <article class="card">
    <div class="card-head">
      <h3>趋势</h3>
      <span class="grow"></span>
      <span class="muted small">最近 4 分钟 · 每 2 秒采样</span>
    </div>
    <div class="chart-grid">
      <div class="chart-cell">
        <div class="chart-head">
          <span class="k">吞吐 tok/s</span>
          <span class="chart-legend">
            <i class="dot" style="background: #3ddc97"></i>prefill {{ prefillText }}
            <i class="dot" style="background: #2bb8ff; margin-left: 10px"></i>decode {{ decodeText }}
          </span>
        </div>
        <SparkChart :series="[
          { name: 'prefill', color: '#3ddc97', values: state.charts.prefill },
          { name: 'decode', color: '#2bb8ff', values: state.charts.decode },
        ]" />
      </div>
      <div class="chart-cell">
        <div class="chart-head">
          <span class="k">草稿接受率</span>
          <span class="muted small">{{ acceptText }}</span>
        </div>
        <SparkChart :series="[{ name: 'accept', color: '#f0b64a', values: state.charts.accept }]" :max="100" />
      </div>
      <div class="chart-cell">
        <div class="chart-head">
          <span class="k">KV 页占用</span>
          <span class="muted small">{{ kvText }}</span>
        </div>
        <SparkChart :series="[{ name: 'kv', color: '#8b7cff', values: state.charts.kv }]" :max="100" />
      </div>
      <div class="chart-cell">
        <div class="chart-head">
          <span class="k">显存占用</span>
          <span class="muted small">{{ gpuMemText }}</span>
        </div>
        <SparkChart :series="[{ name: 'gpu', color: '#2bb8ff', values: state.charts.gpu }]" :max="100" />
      </div>
    </div>
  </article>

  <article class="card">
    <div class="card-head">
      <h3>运行指标</h3>
      <span class="grow"></span>
      <span class="muted small" v-if="monitor">近 {{ windowSeconds }} 秒窗口 · 每 2 秒刷新 · {{ monitorModel }}</span>
      <span class="muted small" v-else>serve 未运行 · 启动后显示实时指标</span>
    </div>
    <div class="stat-grid">
      <div>
        <div class="k">prefill</div>
        <div class="v" :title="`${fmtNum(totals.prefill_tokens)} tok / ${Number(totals.prefill_seconds || 0).toFixed(2)} s`">{{ fmtRate(totals.prefill_tokens, totals.prefill_seconds) }}</div>
      </div>
      <div>
        <div class="k">decode</div>
        <div class="v" :title="`${fmtNum(totals.decode_tokens)} tok / ${Number(totals.decode_seconds || 0).toFixed(2)} s`">{{ fmtRate(totals.decode_tokens, totals.decode_seconds) }}</div>
      </div>
      <div>
        <div class="k">调度并发</div>
        <div class="v" :title="`运行 ${fmtNum(scheduler.running || 0)} · 预填充 ${fmtNum(scheduler.prefilling || 0)} · 待解码 ${fmtNum(scheduler.decode_ready || 0)}`">{{ fmtNum(scheduler.in_flight || 0) }} / {{ lanes || "?" }} 并发</div>
      </div>
      <div>
        <div class="k">等待队列</div>
        <div class="v" title="等待空闲槽位的请求数（FIFO）">{{ fmtNum(scheduler.waiting || 0) }} 个</div>
      </div>
      <div>
        <div class="k">KV 页占用</div>
        <div class="v" :title="kv.pages ? `KV 页占用率 ${(Number(kv.occupied_pages || 0) / Math.max(1, Number(kv.pages)) * 100).toFixed(1)}%` : ''">{{ kv.pages ? `${fmtNum(kv.occupied_pages)} / ${fmtNum(kv.pages)} 页` : "—" }}</div>
      </div>
      <div>
        <div class="k">KV 容量</div>
        <div class="v">{{ kv.capacity_tokens ? `${fmtExact(kv.capacity_tokens)} tok` : "—" }}</div>
      </div>
      <div>
        <div class="k">主机 KV</div>
        <div class="v" title="主机侧 KV 缓存占用（前缀复用的备份）">{{ kv.host_occupied_bytes !== undefined ? fmtBytes(kv.host_occupied_bytes) : "—" }}</div>
      </div>
      <div>
        <div class="k">槽位处理中</div>
        <div class="v" title="处理中槽位 / 总槽位">{{ slots.length ? `${busySlots} / ${slots.length}` : "—" }}</div>
      </div>
      <div>
        <div class="k">上下文上限</div>
        <div class="v">{{ monitor ? fmtExact(monitor.max_context) + " tok" : "—" }}</div>
      </div>
      <div>
        <div class="k">草稿窗口</div>
        <div class="v">{{ monitor ? (monitor.draft_window ? `${fmtExact(monitor.draft_window)} tok` : "未启用") : "—" }}</div>
      </div>
      <div>
        <div class="k">累计请求</div>
        <div class="v" title="已完成请求数（不含启动预热）">{{ monitor ? fmtNum(totals.requests) : "—" }}</div>
      </div>
      <div>
        <div class="k">提示词 tokens</div>
        <div class="v" title="累计提示词 tokens">{{ monitor ? fmtNum(totals.prompt_tokens) : "—" }}</div>
      </div>
      <div>
        <div class="k">生成 tokens</div>
        <div class="v" title="累计生成 tokens（不含草稿）">{{ monitor ? fmtNum(totals.generated_tokens) : "—" }}</div>
      </div>
      <div>
        <div class="k">前缀命中率</div>
        <div class="v" :title="`${fmtNum(cachedTokens)} / ${fmtNum(promptTokens)} tok 命中前缀缓存`">{{ monitor ? (promptTokens ? ((cachedTokens / promptTokens) * 100).toFixed(1) + "%" : "—") : "—" }}</div>
      </div>
      <div>
        <div class="k">草稿接受率</div>
        <div class="v">{{ monitor ? (drafted > 0 ? ((accepted / drafted) * 100).toFixed(1) + "%" : "—") : "—" }}</div>
      </div>
      <div>
        <div class="k">草稿 / 接受</div>
        <div class="v">{{ monitor ? (drafted > 0 ? `${fmtNum(accepted)} / ${fmtNum(drafted)}` : "—") : "—" }}</div>
      </div>
    </div>
    <div class="sub" :title="status.log_path || ''">{{ instance }}</div>

    <details v-if="monitor" class="advanced-box">
      <summary>槽位与最近请求</summary>
      <table v-if="slots.length" class="tbl">
        <tr><th>槽位</th><th>处理中</th><th>保留</th><th>prompt</th><th>缓存</th><th>检查点</th></tr>
        <tr v-for="s in slots" :key="s.id">
          <td>{{ s.id }}</td>
          <td>{{ s.processing ? "是" : "" }}</td>
          <td>{{ s.retained ? "是" : "" }}</td>
          <td>{{ fmtNum(s.prompt_tokens) }}</td>
          <td>{{ fmtNum(s.cached_tokens) }}</td>
          <td>{{ s.checkpoints }}</td>
        </tr>
      </table>
      <table v-if="recent.length" class="tbl" style="margin-top: 10px">
        <tr><th>#</th><th>prompt</th><th>复用</th><th>输出</th><th>TTFT</th><th>decode</th><th>草稿</th><th>结束</th></tr>
        <tr v-for="r in recent" :key="r.sequence">
          <td>{{ r.sequence }}</td>
          <td>{{ fmtNum(r.prompt_tokens) }}</td>
          <td>{{ fmtNum(r.cached_tokens) }}</td>
          <td>{{ fmtNum(r.completion_tokens) }}</td>
          <td>{{ (Number(r.ttft_seconds) * 1000).toFixed(0) }} ms</td>
          <td>{{ fmtNum(Number(r.completion_tokens) / Math.max(Number(r.decode_seconds), 1e-9), 1) }} tok/s</td>
          <td>{{ r.drafted ? `${r.accepted}/${r.drafted}` : "—" }}</td>
          <td>{{ r.finish_reason || "" }}</td>
        </tr>
      </table>
    </details>
  </article>

  <article class="card">
    <div class="card-head">
      <h3>当前命令行</h3>
      <span class="grow"></span>
      <button class="btn btn-mini" @click="copyCommand">复制</button>
    </div>
    <pre class="code">{{ argv.length ? argv.join(" ") : "（尚未启动）" }}</pre>
  </article>

  <article class="card">
    <div class="card-head">
      <h3>最近日志</h3>
      <span class="grow"></span>
      <a href="#logs" class="muted small" @click.prevent="switchTab('logs')">查看全部 →</a>
    </div>
    <pre ref="logEl" class="code log-mini" @scroll="onLogScroll"><span
      v-for="(item, index) in logTail"
      :key="index"
      class="log-line"
      :class="{ launcher: item.stream === 'launcher' }"
    >[{{ clock(item.ts) }}] {{ item.stream === "launcher" ? "● " : "  " }}{{ item.text }}
</span></pre>
  </article>
</template>
