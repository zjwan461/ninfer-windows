<script setup lang="ts">
// Minimal SVG line chart for the overview dashboard (no chart dependency).
import { computed } from "vue";

const props = defineProps<{
  series: { name: string; color?: string; values: (number | null)[] }[];
  max?: number | null;
  height?: number;
}>();
const W = 360;
const PAD = 6;
const H = computed(() => props.height || 110);

const yMax = computed(() => {
  if (props.max !== null && props.max !== undefined) return Math.max(Number(props.max), 1e-9);
  let peak = 0;
  for (const s of props.series) {
    for (const v of s.values) {
      if (v !== null && v !== undefined && Number.isFinite(Number(v))) peak = Math.max(peak, Number(v));
    }
  }
  return peak > 0 ? peak * 1.15 : 1;
});

function pathFor(values: (number | null)[]): string {
  const n = Math.max(values.length, 2);
  let d = "";
  let open = false;
  values.forEach((raw, i) => {
    if (raw === null || raw === undefined || !Number.isFinite(Number(raw))) { open = false; return; }
    const x = (i / (n - 1)) * W;
    const y = H.value - PAD - (Number(raw) / yMax.value) * (H.value - 2 * PAD);
    d += (open ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1) + " ";
    open = true;
  });
  return d;
}

const paths = computed(() => props.series.map((s) => ({ color: s.color, d: pathFor(s.values) })));
const empty = computed(() => props.series.every(
  (s) => !s.values.some((v) => v !== null && v !== undefined && Number.isFinite(Number(v))),
));
const gridLines = computed(() => [0, 0.25, 0.5, 0.75, 1].map(
  (k) => PAD + (H.value - 2 * PAD) * k));
</script>

<template>
  <div class="spark" :style="{ height: H + 'px' }">
    <svg :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" role="img" aria-hidden="true">
      <line
        v-for="(y, i) in gridLines"
        :key="i"
        class="spark-grid"
        x1="0"
        :x2="W"
        :y1="y"
        :y2="y"
        vector-effect="non-scaling-stroke"
      />
      <path
        v-for="(p, i) in paths"
        :key="i"
        class="spark-line"
        :d="p.d"
        :stroke="p.color || undefined"
        vector-effect="non-scaling-stroke"
        fill="none"
      />
    </svg>
    <div v-if="empty" class="spark-empty">暂无采样（启动 serve 后每 2 秒记录）</div>
  </div>
</template>
