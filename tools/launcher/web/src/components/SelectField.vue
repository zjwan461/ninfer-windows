<script setup lang="ts">
// Themed dropdown: a custom popup list (the native <select> popups ignore the dark theme). Options
// may carry a `group` (model family) to show group headers, a `disabled` flag and a `title`.
// When the option list grows while the popup is open the list sticks to the bottom, unless the user
// scrolled up (then it stays where they are, like the log panels).
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";

export interface SelectOption {
  value: string;
  label: string;
  group?: string;
  groupHint?: string;
  tag?: string;
  disabled?: boolean;
  title?: string;
}

const props = defineProps<{
  modelValue: string | null | undefined;
  options: SelectOption[];
  allowEmpty?: boolean;
  emptyLabel?: string;
  placeholder?: string;
  searchable?: boolean;
  filterPlaceholder?: string;
}>();
const emit = defineEmits<{ (e: "update:modelValue", value: string): void }>();

const root = ref<HTMLElement | null>(null);
const list = ref<HTMLElement | null>(null);
const open = ref(false);
const query = ref("");
const follow = ref(true);

const current = computed(() =>
  props.modelValue === null || props.modelValue === undefined ? "" : String(props.modelValue));

const currentLabel = computed(() => {
  if (current.value === "") {
    return props.allowEmpty
      ? (props.emptyLabel || "（默认）")
      : (props.placeholder || "请选择");
  }
  const found = props.options.find((o) => o.value === current.value);
  return found ? found.label : current.value;
});

const filtered = computed(() => {
  const q = query.value.trim().toLowerCase();
  if (!q) return props.options;
  return props.options.filter((o) =>
    o.label.toLowerCase().includes(q)
    || (o.group || "").toLowerCase().includes(q)
    || o.value.toLowerCase().includes(q));
});

const showSearch = computed(() =>
  props.searchable !== undefined ? props.searchable : props.options.length > 8);

function pick(value: string): void {
  open.value = false;
  query.value = "";
  emit("update:modelValue", value);
}

function onScroll(): void {
  const node = list.value;
  if (!node) return;
  follow.value = node.scrollHeight - node.scrollTop - node.clientHeight <= 8;
}

async function stickToBottom(): Promise<void> {
  await nextTick();
  const node = list.value;
  if (node) node.scrollTop = node.scrollHeight;
}

async function scrollToSelected(): Promise<void> {
  await nextTick();
  const node = list.value;
  if (!node) return;
  const selected = node.querySelector(".sel-opt.is-sel") as HTMLElement | null;
  if (selected) selected.scrollIntoView({ block: "center" });
}

watch(filtered, () => {
  if (open.value && follow.value) void stickToBottom();
});

async function toggle(): Promise<void> {
  open.value = !open.value;
  query.value = "";
  if (open.value) {
    follow.value = true;
    await scrollToSelected();
  }
}

function onDocDown(event: MouseEvent): void {
  if (open.value && root.value && !root.value.contains(event.target as Node)) open.value = false;
}

function onKey(event: KeyboardEvent): void {
  if (event.key === "Escape") open.value = false;
}

onMounted(() => {
  document.addEventListener("mousedown", onDocDown);
  document.addEventListener("keydown", onKey);
});
onBeforeUnmount(() => {
  document.removeEventListener("mousedown", onDocDown);
  document.removeEventListener("keydown", onKey);
});
</script>

<template>
  <div ref="root" class="sel" :class="{ open }">
    <button type="button" class="sel-btn" :title="currentLabel" @click="toggle">
      <span class="sel-text">{{ currentLabel }}</span>
      <svg class="sel-caret" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 9l6 6 6-6" /></svg>
    </button>
    <div v-if="open" class="sel-pop">
      <input
        v-if="showSearch"
        class="input sel-search"
        type="search"
        v-model="query"
        :placeholder="filterPlaceholder || '筛选…'"
        @keydown.enter.prevent
      />
      <div ref="list" class="sel-list" @scroll="onScroll">
        <div
          v-if="allowEmpty"
          class="sel-opt"
          :class="{ 'is-sel': current === '' }"
          @click="pick('')"
        ><span class="sel-opt-label">{{ emptyLabel || "（默认）" }}</span></div>
        <template v-for="(o, index) in filtered" :key="o.value">
          <div
            v-if="o.group && (index === 0 || filtered[index - 1].group !== o.group)"
            class="sel-group"
          >
            <span>{{ o.group }}</span>
            <span v-if="o.groupHint" class="sel-group-hint">{{ o.groupHint }}</span>
          </div>
          <div
            class="sel-opt"
            :class="{ 'is-sel': o.value === current, 'is-dis': o.disabled }"
            :title="o.title || ''"
            @click="!o.disabled && pick(o.value)"
          >
            <span class="sel-opt-label">{{ o.label }}</span>
            <span v-if="o.tag" class="sel-opt-tag">{{ o.tag }}</span>
          </div>
        </template>
        <div v-if="!filtered.length" class="sel-empty">无匹配项</div>
      </div>
    </div>
  </div>
</template>
