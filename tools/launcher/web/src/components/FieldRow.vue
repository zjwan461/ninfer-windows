<script setup lang="ts">
import { computed } from "vue";
import {
  state, fieldVisible, onFieldChange, specChoicesDisabled, specNote, artifactSummary,
  artifactOkState, visionAvailable, visionTitle, lmHeadDraftDisabled,
} from "../store";
import SelectField from "./SelectField.vue";

const props = defineProps<{ field: any }>();
const field = computed(() => props.field);
const key = computed(() => props.field.key);
const value = computed(() => state.values[key.value]);
const visible = computed(() => fieldVisible(props.field));

const disabledSpec = computed(() => specChoicesDisabled());

function setValue(next: any): void {
  state.values[key.value] = next;
  onFieldChange(key.value);
}

function onText(event: Event): void {
  const raw = String((event.target as HTMLInputElement).value ?? "").trim();
  const f = field.value;
  if (raw === "") { setValue(null); return; }
  if (f.kind === "int") {
    const n = Number(raw);
    setValue(Number.isFinite(n) ? Math.trunc(n) : raw);
  } else if (f.kind === "float") {
    const n = Number(raw);
    setValue(Number.isFinite(n) ? n : raw);
  } else if (f.kind === "auto_int") {
    setValue(raw.toLowerCase() === "auto" ? "auto" : raw);
  } else {
    setValue(raw);
  }
}

function onBool(event: Event): void {
  setValue((event.target as HTMLInputElement).checked);
}

function onEnum(event: Event): void {
  const raw = String((event.target as HTMLSelectElement).value);
  setValue(raw === "" ? null : raw);
}

const isDisabled = computed(() => {
  if (key.value === "vision") return !visionAvailable();
  if (key.value === "lm_head_draft") return lmHeadDraftDisabled().disabled;
  return false;
});
const disabledTitle = computed(() => {
  if (key.value === "vision") return visionTitle();
  if (key.value === "lm_head_draft") return lmHeadDraftDisabled().title;
  return "";
});
const artifactText = computed(() => (key.value === "artifact" ? artifactSummary() : ""));
const artifactClass = computed(() => (key.value === "artifact" ? "artifact-hint " + artifactOkState() : ""));

const enumOptions = computed(() => (field.value.choices || []).map((choice: string) => {
  const info = field.value.choice_info && field.value.choice_info[choice];
  const disabled = key.value === "spec" && disabledSpec.value.has(choice);
  return {
    value: choice,
    label: (info && info.label) || choice,
    disabled,
    title: disabled
      ? "该 artifact 不含此组件"
      : ((info && info.note) || ""),
  };
}));

function onEnumValue(next: string): void {
  setValue(next === "" ? null : next);
}
</script>

<template>
  <div class="field-row" :class="{ hidden: !visible }">
    <div>
      <div class="name">{{ field.label }}</div>
      <div class="hint" v-if="field.help">{{ field.help }}</div>
    </div>
    <div class="control">
      <template v-if="field.kind === 'bool'">
        <input
          type="checkbox"
          :checked="value === true"
          :disabled="isDisabled"
          :title="disabledTitle"
          @change="onBool"
        />
      </template>

      <template v-else-if="field.kind === 'enum'">
        <SelectField
          :model-value="value === null || value === undefined ? '' : String(value)"
          :options="enumOptions"
          :allow-empty="true"
          :empty-label="key === 'spec' ? '（自动 / 由引擎选择）' : (field.allow_empty ? '（默认 / 不启用）' : '（默认）')"
          :filter-placeholder="'筛选…'"
          @update:model-value="onEnumValue"
        />
        <div v-if="key === 'spec' && specNote()" class="spec-note">{{ specNote() }}</div>
      </template>

      <template v-else-if="field.kind === 'int' || field.kind === 'float'">
        <input
          class="input num"
          type="number"
          :step="field.kind === 'float' ? 'any' : '1'"
          :min="field.min ?? undefined"
          :max="field.max ?? undefined"
          :placeholder="field.placeholder || ''"
          :value="value === null || value === undefined ? '' : String(value)"
          @input="onText"
        />
      </template>

      <template v-else-if="field.kind === 'auto_int'">
        <input
          class="input num"
          type="text"
          list="auto-list"
          :placeholder="field.placeholder || 'auto'"
          :value="value === null || value === undefined ? '' : String(value)"
          @input="onText"
        />
      </template>

      <template v-else-if="field.kind === 'path'">
        <input
          class="input mono"
          type="text"
          :list="key === 'artifact' ? 'models-list' : undefined"
          :placeholder="field.placeholder || ''"
          :value="value === null || value === undefined ? '' : String(value)"
          @input="onText"
        />
        <div v-if="key === 'artifact'" :class="artifactClass">{{ artifactText }}</div>
      </template>

      <template v-else-if="field.kind === 'secret'">
        <input
          class="input"
          type="password"
          autocomplete="off"
          :value="value === null || value === undefined ? '' : String(value)"
          @input="onText"
        />
      </template>

      <template v-else>
        <input
          class="input"
          :class="{ mono: field.kind === 'raw' }"
          type="text"
          :placeholder="field.placeholder || ''"
          :value="value === null || value === undefined ? '' : String(value)"
          @input="onText"
        />
      </template>
    </div>
  </div>
</template>
