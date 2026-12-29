<script setup lang="ts">
// A <pre> that follows its own bottom while text grows (streaming reasoning). If the user scrolls
// up, following stops until they scroll back to the bottom. Classes from the parent merge onto the
// root element as usual.
import { ref } from "vue";
import { useStickyScroll } from "../useStickyScroll";

const props = defineProps<{ text: string }>();
const el = ref<HTMLElement | null>(null);
const { onScroll } = useStickyScroll(el, () => String(props.text || "").length);
</script>

<template>
  <pre ref="el" class="code" @scroll="onScroll">{{ text }}</pre>
</template>
