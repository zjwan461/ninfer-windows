<script setup lang="ts">
// Render untrusted assistant Markdown to sanitized HTML. Links open in a new tab, tables get a
// horizontal scroll wrapper and fenced code blocks get a language label + copy button. The DOM
// decoration runs after every v-html update (including each streaming delta).
import { computed, nextTick, onMounted, ref, watch } from "vue";
import { marked } from "marked";
import DOMPurify from "dompurify";
import { copyToClipboard } from "../clipboard";

const props = defineProps<{ text: string }>();
const root = ref<HTMLElement | null>(null);

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const html = computed(() => {
  const raw = String(props.text || "");
  if (!raw) return "";
  let rendered = "";
  try {
    rendered = marked.parse(raw, { async: false, gfm: true, breaks: true }) as string;
  } catch {
    rendered = `<pre>${escapeHtml(raw)}</pre>`;
  }
  return DOMPurify.sanitize(rendered);
});

function languageOf(code: HTMLElement | null): string {
  const cls = code ? String(code.className || "") : "";
  const match = cls.match(/(?:^|\s)language-([^\s]+)/);
  return (match && match[1]) || "text";
}

function decorate(): void {
  const node = root.value;
  if (!node) return;
  node.querySelectorAll("a[href]").forEach((anchor) => {
    anchor.setAttribute("target", "_blank");
    anchor.setAttribute("rel", "noopener noreferrer");
  });
  // Assistant Markdown is untrusted: do not send the launcher URL as a referrer when loading
  // remote images, and let long answers decode images only when they scroll into view.
  node.querySelectorAll("img").forEach((image) => {
    image.setAttribute("loading", "lazy");
    image.setAttribute("decoding", "async");
    image.setAttribute("referrerpolicy", "no-referrer");
  });
  node.querySelectorAll("table").forEach((table) => {
    if (table.parentElement && table.parentElement.classList.contains("md-table")) return;
    const wrap = document.createElement("div");
    wrap.className = "md-table";
    table.parentNode?.insertBefore(wrap, table);
    wrap.appendChild(table);
  });
  node.querySelectorAll("pre").forEach((pre) => {
    if (pre.parentElement && pre.parentElement.classList.contains("md-code")) return;
    const code = pre.querySelector("code");
    const wrap = document.createElement("div");
    wrap.className = "md-code";
    pre.parentNode?.insertBefore(wrap, pre);
    const head = document.createElement("div");
    head.className = "md-code-head";
    const lang = document.createElement("span");
    lang.className = "md-lang";
    lang.textContent = languageOf(code as HTMLElement | null);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "md-copy";
    button.textContent = "复制代码";
    head.append(lang, button);
    wrap.append(head, pre);
  });
}

async function onClick(event: MouseEvent): Promise<void> {
  const target = event.target as HTMLElement | null;
  const button = target?.closest("button.md-copy") as HTMLButtonElement | null;
  if (!button) return;
  const block = button.closest(".md-code")?.querySelector("pre");
  if (!block) return;
  const code = block.querySelector("code") || block;
  const ok = await copyToClipboard(code.textContent || "");
  button.textContent = ok ? "已复制" : "复制失败";
  window.setTimeout(() => {
    if (button.isConnected) button.textContent = "复制代码";
  }, 1200);
}

async function refresh(): Promise<void> {
  await nextTick();
  decorate();
}

watch(html, refresh, { flush: "post" });
onMounted(refresh);
</script>

<template>
  <div ref="root" class="md-content" v-html="html" @click="onClick"></div>
</template>
