// Sticky scroll for streaming / growing panels: follow the bottom while new content arrives, until
// the user scrolls up. Scrolling back to the bottom resumes following.
import { nextTick, ref, watch } from "vue";

export function useStickyScroll(
  el: { value: HTMLElement | null },
  content: () => unknown,
) {
  const follow = ref(true);

  const nearBottom = (): boolean => {
    const node = el.value;
    if (!node) return true;
    return node.scrollHeight - node.scrollTop - node.clientHeight <= 8;
  };

  const scrollToBottom = async (): Promise<void> => {
    await nextTick();
    const node = el.value;
    if (node) node.scrollTop = node.scrollHeight;
  };

  const onScroll = (): void => {
    follow.value = nearBottom();
  };

  const resume = (): void => {
    follow.value = true;
    void scrollToBottom();
  };

  watch(content, () => {
    if (follow.value) void scrollToBottom();
  }, { flush: "post" });

  return { follow, onScroll, scrollToBottom, resume };
}
