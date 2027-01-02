"use strict";
// A URL can be shared in either language, including when opened from file://.
const query = new URLSearchParams(location.search);
let zh =
  query.get("lang") === "zh" ||
  (!query.has("lang") && navigator.language.startsWith("zh"));
const t = (en, cn) => (zh ? cn : en);
const dark = matchMedia("(prefers-color-scheme: dark)");
const root = document.documentElement;
root.lang = t("en", "zh-CN");
function localize() {
  root.lang = t("en", "zh-CN");
  document.querySelectorAll("[data-zh-label]").forEach((n) => {
    n.dataset.enLabel ??= n.getAttribute("aria-label");
    n.setAttribute("aria-label", t(n.dataset.enLabel, n.dataset.zhLabel));
  });
  document.querySelectorAll("a[data-local]").forEach((a) => {
    a.dataset.base ??= a.getAttribute("href");
    a.setAttribute("href", a.dataset.base + "?lang=" + t("en", "zh"));
  });
  const locale = t("en", "zh");
  document.getElementById("night").srcset =
    `assets/structure-${locale}-night.webp`;
  document.getElementById("day").src = `assets/structure-${locale}-day.webp`;
}
function remember(values) {
  const url = new URL(location.href);
  for (const [key, value] of Object.entries(values)) {
    if (value === null) url.searchParams.delete(key);
    else url.searchParams.set(key, value);
  }
  if (location.protocol === "file:") return;
  try {
    history.replaceState(null, "", url);
  } catch {
    /* restricted storage */
  }
}
function startLocale(update) {
  localize();
  document.getElementById("language").onclick = () => {
    zh = !zh;
    remember({ lang: t("en", "zh") });
    localize();
    update();
  };
}
