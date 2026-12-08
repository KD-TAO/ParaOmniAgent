"use strict";

const figure_dialog = document.querySelector("#figure-dialog");
const dialog_figure = document.querySelector("#dialog-figure");
const dialog_title = document.querySelector("#dialog-title");
const dialog_image = document.querySelector(".dialog-image");
const zoom_button = document.querySelector("#zoom-figure");

for (const figure_link of document.querySelectorAll(".figure-link")) {
  figure_link.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) {
      return;
    } else {
      event.preventDefault();
      dialog_figure.src = figure_link.href;
      dialog_figure.alt = figure_link.querySelector("img").alt;
      dialog_title.textContent = figure_link.dataset.figureTitle;
      dialog_image.classList.remove("is-zoomed");
      zoom_button.setAttribute("aria-pressed", "false");
      zoom_button.textContent = "Zoom in";
      figure_dialog.showModal();
      dialog_image.scrollTo(0, 0);
    }
  });
}

zoom_button.addEventListener("click", () => {
  const is_zoomed = dialog_image.classList.toggle("is-zoomed");
  zoom_button.setAttribute("aria-pressed", String(is_zoomed));
  zoom_button.textContent = is_zoomed ? "Fit to window" : "Zoom in";
});

document.querySelector("#close-figure").addEventListener("click", () => {
  figure_dialog.close();
});

const copy_button = document.querySelector("#copy-bibtex");
const bibtex_code = document.querySelector("#bibtex-code");
if (copy_button && bibtex_code) {
  let copy_timer = null;
  copy_button.addEventListener("click", async () => {
    const text = bibtex_code.textContent;
    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      const helper = document.createElement("textarea");
      helper.value = text;
      helper.setAttribute("readonly", "");
      helper.style.position = "fixed";
      helper.style.opacity = "0";
      document.body.appendChild(helper);
      helper.select();
      copied = document.execCommand("copy");
      document.body.removeChild(helper);
    }
    copy_button.textContent = copied ? "Copied" : "Copy failed";
    copy_button.dataset.copied = copied ? "true" : "false";
    clearTimeout(copy_timer);
    copy_timer = setTimeout(() => {
      copy_button.textContent = "Copy";
      delete copy_button.dataset.copied;
    }, 1800);
  });
}

const navigation_links = [...document.querySelectorAll(".nav-links a")];
const navigation_sections = navigation_links.map((link) => document.querySelector(link.hash));
let navigation_frame = null;

function update_navigation() {
  const header_bottom = document.querySelector(".site-header").getBoundingClientRect().bottom;
  let current_index = -1;
  for (const [index, section] of navigation_sections.entries()) {
    const bounds = section.getBoundingClientRect();
    if (bounds.top <= header_bottom + 100 && bounds.bottom > header_bottom + 100) {
      current_index = index;
    }
  }
  for (const [index, link] of navigation_links.entries()) {
    if (index === current_index) {
      link.setAttribute("aria-current", "location");
    } else {
      link.removeAttribute("aria-current");
    }
  }
  navigation_frame = null;
}

function schedule_navigation() {
  if (navigation_frame === null) {
    navigation_frame = requestAnimationFrame(update_navigation);
  }
}

window.addEventListener("scroll", schedule_navigation, { passive: true });
window.addEventListener("resize", schedule_navigation);
update_navigation();

const reduced_motion = window.matchMedia("(prefers-reduced-motion: reduce)");
const entry_animations = new Set();

function animate_entry(element) {
  if (reduced_motion.matches || !element.animate) {
    return;
  }
  const animation = element.animate(
    [{ opacity: .65, transform: "translateY(12px)" }, { opacity: 1, transform: "none" }],
    { duration: 500, easing: "cubic-bezier(.22, 1, .36, 1)" }
  );
  entry_animations.add(animation);
  animation.addEventListener("finish", () => entry_animations.delete(animation), { once: true });
}

if ("IntersectionObserver" in window) {
  const entry_observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        animate_entry(entry.target);
        entry_observer.unobserve(entry.target);
      }
    }
  }, { rootMargin: "0px 0px -32px 0px", threshold: 0 });

  for (const element of document.querySelectorAll(
    ".hero, .teaser, .demo-video, .section-label, .section-heading, .motivation-heading, " +
    ".motivation-arguments article, .method-pair > div, .result-group, .token-highlights, " +
    ".token-figures figure, .citation-section"
  )) {
    entry_observer.observe(element);
  }
}

reduced_motion.addEventListener("change", () => {
  if (reduced_motion.matches) {
    for (const animation of entry_animations) {
      animation.cancel();
    }
    entry_animations.clear();
  }
});
