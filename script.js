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
