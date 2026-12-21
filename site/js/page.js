/** The theme button and the copy of the menu on small screens. Every page loads this. */
const root = document.documentElement;
const button = document.querySelector("[data-theme-button]");

function show() {
  const dark = root.dataset.theme === "dark";
  button.textContent = dark ? "Day" : "Night";
  button.setAttribute("aria-label", dark ? "Switch to the day theme" : "Switch to the night theme");
}
button.addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  try {
    localStorage.setItem("neuralforge-theme", root.dataset.theme);
  } catch {
    // private windows may refuse storage; the theme still changes for this visit
  }
  show();
  dispatchEvent(new Event("themechange"));
});
show();
