let nextId = 0;
let openDropdown;

export function themeSelect(select, labelText) {
  const id = `rudra-dropdown-${++nextId}`;
  const label = select.closest("label") || select.labels[0];
  const name = labelText || select.getAttribute("aria-label") || Array.from(label?.childNodes || [])
    .filter((child) => child !== select).map((child) => child.textContent).join("").trim();
  const wrapper = document.createElement("span");
  wrapper.className = "rudra-dropdown";
  const button = document.createElement("button");
  button.id = id;
  button.type = "button";
  button.className = "dropdown-trigger";
  button.setAttribute("role", "combobox");
  button.setAttribute("aria-controls", `${id}-options`);
  button.setAttribute("aria-expanded", "false");
  if (name) button.setAttribute("aria-label", name);
  for (const attribute of ["aria-labelledby", "aria-describedby"]) {
    if (select.hasAttribute(attribute)) button.setAttribute(attribute, select.getAttribute(attribute));
  }
  if (label) label.htmlFor = id;

  const list = document.createElement("span");
  list.id = `${id}-options`;
  list.className = "dropdown-options";
  list.hidden = true;
  list.setAttribute("role", "listbox");
  if (name) list.setAttribute("aria-label", name);
  select.after(wrapper);
  wrapper.append(select, button, list);
  select.hidden = true;
  let active = -1;
  let typed = "";
  let typedAt = 0;

  const disabled = (option) => option.disabled || Boolean(option.closest("optgroup:disabled"));
  const enabled = () => Array.from(select.options).flatMap((option, index) => disabled(option) || option.hidden ? [] : [index]);
  function highlight(index, scroll = true) {
    list.children[active]?.removeAttribute("data-active");
    active = index;
    const option = list.children[active];
    if (!option) {
      button.removeAttribute("aria-activedescendant");
      return;
    }
    option.dataset.active = "true";
    button.setAttribute("aria-activedescendant", option.id);
    if (scroll) option.scrollIntoView({block: "nearest"});
  }

  function sync() {
    button.textContent = select.selectedOptions[0]?.label || "Choose an option";
    button.disabled = select.matches(":disabled") || !enabled().length;
    if (select.required) button.setAttribute("aria-required", "true");
    else button.removeAttribute("aria-required");
    if (select.validity.valid) button.removeAttribute("aria-invalid");
    if (list.hidden) return;
    if (button.disabled) return close();
    list.replaceChildren(...Array.from(select.options, (option, index) => {
      const row = document.createElement("span");
      row.id = `${id}-option-${index}`;
      row.textContent = option.label;
      row.dataset.index = index;
      row.hidden = option.hidden;
      row.setAttribute("role", "option");
      row.setAttribute("aria-selected", String(option.selected));
      if (disabled(option)) row.setAttribute("aria-disabled", "true");
      return row;
    }));
    const choices = enabled();
    highlight(choices.includes(active) ? active : choices.includes(select.selectedIndex) ? select.selectedIndex : choices[0], false);
  }

  function close() {
    list.hidden = true;
    button.setAttribute("aria-expanded", "false");
    button.removeAttribute("aria-activedescendant");
    if (openDropdown === close) openDropdown = null;
    active = -1;
    typed = "";
  }

  function open() {
    openDropdown?.();
    openDropdown = close;
    const box = button.getBoundingClientRect();
    const below = document.documentElement.clientHeight - box.bottom;
    const above = box.top;
    const upward = below < 200 && above > below;
    list.classList.toggle("opens-up", upward);
    list.style.setProperty("--dropdown-height", `${Math.min(256, Math.max(48, (upward ? above : below) - 12))}px`);
    list.hidden = false;
    button.setAttribute("aria-expanded", "true");
    sync();
    highlight(active);
  }

  function choose(index) {
    if (!enabled().includes(index)) return;
    close();
    if (select.selectedIndex === index) return;
    select.selectedIndex = index;
    for (const type of ["input", "change"]) select.dispatchEvent(new Event(type, {bubbles: true}));
  }

  button.addEventListener("click", () => list.hidden ? open() : close());
  button.addEventListener("blur", close);
  list.addEventListener("mousedown", (event) => event.preventDefault());
  list.addEventListener("click", (event) => {
    event.preventDefault();
    const row = event.target.closest("[data-index]");
    if (row) {
      button.focus({preventScroll: true});
      choose(Number(row.dataset.index));
    }
  });
  button.addEventListener("keydown", (event) => {
    const {key} = event;
    if (key === "Escape" && !list.hidden) {
      event.preventDefault();
      event.stopPropagation();
      close();
    } else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(key)) {
      event.preventDefault();
      const wasClosed = list.hidden;
      if (wasClosed) open();
      const choices = enabled();
      const position = choices.indexOf(active);
      if (key === "Home") highlight(choices[0]);
      else if (key === "End") highlight(choices.at(-1));
      else if (!wasClosed) highlight(choices[Math.max(0, Math.min(choices.length - 1, position + (key === "ArrowDown" ? 1 : -1)))]);
    } else if ((key === "Enter" || key === " ") && !list.hidden) {
      event.preventDefault();
      choose(active);
    } else if (key.length === 1 && key !== " " && !event.ctrlKey && !event.altKey && !event.metaKey) {
      event.preventDefault();
      if (list.hidden) open();
      const character = key.toLocaleLowerCase();
      typed = performance.now() - typedAt > 700 ? character : typed + character;
      typedAt = performance.now();
      const repeated = Array.from(typed).every((letter) => letter === character);
      const choices = enabled();
      const pivot = choices.indexOf(active) + 1;
      const search = repeated ? choices.slice(pivot).concat(choices.slice(0, pivot)) : choices;
      const found = search.find((index) => select.options[index].label.toLocaleLowerCase().startsWith(repeated ? character : typed));
      if (found !== undefined) highlight(found);
    }
  });
  select.addEventListener("input", sync);
  select.addEventListener("change", sync);
  select.addEventListener("invalid", (event) => {
    event.preventDefault();
    button.setAttribute("aria-invalid", "true");
    button.focus();
  });
  select.form?.addEventListener("reset", () => queueMicrotask(sync));
  new MutationObserver(sync).observe(select, {attributes: true, childList: true, characterData: true, subtree: true});
  sync();
  return sync;
}

document.addEventListener("pointerdown", (event) => {
  if (!event.target.closest(".rudra-dropdown")) openDropdown?.();
});
