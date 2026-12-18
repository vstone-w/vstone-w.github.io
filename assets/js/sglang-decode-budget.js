(() => {
  const root = document.getElementById("decode-budget");
  if (!root) return;

  const target = 14735;
  const fields = [...root.querySelectorAll("input[data-key]")];
  const buttons = [...root.querySelectorAll("button[data-preset]")];
  const presets = {
    full: { batch: 304, length: 4, share: 100, step: 74 },
    partial: { batch: 270, length: 4, share: 90, step: 74 }
  };
  const result = (name) => root.querySelector('[data-result="' + name + '"]');
  const format = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

  function render() {
    const values = {};
    for (const input of fields) {
      const key = input.dataset.key;
      const value = input.valueAsNumber;
      values[key] = value;
      const text = key === "length" ? value.toFixed(1) : String(value);
      const label = text + (key === "share" ? "%" : key === "step" ? " ms" : "");
      input.previousElementSibling.textContent = label;
      input.setAttribute("aria-valuetext", label);
    }
    for (const button of buttons) {
      const preset = presets[button.dataset.preset];
      const selected = Object.keys(preset).every((k) => values[k] === preset[k]);
      button.setAttribute("aria-pressed", String(selected));
    }
    const { batch, length, share, step } = values;
    const work = 1000 * batch * length * (share / 100);
    const rate = work / step;
    const limit = work / target;
    const scale = Math.max(target * 1.5, rate * 1.05);
    root.style.setProperty("--marker", (100 * target / scale) + "%");
    root.style.setProperty("--achieved", (100 * rate / scale) + "%");
    root.dataset.met = String(rate >= target);
    result("rate").textContent = format.format(rate) + " token/s";
    result("limit").textContent = limit.toFixed(2) + " ms";
    const diff = Math.abs(step - limit);
    result("delta").textContent = diff < 0.005
      ? "当前步时与预算相差不足 0.005 ms"
      : "当前步时比预算" + (step > limit ? "长 " : "短 ") + diff.toFixed(2) + " ms";
  }

  for (const input of fields) {
    input.disabled = false;
    input.addEventListener("input", render);
  }
  for (const button of buttons) {
    button.addEventListener("click", () => {
      const preset = presets[button.dataset.preset];
      for (const input of fields) input.value = preset[input.dataset.key];
      render();
    });
  }
  root.querySelector(".budget-presets").hidden = false;
  render();
})();
