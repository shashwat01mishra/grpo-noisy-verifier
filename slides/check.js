// Layout and word-count measurement. Runs only when the page is opened with ?check (build_deck.py does this);
// it appends a JSON report in a pre element with id "check". The printed PDF does not run it.
(function () {
  if (!location.search.includes("check")) return;
  window.addEventListener("load", async () => {
    await document.fonts.ready;
    const out = [];
    for (const s of document.querySelectorAll(".slide")) {
      const sr = s.getBoundingClientRect();
      const foot = s.querySelector(".footer").getBoundingClientRect();
      const disc = s.querySelector(".disclosure");
      const limit = disc ? disc.getBoundingClientRect().top : foot.top;
      const body = s.querySelector(".body");
      const issues = [];
      if (getComputedStyle(body).overflow !== "visible" && body.scrollHeight > body.clientHeight + 1)
        issues.push("body overflows by " + (body.scrollHeight - body.clientHeight) + "px");
      for (const e of s.querySelectorAll(".body *, .title, .kicker, .disclosure")) {
        const r = e.getBoundingClientRect();
        if (!r.width && !r.height) continue;
        const tag = e.tagName + ":" + (e.textContent || "").trim().slice(0, 28);
        if (r.right > sr.right - 40 + 0.5 || r.left < sr.left + 40 - 0.5) issues.push("outside x " + tag);
        if (body.contains(e) && !e.closest(".disclosure") && r.bottom > limit - 6) issues.push("reaches footer/disclosure " + tag);
        if (e.classList.contains("disclosure") && r.bottom > foot.top - 4) issues.push("disclosure hits footer");
        const cs = getComputedStyle(e);
        if (cs.display !== "inline" && e.scrollWidth > e.clientWidth + 1) issues.push("h-overflow " + tag);
      }
      const t = s.querySelector(".title").getBoundingClientRect();
      const b = s.querySelector(".badge");
      if (b && b.getBoundingClientRect().left < t.right && b.getBoundingClientRect().bottom > t.top) issues.push("badge overlaps title");
      for (const im of s.querySelectorAll("img")) if (!im.complete || !im.naturalWidth) issues.push("image not loaded " + im.src);
      const c = s.cloneNode(true);
      c.querySelectorAll(".title,.kicker,.footer,.disclosure,.math,img,.figcap,.badge").forEach((x) => x.remove());
      const toks = (c.textContent || "").split(/\s+/).filter((x) => /[A-Za-z]/.test(x));
      out.push({ id: s.dataset.id, words: toks.length, issues: [...new Set(issues)].slice(0, 8) });
    }
    const pre = document.createElement("pre");
    pre.id = "check";
    pre.textContent = JSON.stringify(out);
    document.body.appendChild(pre);
  });
})();
