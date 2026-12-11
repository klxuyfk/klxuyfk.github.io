// Build the contact address in the browser, so the page source holds no plain address.
// data-m: the address reversed, each character code shifted by 7, joined by dots.
// Without JavaScript the reader sees the hand-decodable text that the page contains.
document$.subscribe(({ body }) => {
  body.querySelectorAll(".contact-mail[data-m]").forEach((el) => {
    const addr = el.dataset.m.split(".").map((n) => String.fromCharCode(Number(n) - 7))
      .reverse().join("");
    const a = document.createElement("a");
    a.href = "mailto:" + addr;
    a.textContent = addr;
    el.replaceChildren(a);
  });
});
