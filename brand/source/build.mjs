// node build.mjs <folder with node_modules/playwright-core> : makes the pictures in the folder above from kit.html
import { createRequire } from "module"; import fs from "fs"; import path from "path"; import { execFileSync } from "child_process";
const here = import.meta.dirname, out = path.dirname(here); const { chromium } = createRequire(path.resolve(process.argv[2] ?? here) + "/")("playwright-core");
const b = await chromium.launch({ channel: "chrome", args: ["--allow-file-access-from-files"] }), p = await b.newPage({ viewport: { width: 1920, height: 1920 } });
p.on("pageerror", (e) => { console.error(e.message); process.exitCode = 1; });
await p.goto("file://" + here + "/kit.html");
await p.evaluate((r) => { window.ROOMS = r; }, Object.fromEntries(["upset", "tea"].map((n) => [n, fs.readFileSync(`${here}/${n}.svg`, "utf8").replace(/viewBox="[^"]*"/, 'viewBox="750 -290 960 1280"')])));
await p.addScriptTag({ path: here + "/kit.js" }); await p.evaluate(async () => { await Promise.all([...document.fonts].map((f) => f.load())); await document.fonts.ready; });
const over = await p.evaluate(() => [...document.querySelectorAll(".art h2,.art h3,.art p,.art b,.art span")].filter((e) => { const r = document.createRange(); r.selectNodeContents(e); const a = r.getBoundingClientRect(), s = e.closest(".art").getBoundingClientRect(); return a.left < s.left || a.right > s.right || a.bottom > s.bottom || a.top < s.top; }).map((e) => e.closest(".art").dataset.name + ": " + e.textContent));
if (over.length) { console.error("text leaves the picture:", over); process.exitCode = 1; }
for (const a of await p.locator(".art").all()) { const n = await a.getAttribute("data-name"), f = `${out}/${n}.png`; if (n == "preview") await a.evaluate((e, out) => Promise.all([...e.querySelectorAll("img")].map((i) => { i.src = "file://" + out + "/" + i.dataset.src + "?" + Date.now(); return i.decode(); })), out); fs.mkdirSync(path.dirname(f), { recursive: true }); await a.screenshot({ path: f, omitBackground: true }); }
for (const a of await p.locator('.art[data-name^="logo/"]').all()) { // the logo as outlines, for print and any size
  const n = await a.getAttribute("data-name"), r = await a.boundingBox(); const q = await b.newPage(); await q.goto("file://" + here + "/kit.html"); await q.evaluate((h) => (document.body.innerHTML = h), await a.evaluate((e) => e.outerHTML)); await q.evaluate(() => document.fonts.ready);
  await q.pdf({ path: "/tmp/mm-logo.pdf", width: r.width + "px", height: r.height + "px", printBackground: true, pageRanges: "1" }); execFileSync("pdftocairo", ["-svg", "/tmp/mm-logo.pdf", `${out}/${n}.svg`]); await q.close(); }
fs.rmSync("/tmp/mm-logo.pdf", { force: true }); await b.close();
