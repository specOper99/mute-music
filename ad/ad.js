// Everything on screen is a pure function of the time t (seconds): draw(t).
// "Music" is only ever drawn (coral threads and notes); there is none in the sound.
const $ = (q) => document.querySelector(q), $$ = (q) => [...document.querySelectorAll(q)];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), lerp = (a, b, p) => a + (b - a) * p;
const io = (x) => (x < 0.5 ? 4 * x * x * x : 1 - (2 - 2 * x) ** 3 / 2), out = (x) => 1 - (1 - x) ** 3;
const back = (x) => 1 + 2.4 * (x - 1) ** 3 + 1.4 * (x - 1) ** 2;
const ramp = (t, a, b, e = io) => e(clamp((t - a) / (b - a)));
const rnd = (i, s = 0) => { const v = Math.sin(i * 127.1 + s * 311.7 + 1.3) * 43758.5453; return v - Math.floor(v); };
// keyed values: [[time, value or [x, y]], ...]
const K = (t, ks, e = io) => {
  if (t <= ks[0][0]) return ks[0][1];
  for (let i = 1; i < ks.length; i++) if (t < ks[i][0]) {
    const p = ramp(t, ks[i - 1][0], ks[i][0], e), a = ks[i - 1][1], b = ks[i][1];
    return Array.isArray(a) ? a.map((v, j) => lerp(v, b[j], p)) : lerp(a, b, p);
  }
  return ks.at(-1)[1];
};
const css = (el, o) => Object.assign(el.style, o), show = (el, a) => css(el, { opacity: a, visibility: a > 0.002 ? "visible" : "hidden" });
const attr = (el, k, v) => el.setAttribute(k, v);
// ---- the four versions: wide or upright, English or Arabic
const AR = document.documentElement.lang == "ar", TALL = document.documentElement.classList.contains("tall");
const W = TALL ? 1080 : 1920, HT = TALL ? 1920 : 1080;
const L = TALL
  ? { man: [540, 1374], s: 1.2, web: [540, 950], lid: [0.69, 0.39], tangle: 0.93, lines: 790, talk: [110, 970, 925], app: 1410, bars: [30, 1050, 1410], notes: [[0.12, 0.76, 980, 560], 0.74, [0.06, 0.88, 1700, 330]],
      power: [540, 890], dl: [330, -430], calm: [320, 760, 700, 46], mark: [540, 590, 9.4] }
  : { man: [AR ? 690 : 1230, 745], s: 1, web: [960, 470], lid: [0.36, 0.36], tangle: 1, lines: 470, talk: AR ? [710, 1650, 540] : [270, 1210, 540], app: 480, bars: [40, 1880, 510], notes: [[0.13, 0.74, 560, 480], 1, null],
      power: [960, 510], dl: [AR ? -560 : 560, -340], calm: AR ? [1030, 1630, 716, 62] : [290, 890, 716, 62], mark: [960, 300, 7.2] };
const at = (x, y) => [L.man[0] + (x - 1230) * L.s, L.man[1] + (y - 745) * L.s]; // from the room to the picture
if (AR) $$("[data-ar]").forEach((e) => (e.textContent = e.dataset.ar));
if (TALL) $("#e4").innerHTML = $("#e4").textContent.replace(". ", ".<br>");
if (AR) attr($("#news"), "x", 916);
$$("canvas").forEach((c) => { c.width = W; c.height = HT; });
attr($("#room"), "viewBox", `0 0 ${W} ${HT}`);
$$(".tab").forEach((e, i) => (e.style.insetInlineStart = 110 + i * (TALL ? 204 : 260) + "px"));
const PLANT = TALL ? "translate(834 850) scale(.8)" : `translate(${AR ? 2330 : 130} 850)`;
attr($("#plant"), "transform", PLANT); attr($("#lamp"), "transform", TALL ? "translate(-128 -392)" : AR ? "translate(-1030 0)" : ""); attr($("#shelf"), "transform", AR ? "translate(-1030 0)" : "");
if (TALL) $("#shelf").remove(); else $("#inlay").remove();
const CORAL = ["#e2734f", "#ffb596", "#f08e6a", "#fbd9bf"], END = 44;

// ---- the faceless speakers on the pages
const who = (x, y, s, robe, cap) => `<g transform="translate(${x} ${y}) scale(${s})"><path d="M-172 220V60C-176-120-178-208-118-246C-82-266-40-270 0-270C40-270 82-266 118-246C178-208 176-120 172 60V220Z" fill="${robe}"/><path d="M-34-272 0-196 34-272Z" fill="#fff7ec"/><g class="nod"><path d="M-34-330H34V-262Q0-232-34-262Z" fill="#b97b58"/><path d="M-78-410C-78-500 78-500 78-410V-370C78-310 40-284 0-284C-40-284-78-310-78-370Z" fill="#cf9069"/><path d="M-79-408C-74-372-62-362-46-358C-22-368 22-368 46-358C62-362 74-372 79-408C84-330 62-250 0-244C-62-250-84-330-79-408Z" fill="${cap ? "#6d625c" : "#2b1f1a"}"/>${cap ? '<path d="M-92-420C-112-540 112-540 92-420C40-446-40-446-92-420Z" fill="#fff7ec"/><path d="M-90-440C-40-500 40-480 92-452M-84-480C-30-520 50-510 86-484" fill="none" stroke="#e3cdb6" stroke-width="7"/>' : '<path d="M-82-404C-98-520 98-520 82-404C74-440 40-452 0-452C-40-452-74-440-82-404Z" fill="#2b1f1a"/>'}</g></g>`;
$$(".who")[0].innerHTML = who(480, 440, 0.78, "#2a6f67", true);
$$(".who")[1].innerHTML = who(290, 450, 0.82, "#33505c", false);
const nods = $$(".nod"), pages = $$(".page"), tabs = $$(".tab");
pages.slice(0, 3).forEach((p, n) => { for (let i = 0; i < 4; i++) {
  const d = document.createElement("div"); d.className = "side"; d.style.cssText = `--i:${i};--c:${i % 2};--r:${i >> 1}`;
  d.innerHTML = `<b style="background:${["#2a8c80", "#e9b692", "#16323c", "#e2734f", "#7aa08c"][(i + n * 2) % 5]}"></b><u style="top:22px;width:${150 + 50 * rnd(i, n)}px"></u><u style="top:52px;width:${90 + 80 * rnd(i, n + 5)}px"></u>`;
  p.append(d);
} });
$("#stars").innerHTML = Array.from({ length: 34 }, (_, i) => [940 + 580 * rnd(i, 1), 90 + 380 * rnd(i, 2), 1.5 + 2.4 * rnd(i, 3)]).filter(([x, y]) => Math.hypot(x - 1462, y - 310) > 100).map(([x, y, r]) => `<circle cx="${x}" cy="${y}" r="${r}"/>`).join("");
const caps = $$(".cap,.sub").map((el) => {
  if (el.className != "sub") el.innerHTML = el.textContent.split(" ").map((w) => `<span>${w}</span>`).join(" ");
  return { el, a: +el.dataset.in, b: +el.dataset.out, words: [...el.children] };
});

// ---- him
function arm(id, sx, sy, hx, hy, side, low = 0) { // two bones, the elbow points outward
  const A = 150, B = 142, d = Math.min(Math.hypot(hx - sx, hy - sy), A + B - 2), u = Math.atan2(hy - sy, hx - sx);
  const a = Math.acos(clamp((A * A + d * d - B * B) / (2 * A * d), -1, 1)), c = [u + a, u - a].map((v) => [sx + A * Math.cos(v), sy + A * Math.sin(v)]);
  let [ex, ey] = (c[0][0] - c[1][0]) * side > 0 ? c[0] : c[1]; ex = lerp(ex, side * 214, low); ey = lerp(ey, -196, low); const k = 26 / Math.hypot(hx - ex, hy - ey);
  const path = `M${sx} ${sy}L${ex} ${ey}L${lerp(hx, ex, k)} ${lerp(hy, ey, k)}`;
  attr($("#arm" + id), "d", path); attr($("#arm" + id + "2"), "d", path);
  attr($("#hand" + id), "transform", `translate(${hx} ${hy}) rotate(${(Math.atan2(hy - ey, hx - ex) * 180) / Math.PI + 90})`);
}
function man(t) {
  const key = [-92, -38], ear = [-90, -380], cup = [-285, -38], mouth = [-26, -322];
  // he drinks with his right hand, which is on the left of the picture
  let L = K(t, [[0.5, cup], [1.5, key], [13.9, key], [14.5, ear], [17.5, ear], [18.2, key], [31.3, key], [32.0, cup], [32.25, cup], [33.1, mouth], [34.5, mouth], [35.4, cup], [35.7, cup], [36.5, key]]);
  let R = K(t, [[14.05, key], [14.65, ear], [17.65, ear], [18.35, key]]).slice(); R[0] = -R[0]; L = L.slice();
  const typing = ramp(t, 1.5, 1.9) * (1 - ramp(t, 4.2, 4.5)) + ramp(t, 18.4, 18.7) * (1 - ramp(t, 20, 20.3));
  L[1] += typing * 7 * Math.sin(t * 17); R[1] += typing * 7 * Math.sin(t * 14 + 2);
  const shake = ramp(t, 14.8, 15.1) * (1 - ramp(t, 16.5, 17.1)), calm = ramp(t, 30, 31.5), breath = Math.sin(t * (1.5 + 0)) * 2.5;
  const rot = K(t, [[0, -4], [1.4, -4], [2.6, 3], [4.2, 0], [13.6, 0], [14.5, 7], [17.2, 5], [17.9, -2], [30.2, 0], [31.2, 4], [32.9, 4], [33.5, -7], [34.2, -7], [35, 3], [36, 5]]) + shake * 8 * Math.sin(t * 9.5) + calm * 1.6 * Math.sin(t * 1.1);
  const hy = K(t, [[0, 4], [13.8, 2], [14.6, 26], [17.2, 30], [17.8, -8], [18.6, 6], [30, 2], [31.4, -2]]) + breath * 0.6 + calm * 5 * Math.max(0, Math.sin((t - 35) * 2.6)) * ramp(t, 35, 35.3);
  const up = K(t, [[13.9, 0], [14.6, -14], [17.3, -14], [18, 0]]) + breath, hx = shake * 9 * Math.sin(t * 9.5 - 0.4);
  attr($("#torsoG"), "transform", `translate(0 ${up}) rotate(${shake * 1.3 * Math.sin(t * 9.5 - 0.8)})`);
  attr($("#headG"), "transform", `translate(${hx} ${hy + up * 0.4}) rotate(${rot} 0 -300)`);
  const ears = clamp((-200 - L[1]) / 120), earR = clamp((-200 - R[1]) / 120), sip = t > 31 ? 0 : 1;
  arm("L", -128, -222 + up, L[0] + hx * ears * sip, L[1] + (hy - 4) * ears * sip, -1, t > 31 ? clamp((-60 - L[1]) / 160) : 0);
  arm("R", 128, -222 + up, R[0] + hx * earR, R[1] + (hy - 4) * earR, 1);
  const held = (t < 0.5) || (t > 32.1 && t < 35.5), gx = held ? L[0] + 6 : -285, gy = held ? L[1] + 38 : 4;
  const tilt = K(t, [[32.9, 0], [33.5, 38], [34.2, 38], [34.8, 0]]);
  attr($("#glass"), "transform", `translate(${1230 + gx} ${850 + gy}) rotate(${tilt} 0 -40)`);
  const s = held ? 0 : 0.5, [p1, p2] = $("#steam").children;
  $("#steam").style.opacity = s * (t < 1 ? ramp(t, 0.5, 1) : t > 35.5 ? ramp(t, 35.5, 36) : 1);
  [p1, p2].forEach((p, i) => { let d = ""; for (let y = 0; y <= 90; y += 10) d += (d ? "L" : "M") + (935 + i * 22 + Math.sin(y / 17 - t * 2.4 + i * 2) * y * 0.13) + " " + (764 - y); attr(p, "d", d); p.style.opacity = 0.5 + 0.3 * Math.sin(t * 1.3 + i * 2); });
}

// ---- threads, notes and voice
const cx = { back: $("#back").getContext("2d"), front: $("#front").getContext("2d") };
function stroke(c, pts, i, alpha, w = 1) {
  c.beginPath(); pts.forEach((p, k) => (k ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])));
  c.globalAlpha = alpha * (0.45 + 0.5 * rnd(i, 9)); c.strokeStyle = CORAL[i % 4]; c.lineWidth = (1.6 + 4 * rnd(i, 8) ** 2) * w; c.stroke();
}
function ribbons(c, t, cy, amp, alpha, fall = 0) { // the tangle of the web page, across the whole picture
  if (amp < 0.01 || alpha < 0.01) return;
  for (let i = 0; i < 30; i++) {
    const a = rnd(i, 1), b = rnd(i, 2), q = clamp(fall * (1.35 - 0.35 * a)), pts = [];
    for (let x = -20; x <= W + 20; x += TALL ? 12 : 20) {
      const e = Math.sin(Math.PI * clamp(x / W)) ** 0.9, u = x / W;
      const y = Math.sin(u * (7 + 11 * a) + t * (1.1 + b) + i) * 0.6 + Math.sin(u * (17 + 13 * b) - t * (1.5 + a) + i * 2.1) * 0.4;
      pts.push([x, cy + y * e * amp * (110 + 230 * rnd(i, 3)) * (1 - 0.75 * q) + q * q * (420 + 380 * b) * (0.6 + 0.4 * Math.sin(u * 3 + i))]);
    }
    stroke(c, pts, i, alpha * (1 - q) ** 1.2);
  }
}
function tangle(c, t, grow, alpha, loose) { // wound round him
  if (grow < 0.005 || alpha < 0.01) return;
  for (let i = 0; i < 17; i++) {
    const a = rnd(i, 4), b = rnd(i, 5), dir = i % 2 ? 1 : -1, pts = [], g = clamp(grow * 1.4 - 0.4 * a), R = i % 8 ? 245 + 130 * b : 150;
    for (let k = 0; k <= 320 * g; k++) {
      const u = k / 320, f = clamp(u * 8), an = a * 6.28 + dir * (u * (2.2 + 2.6 * b) * 6.28 + t * (0.35 + 0.3 * a));
      const r = R * clamp(u * 7) * (1 + 0.2 * Math.sin(u * 13 + i + t * 1.7)) * (1 + loose * 0.3);
      const q = L.tangle; pts.push(at(lerp(1230, 1230 + 24 * Math.sin(i), f) + Math.cos(an) * r * 1.2 * q * f, lerp(740, 468, f) + Math.sin(an + 0.5 * Math.sin(i)) * r * 0.95 * f));
    }
    if (pts.length > 1) stroke(c, pts, i, alpha, 1.15);
  }
}
function glyph(c, x, y, s, r, i, alpha) {
  if (alpha < 0.01) return;
  c.save(); c.translate(x, y); c.rotate(r); c.scale(s, s); c.globalAlpha = alpha; c.fillStyle = c.strokeStyle = CORAL[i % 3]; c.lineWidth = 3.2; c.lineCap = "round";
  const head = (hx, hy) => { c.beginPath(); c.ellipse(hx, hy, 7, 5.2, -0.4, 0, 7); c.fill(); };
  const stem = (...p) => { c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(p[2], p[3]); c.stroke(); };
  if (i % 2) { head(-10, 14); head(12, 10); stem(-4, 13, -4, -16); stem(18, 9, 18, -20); c.beginPath(); c.moveTo(-5, -17); c.lineTo(19, -22); c.lineTo(19, -13); c.lineTo(-5, -8); c.fill(); }
  else { head(0, 14); stem(6, 13, 6, -18); c.beginPath(); c.moveTo(6, -18); c.quadraticCurveTo(10, -8, 18, -4); c.quadraticCurveTo(17, 2, 14, 6); c.stroke(); }
  c.restore();
}
// from, to, how many, room or page, when it ends, does it fall
const FLOCKS = [[6.6, 8.4, 16, 0, 8.4, 0], [9.1, 10.8, 20, 0, 10.8, 0], [11.1, 13.2, 34, 0, 13.1, 0], [13.5, 17.4, 44, 1, 19.5, 0], [24.3, 26.7, 26, 2, 26.7, 1]];
function notes(c, t) {
  FLOCKS.forEach(([a, b, n, mode, end, fall], f) => { for (let i = 0; i < n; i++) {
    const r = (s) => rnd(i + f * 50, s), born = a + ((b - a) * i) / n, T = fall ? Math.min(t, end) : t, age = T - born, life = 3.4;
    if (age < 0 || age > life) continue;
    let x, y; const p = age / life;
    if (mode == 1) { const an = -Math.PI * (0.02 + 0.96 * r(1)), d = 620 * out(p) * (0.6 + 0.6 * r(2)); const k = L.notes[1]; [x, y] = at(1230 + Math.cos(an) * d * 1.15 * k + 20 * Math.sin(age * 3 + i), 700 + Math.sin(an) * d * (k + 1) / 2 + 14 * Math.sin(age * 4 + i)); }
    else { const s = (i * 0.618 + 0.11 * f) % 1; const n = mode && TALL ? L.notes[2] : L.notes[0]; x = (mode && !TALL ? [60, 1420][i % 2] + 440 * s : (n[0] + n[1] * s) * W) + 30 * Math.sin(age * 2.2 + i); y = (mode && !TALL ? 800 : n[2]) - n[3] * p * (0.6 + 0.6 * r(2)); }
    let al = clamp(age * 4) * clamp((1 - p) * 3), rot = 0.3 * Math.sin(age * 2.5 + i);
    const dt = t - end;
    if (dt > 0) { if (fall) { y += 620 * dt * dt + 40 * dt; rot += dt * (r(4) - 0.5) * 4; al *= 1 - clamp(dt / 1.1); } else al *= 1 - clamp(dt / 0.35); }
    glyph(c, x, y, (1.3 + 1.5 * r(3)) * back(clamp(age * 2.4)), rot, i, al);
  } });
}
function word(k) { const w = Math.floor(k / 8), j = ((k % 8) + 8) % 8; return rnd(w, 6) > 0.28 && j < 7 ? Math.sin((Math.PI * (j + 0.6)) / 7) * (0.35 + 0.65 * rnd(k, 7)) : 0; }
function voice(c, t, x0, x1, cy, h, alpha, collect = 0) { // the voice: cream bars, like on the web page
  if (alpha < 0.01) return;
  const gap = 20, off = t * 70, k0 = Math.ceil((x0 + off) / gap), k1 = Math.floor((x1 + off) / gap), mid = (x0 + x1) / 2;
  c.fillStyle = "#fbeee0";
  for (let k = k0; k <= k1; k++) {
    const x = k * gap - off, e = clamp(Math.min(x - x0, x1 - x) / 160), H = Math.max(3.2, word(k) * h * (0.8 + 0.2 * Math.sin(t * 9 + k)));
    c.globalAlpha = alpha * e * (1 - collect); const X = lerp(AR ? x0 + x1 - x : x, mid, collect * 0.9); // Arabic is written the other way
    c.beginPath(); c.roundRect(X - 3.4, cy - H, 6.8, 2 * H, 3.4); c.fill();
  }
}

// ---- pointer
const CUR0 = [[5.4, [1330, 760]], [6.3, [1180, 640]], [7.5, [1180, 640]], [8.25, [700, 78]], [9.8, [760, 90]], [10.65, [960, 78]], [11.3, [1000, 300]], [11.9, [1240, 560]], [12.15, [1120, 520]], [12.35, [1270, 600]], [12.55, [1130, 540]], [12.8, [1260, 590]], [20.3, [1380, 800]], [21.0, [1380, 800]], [22.0, [880, 560]], [24.4, [900, 640]], [24.9, [1420, 600]], [25.8, [985, 535]], [26.75, [985, 535]], [27.5, [1480, 760]]];
const UP = [[5.4, [760, 1250]], [6.3, [640, 1080]], [7.5, [640, 1080]], [8.25, [470, 428]], [9.8, [520, 470]], [10.65, [674, 428]], [11.3, [700, 800]], [11.9, [840, 1180]], [12.15, [720, 1140]], [12.35, [870, 1220]], [12.55, [730, 1160]], [12.8, [860, 1210]], [20.3, [800, 1360]], [21.0, [800, 1360]], [22.0, [411, 952]], [24.4, [470, 1000]], [24.9, [860, 980]], [25.8, [565, 915]], [26.75, [565, 915]], [27.5, [930, 1340]]];
// in Arabic the windows are the other way round; only the round switch and the button of the web page are not
const CUR = (TALL ? UP : CUR0).map(([t, [x, y]]) => [t, !AR ? [x, y] : t == 22.0 ? (TALL ? [627, 945] : [1025, 566]) : t == 25.8 || t == 26.75 ? [x, y] : [W - x - 12, y]]);
const CLICKS = [8.35, 10.75, 22.15, 25.95];
const ICON = [[8, 3], [13, 7], [18, 4], [23, 2]];

function draw(t) {
  // the room, and the laptop that turns round to show its screen
  const p = K(t, [[4.6, 0], [5.5, 1], [13, 1], [13.85, 0], [19.5, 0], [20.4, 1], [29.6, 1], [30.5, 0]]), still = 1 + 0.035 * K(t, [[0, 0], [5, 1], [13, 0], [19.5, 1], [30, 1], [37.5, 0]], (x) => x);
  const z = L.s * still * (1 + 0.55 * p);
  attr($("#cam"), "transform", `translate(${L.man}) scale(${z}) translate(-1230 -745)`);
  const night = ramp(t, 20, 29); show($("#nightsky"), night); $("#lampglow").style.opacity = 0.25 + 0.75 * night + 0.03 * Math.sin(t * 3.1);
  attr($("#city"), "fill", "#145a53"); $("#screenglow").style.opacity = 0.8;
  attr($("#leaves"), "transform", `rotate(${1.6 * Math.sin(t * 0.9)} 0 -90)`);
  [...$("#stars").children].forEach((s, i) => (s.style.opacity = 0.55 + 0.45 * Math.sin(t * 1.4 + i * 2)));
  attr($("#lid"), "transform", `translate(1230 0) scale(${Math.max(0.001, 1 - clamp(p / 0.35))} 1) translate(-1230 0)`);
  man(t);
  $("#dim").style.opacity = 0.72 * p + 0.28 * ramp(t, 14, 15.5) * (1 - ramp(t, 17.4, 18.6));

  // the browser
  const q = clamp((p - 0.35) / 0.65), b = $("#browser"), shake = ramp(t, 11.9, 12.2) * (1 - ramp(t, 12.9, 13.1));
  show(b, q > 0 ? 1 : 0);
  b.style.transform = `translate(${lerp(L.man[0] - L.web[0], 0, q) + shake * 5 * Math.sin(t * 41)}px,${lerp(L.man[1] - L.web[1], 0, q) + shake * 4 * Math.sin(t * 53)}px) perspective(2200px) rotateY(${lerp(AR ? -88 : 88, 0, q)}deg) scale(${lerp(L.lid[0], 1, q)},${lerp(L.lid[1], 1, q)})`;
  const pg = t < 8.4 ? 0 : t < 10.8 ? 1 : t < 16 ? 2 : 3;
  pages.forEach((e, i) => { show(e, i == pg ? 1 : 0); });
  tabs.forEach((e, i) => { e.classList.toggle("on", i == pg); show(e, i < 3 || t > 16 ? 1 : 0); });
  $("#url").textContent = ["lessons.example/patience", "news.example/today", "films.example/the-river", "specoper99.github.io/mute-music"][pg];
  nods.forEach((n, i) => attr(n, "transform", `rotate(${3 * Math.sin(t * 2.3 + i) + 1.5 * Math.sin(t * 5.1)} 0 -300)`));
  let d = "M0 470"; for (let x = 0; x <= 960; x += 40) d += `L${x} ${462 + 8 * Math.sin(x / 60 + t * 2)}`; attr($("#river"), "d", d + "V540H0Z");
  show($("#dl"), ramp(t, 22.25, 22.5)); $("#dl").style.transform = `scale(${lerp(0.7, 1, ramp(t, 22.25, 22.6, back))})`;
  $("#dl span").style.transform = `scaleX(${ramp(t, 22.4, 23.8)})`; $("#dl em").textContent = t < 23.8 ? (AR ? "جارٍ التنزيل…" : "Downloading…") : AR ? "كتم الموسيقى: جاهز" : "Mute Music: ready";
  const opened = ramp(t, 24.0, 24.6, back); $("#bdim").style.opacity = 0.74 * ramp(t, 24, 24.5);

  // the app
  const closing = ramp(t, 29.5, 29.9), app = $("#app"), on = ramp(t, 26.7, 26.95), wait = t > 25.95 && t < 26.7;
  show(app, ramp(t, 24, 24.2) * (1 - closing));
  app.style.transform = `translate(${lerp(L.dl[0], 0, opened)}px,${lerp(L.dl[1], 0, opened) + closing * 60}px) scale(${lerp(0.1, 1, opened)})`;
  const press = 1 - 0.07 * (ramp(t, 25.88, 25.95) - ramp(t, 25.95, 26.2)) + 0.07 * (ramp(t, 26.7, 26.8) - ramp(t, 26.8, 27.3));
  css($("#power"), { background: on > 0.5 ? "#2dd4bf" : "#2f3a37", transform: `scale(${press})`, opacity: wait ? 0.78 + 0.22 * Math.cos((t - 25.95) * 9) : 1 });
  attr($("#power path"), "stroke", on > 0.5 ? "#06201c" : "#9db0a9");
  css($("#ring"), { opacity: on, transform: `scale(${lerp(0.84, 1 + 0.02 * Math.sin(t * 3), on)})` });
  show($("#s0"), t < 25.95 ? 1 : 0); show($("#n0"), t < 25.95 ? 1 : 0); show($("#s1"), wait ? 1 : 0); show($("#s2"), on); show($("#n2"), on);

  // canvases
  for (const c of Object.values(cx)) { c.globalAlpha = 1; c.clearRect(0, 0, W, HT); c.lineJoin = "round"; }
  const F = cx.front, B = cx.back;
  const amp = K(t, [[6.5, 0], [7.5, 0.62], [8.38, 0.66], [8.6, 0], [9.05, 0], [9.8, 0.85], [10.78, 0.9], [11, 0], [11.1, 0], [11.8, 1.15], [13, 1.35], [13.4, 1.5]]);
  const talk = ramp(t, 5.4, 6) * (1 - ramp(t, 12.9, 13.2));
  voice(F, t, ...L.talk, 46, talk * (1 - 0.35 * clamp(amp)));
  if (t < 14) ribbons(F, t, L.lines, amp, 1 - ramp(t, 13.05, 13.6));
  tangle(F, t, ramp(t, 13.3, 15.6, out), 1 - 0.45 * ramp(t, 17.4, 18.6) - 0.55 * ramp(t, 19.5, 20), ramp(t, 17.3, 19.5));
  if (t > 20 && t < 28.5) {
    const fall = ramp(t, 26.7, 28.1, (x) => x), a = ramp(t, 20.3, 21.2);
    ribbons(B, t, TALL ? lerp(960, L.app, ramp(t, 24, 24.7)) : L.app, a * 1.25, 0.75 * (1 - ramp(t, 24, 24.5)));
    ribbons(F, t, TALL ? lerp(960, L.app, ramp(t, 24, 24.7)) : L.app, 1.25 * ramp(t, 24, 24.7), ramp(t, 24, 24.5), fall);
  }
  notes(F, t);
  const pulse = (t - 26.7) / 1.1;
  if (pulse > 0 && pulse < 1) { F.globalAlpha = (1 - pulse) * 0.8; F.strokeStyle = "#2dd4bf"; F.lineWidth = 26 * (1 - pulse) + 2; F.beginPath(); F.arc(...L.power, 120 + 1000 * out(pulse), 0, 7); F.stroke(); }
  voice(F, t, ...L.bars, 120, ramp(t, 27, 27.8) * (1 - ramp(t, 29.5, 29.9)));
  // quiet: the voice alone, then it gathers into the mark
  const [v0, v1, vy, vh] = L.calm, [ix, iy, is] = L.mark, cyv = lerp(vy, iy, ramp(t, 37.1, 38)), xm = ramp(t, 37.1, 38);
  voice(F, t, lerp(v0, ix - 350, xm), lerp(v1, ix + 350, xm), cyv, vh, ramp(t, 30.7, 31.6), ramp(t, 37.4, 38.2));
  CLICKS.forEach((c) => { const k = (t - c) / 0.45; if (k > 0 && k < 1) { const [x, y] = K(c, CUR); F.globalAlpha = 1 - k; F.strokeStyle = "#fbeee0"; F.lineWidth = 7 * (1 - k) + 1; F.beginPath(); F.arc(x + 8, y + 6, 16 + 60 * out(k), 0, 7); F.stroke(); } });
  const tile = ramp(t, 37.9, 38.5, back);
  if (t > 37.8) {
    const s = is * Math.max(0, tile); F.globalAlpha = 1; F.fillStyle = "#14988c"; F.beginPath(); F.roundRect(ix - 16 * s, iy - 16 * s, 32 * s, 32 * s, 8 * s); F.fill();
    ICON.forEach(([x, h], i) => { const g = ramp(t, 38.0 + i * 0.09, 38.6 + i * 0.09, back), live = 1 + 0.16 * Math.sin(t * 2.6 + i * 1.7) * ramp(t, 38.8, 39.4); F.fillStyle = "#fff"; F.beginPath(); F.roundRect(ix + (x - 15.5 - 1.3) * is, iy - (h * live + 1.3) * is * g, 2.6 * is, 2 * (h * live + 1.3) * is * g, 1.3 * is); F.fill(); });
  }

  // pointer
  const c = $("#cursor"), vis = ramp(t, 5.4, 5.7) * (1 - ramp(t, 12.9, 13.1)) + ramp(t, 20.5, 20.9) * (1 - ramp(t, 27.2, 27.6)), [mx, my] = K(t, CUR);
  const dip = CLICKS.reduce((s, k) => s - 0.18 * (ramp(t, k - 0.08, k) - ramp(t, k, k + 0.2)), 1);
  show(c, vis); c.style.transform = `translate(${mx}px,${my}px) scale(${dip})`;

  // words
  for (const { el, a, b, words } of caps) {
    const o = 1 - ramp(t, b - 0.3, b); show(el, t < a || t > b ? 0 : words.length ? o : o * ramp(t, a, a + 0.7));
    words.forEach((w, i) => { const e = ramp(t, a + i * 0.11, a + i * 0.11 + 0.55, out); css(w, { opacity: e, transform: `translateY(${(1 - e) * 46}px)` }); });
  }
  show($("#endbg"), ramp(t, 36.9, 37.8));
  [1, 2, 3, 4, 5, 6].forEach((i) => { const s = 38.3 + [0, 0.3, 0.7, 1.1, 1.4, 1.7][i - 1], e = ramp(t, s, s + 0.7, out); css($("#e" + i), { opacity: e, transform: `translateY(${(1 - e) * 34}px)` }); });
  show($("#end"), t > 38 ? 1 : 0);
}
window.draw = draw;
const clock = { now: 0, get t() { return this.now; }, set t(v) { this.now = v; draw(v); } };
const tl = gsap.timeline({ paused: true });
tl.to(clock, { t: END, duration: END, ease: "none" }, 0);
window.__timelines = window.__timelines || {};
window.__timelines.main = tl;
draw(0);
