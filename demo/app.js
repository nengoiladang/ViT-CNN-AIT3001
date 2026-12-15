"use strict";
const $ = id => document.getElementById(id);
const names = {airplane: "Máy bay", automobile: "Ô tô", bird: "Chim", cat: "Mèo", deer: "Hươu",
               dog: "Chó", frog: "Ếch", horse: "Ngựa", ship: "Tàu", truck: "Xe tải"};
const main = document.querySelector("main");
const pct = value => (100 * value).toLocaleString("vi-VN", {
  minimumFractionDigits: 2, maximumFractionDigits: 2
}) + "%";
let config, active, request, result;
let mode = "rollout";

function message(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

function drawMap() {
  if (!result) return;
  const values = result.attention[mode].flat();
  const max = Math.max(...values);
  const ctx = $("map").getContext("2d");
  const side = ctx.canvas.width;
  ctx.globalAlpha = 1;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage($("input"), 0, 0, side, side);
  ctx.globalAlpha = Number($("opacity").value) / 100;
  // A linear scale from zero to the largest patch weight for this image and method.
  const colors = [[37,33,109], [22,111,159], [28,177,139], [255,232,99], [238,83,35]];
  values.forEach((value, index) => {
    const n = value / max * (colors.length - 1);
    const k = Math.min(Math.floor(n), colors.length - 2);
    const rgb = colors[k].map((v, i) => Math.round(v + (colors[k+1][i] - v) * (n-k)));
    ctx.fillStyle = "rgb(" + rgb.join(",") + ")";
    ctx.fillRect((index % 8) * side / 8, Math.floor(index / 8) * side / 8, side / 8, side / 8);
  });
  $("peak").textContent = pct(max);
  $("amount").textContent = $("opacity").value + "%";
  $("explain").textContent = (mode === "rollout"
    ? "Rollout tổng hợp attention qua bốn tầng và nhánh tắt."
    : "CLS tầng cuối lấy trung bình attention của bốn head từ token CLS đến các mảnh ảnh.")
    + " Màu ấm chỉ trọng số cao hơn trong 64 ô của ảnh này.";
}

function scoreCell(value, top) {
  const cell = document.createElement("div");
  cell.setAttribute("role", "cell");
  if (top) cell.className = "top";
  const text = document.createElement("span");
  text.textContent = value > 0 && value < 0.00005 ? "<0,01%" : pct(value);
  const track = document.createElement("i");
  const fill = document.createElement("em");
  fill.style.width = (100 * value) + "%";
  track.append(fill);
  cell.append(text, track);
  return cell;
}

function render(source, image) {
  image.id = "input";
  image.alt = "Ảnh RGB sau khi chuyển về 32 × 32";
  $("input").replaceWith(image);
  drawMap();
  $("caption").textContent = source.title;
  for (const button of $("examples").children) {
    button.setAttribute("aria-pressed", String(button.dataset.id === source.id));
  }
  for (const key of ["vit", "resnet"]) {
    const model = result[key];
    $(key).querySelector("strong").textContent = names[model.label];
    $(key).querySelector("small").textContent = "Epoch " + model.epoch;
    $(key).querySelector("span").textContent = pct(Math.max(...model.probabilities));
  }
  const rows = result.classes.map((cls, i) => ({
    cls, vit: result.vit.probabilities[i], cnn: result.resnet.probabilities[i]
  }));
  rows.sort((a, b) => Math.max(b.vit, b.cnn) - Math.max(a.vit, a.cnn));
  $("bars").replaceChildren(...rows.map(({cls, vit, cnn}) => {
    const row = document.createElement("div");
    row.setAttribute("role", "row");
    row.className = "row";
    const label = document.createElement("b");
    label.setAttribute("role", "rowheader");
    label.textContent = names[cls];
    if ([result.vit.label, result.resnet.label].includes(cls)) label.className = "top";
    row.append(scoreCell(vit, cls === result.vit.label), label, scoreCell(cnn, cls === result.resnet.label));
    return row;
  }));
  $("save").disabled = false;
}

async function classify(source) {
  if (!source || !config) return;
  if (request) request.abort();
  const controller = new AbortController();
  request = controller;
  const {signal} = controller;
  const percent = Number($("percent").value), seed = Number($("seed").value);
  main.setAttribute("aria-busy", "true");
  $("save").disabled = true;
  message("Đang phân loại ảnh…");
  try {
    let file = source.file;
    if (!file) {
      const sample = await fetch(source.url, {signal});
      if (!sample.ok) throw new Error("Không tìm thấy ảnh mẫu.");
      file = await sample.blob();
    }
    if (file.size > config.maxBytes) throw new Error("Dung lượng ảnh vượt quá 10 MiB.");
    const response = await fetch("/predict?percent=" + percent + "&seed=" + seed,
                                 {method:"POST", body:file, signal});
    const output = await response.json();
    if (!response.ok) throw new Error(output.error || "Không thể phân loại ảnh.");
    const image = new Image();
    image.src = output.image;
    await image.decode();
    if (signal.aborted) return;
    active = source;
    result = {percent, seed, ...output};
    render(source, image);
    message("");
  } catch (err) {
    if (signal.aborted) return;
    if (result) {
      $("percent").value = result.percent;
      updateSeeds(result.seed);
      $("save").disabled = false;
    }
    message(err.message + (result ? " Vẫn đang hiển thị kết quả trước." : ""), true);
  } finally {
    if (!signal.aborted) main.setAttribute("aria-busy", "false");
  }
}

function updateSeeds(preferred) {
  const seeds = config.pairs.filter(([p]) => p === Number($("percent").value)).map(([,s]) => s);
  $("seed").replaceChildren(...seeds.map(s => new Option(s, s)));
  $("seed").value = seeds.includes(preferred) ? preferred : seeds[0];
}

async function init() {
  config = await (await fetch("/config")).json();
  const percents = [...new Set(config.pairs.map(([p]) => p))];
  for (const p of percents) {
    $("percent").add(new Option(p + "% · " + (450*p).toLocaleString("vi-VN") + " ảnh", p));
  }
  $("percent").value = Math.max(...percents);
  updateSeeds(0);
  $("seed").disabled = $("percent").disabled = false;
  $("percent").onchange = () => { updateSeeds(Number($("seed").value)); classify(active); };
  $("seed").onchange = () => classify(active);
  for (const sample of config.examples) {
    sample.title = names[sample.label] + " · #" + sample.id;
    const button = document.createElement("button");
    const thumbnail = document.createElement("img");
    thumbnail.src = sample.url;
    thumbnail.alt = button.title = sample.title;
    button.dataset.id = sample.id;
    button.append(thumbnail);
    button.onclick = () => classify(sample);
    $("examples").append(button);
  }
  active = config.examples.find(s => s.label === "cat") || config.examples[0];
  if (active) await classify(active);
  else message("Chọn một ảnh để bắt đầu.");
}

function upload(file) {
  if (file) classify({file, title:file.name});
}
$("pick").onclick = () => $("file").click();
$("file").onchange = () => { upload($("file").files[0]); $("file").value = ""; };
$("drop").ondragover = event => { event.preventDefault(); $("drop").classList.add("drag"); };
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = event => {
  event.preventDefault();
  $("drop").classList.remove("drag");
  upload(event.dataTransfer.files[0]);
};
$("opacity").oninput = drawMap;
for (const key of ["direct","rollout"]) {
  $(key).onclick = () => {
    mode = key;
    $("direct").setAttribute("aria-pressed", String(mode === "direct"));
    $("rollout").setAttribute("aria-pressed", String(mode === "rollout"));
    drawMap();
  };
}
$("save").onclick = () => {
  const file = new Blob([JSON.stringify(result, null, 2)], {type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "cifar10-p" + result.percent + "-s" + result.seed + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
init().catch(() => message("Không tải được cấu hình. Hãy khởi động lại demo và làm mới trang.", true));
