'use strict';
const data = JSON.parse(document.querySelector('#telemetry').textContent);
const el = (id) => document.getElementById(id);
const paths = {
  camera: 'M2 7h4l2-3h8l2 3h4v13H2z M16 13a4 4 0 1 0-8 0 4 4 0 1 0 8 0',
  book: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  mic: 'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0zM5 10v2a7 7 0 0 0 14 0v-2M12 19v3',
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  play: 'M6 3l14 9-14 9Z',
  hand: 'M8 12V5a1.5 1.5 0 0 1 3 0v6-8a1.5 1.5 0 0 1 3 0v8-6a1.5 1.5 0 0 1 3 0v7-4a1.5 1.5 0 0 1 3 0v7a7 7 0 0 1-12 5l-6-8q1-3 4-1l2 2',
  score: 'M3 18V8m6 10V 4m6 14v-7m6 7V6',
  speed: 'm13 2-9 12h7l-1 8 10-13h-8z',
  shield: 'm12 3 8 3v6c0 5-5 8-8 10-3-2-8-5-8-10V6z M8 12l3 3 5-6',
  track: 'M4 9V 4h5m6 0h5v 5m0 6v 5h-5m-6 0H4v-5 M8 12h8m-4-4v8',
  pulse: 'M2 12h5l3-8 4 16 3-8h5',
};
function icon(key) {
  return (
    '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[key] +
    '"/></svg>'
  );
}

document
  .querySelectorAll('[data-icon]')
  .forEach((node) => node.insertAdjacentHTML('afterbegin', icon(node.dataset.icon)));
const kpis = [
  ['score', 'LIBERO 任务完成率', '82.5', '%', '单轮 33/40 · 累计 37/40 (92.5%)'],
  ['speed', '流式控制提速', '9.22', '×', '受控消融 · 55.03 s → 5.97 s'],
  ['track', 'SAM 3 局部追踪', '31.4', 'Hz', '局部感知延迟 29.5 ms'],
  ['pulse', '半空意图切换', '1.25', 'ms', 'SSE 掐断 · 零急停'],
  ['shield', '独立反作弊审计', '0/0/0/0', '', '10 个核心模块 · 14,170 行 PASS'],
];
el('kpis').innerHTML = kpis
  .map(
    ([key, title, value, unit, note]) =>
      `<article><div class="kphead">${icon(key)}${title}</div><strong>${value}<em>${unit}</em></strong>${key === 'shield' ? '<span>PASS</span>' : ''}<p>${note}</p></article>`,
  )
  .join('');
function controls(container, labels, action, initial = 0, icons = []) {
  const parent = el(container);
  labels.forEach((label, i) => {
    const button = document.createElement('button');
    button.textContent = label;
    if (icons[i]) button.insertAdjacentHTML('afterbegin', icon(icons[i]));
    button.onclick = () => {
      [...parent.children].forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
      action(i);
    };
    parent.append(button);
  });
  if (initial !== null) parent.children[initial].click();
}
const intent = data.intent,
  chase = data.chase,
  race = data.race;
const demos = [
  {
    record: intent,
    title: '半空语音改意图',
    desc: '机械臂飞向木柜时收到新指令，沿连续弧线转向盘子。',
    tag: 'INTENT OVERRIDE',
    metrics: [
      ['流式硬掐断', intent.stream_abort_ms_list[0].toFixed(2) + ' ms'],
      ['最低转向速度', intent.min_turn_speed_mps.toFixed(3) + ' m/s'],
      ['实时 HUD', intent.fast_hz_avg + ' Hz'],
    ],
    frames: ['飞向木柜', '指令覆盖', '弧线转向', '任务判定'],
  },
  {
    record: chase,
    title: '半空追碗',
    desc: '黑碗在接近阶段移位，RGB-D 重新定位目标，机械臂连续修正抓取轨迹。',
    tag: 'MIDFLIGHT CHASE',
    metrics: [
      ['目标位移', chase.tracked_shift_cm + ' cm'],
      ['控制热切换', chase.ctrl_hotswap_ms + ' ms'],
      ['最低转向速度', chase.min_turn_speed_mps + ' m/s'],
      ['策略耗时', chase.policy_wall_s + ' s'],
    ],
    frames: ['接近目标', '追踪移位', '弧线重抓', '单轮完成'],
  },
  {
    record: race,
    title: '1× 同屏实时竞速',
    desc: '同一条任务指令下，并排回放传统控制与流式控制的完整执行过程。',
    tag: 'SIDE-BY-SIDE RACE',
    metrics: [
      ['传统控制', race.left_wall_s + ' s'],
      ['流式控制', race.right_wall_s + ' s'],
      ['推理轮数', race.left_turns + ' → ' + race.right_turns],
      ['实测加速', race.speedup_x + '×'],
    ],
  },
];
const galleryNames = ['单轮空间抓取', '受扰后的抓取恢复', '抽屉与炉具操作', '长时序前瞻规划'];
// MP4 timestamps from matched snapshots. Start the first stage at time zero.
const chapters = [
  [0, 78 / 20, 98 / 20, 206 / 20],
  [0, 17 / 24, 41 / 24, 82 / 24],
  [0, race.right_wall_s, race.left_wall_s],
];
const zoom = el('zoom');
let currentDemo, frameIndex;
function selectFrame(index) {
  const { frames, record, title } = currentDemo;
  frameIndex = (index + frames.length) % frames.length;
  const img = zoom.querySelector('img');
  img.src = record.frames[frameIndex];
  img.alt = frames[frameIndex];
  zoom.classList.toggle('clean-frame', img.src.includes('robodojo'));
  zoom.querySelector('p').textContent = title + ' / ' + img.alt;
  zoom.querySelector('span').textContent = frameIndex + 1 + ' / ' + frames.length;
}
el('previous').onclick = () => selectFrame(frameIndex - 1);
el('next').onclick = () => selectFrame(frameIndex + 1);
el('close').onclick = () => zoom.close();
zoom.onclick = (e) => {
  if (e.target === zoom) zoom.close();
};
zoom.onkeydown = (e) => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    selectFrame(frameIndex + (e.key === 'ArrowLeft' ? -1 : 1));
  }
}; // Escape is handled natively by dialog.

let gif = false;
function showDemo(i) {
  const host = el('screen');
  host.querySelector('video')?.pause();
  if (i === 3) {
    const rd = data.robodojo;
    currentDemo = { title: 'RoboDojo 双臂 RTX 仿真', frames: ['IsaacSim 5.1 RTX · ARX X5 双臂纯视觉'], record: { frames: [rd.image] } };
    host.innerHTML = `<div class="theaterbody">
 <div class="monitor">
 <div class="screenhead"><small><i></i> ISAACSIM 5.1 RTX &nbsp; / &nbsp; ARX X5 DUAL-ARM</small><span class="rtxtag">LIVE RTX PREVIEW</span></div>
 <div id="media" class="clean"><button type="button" class="rtxtrigger" aria-label="放大查看 RoboDojo 仿真图"><img src="${rd.image}" alt="RoboDojo IsaacSim 5.1 RTX 双臂桌面写实仿真预览"></button></div>
 <p class="rtxcap">同一套纯 RGB-D + SAM 3 零作弊感知管线直接运行于光追写实桌面环境，内置腕部近景视图。</p>
 </div>
 <aside><small>PHOTOREALISTIC RTX · DUAL-ARM</small><h3>RoboDojo 双臂写实仿真</h3><p>相比传统 MuJoCo 桌面渲染，RoboDojo 基于 IsaacSim 5.1 RTX 提供真实材质、光照与 ARX X5 双臂动力学，便于检验纯视觉算法在写实场景下的迁移能力。</p>
 <dl>
   <div><dt>仿真引擎</dt><dd>${rd.engine}</dd></div>
   <div><dt>机械臂平台</dt><dd>${rd.robot}</dd></div>
   <div><dt>覆盖任务</dt><dd>${rd.tasks} 项</dd></div>
   <div><dt>当前状态</dt><dd>${rd.status}</dd></div>
 </dl>
 <a href="#benchmarks">查看多基准扩展详情 <span>→</span></a></aside></div>`;
    host.querySelector('.rtxtrigger').onclick = () => {
      selectFrame(0);
      zoom.showModal();
    };
    return;
  }
  if (i === 4) {
    host.innerHTML =
      '<div class="gallery">' +
      data.gallery
        .map(
          (src, j) =>
            `<figure><div class="capture"><img src="${src}" alt="${galleryNames[j]}"></div><figcaption>${galleryNames[j]}</figcaption></figure>`,
        )
        .join('') +
      '</div>';
    return;
  }
  const d = demos[i],
    r = d.record;
  currentDemo = d;
  const steps = d.frames || ['同步起跑', '流式完成', '传统完成'];
  host.innerHTML = `<div class="theaterbody">
 <div class="monitor">
 <div class="screenhead"><small><i></i> LIBERO &nbsp; / &nbsp; RGB-D</small><div id="formats" aria-label="视频格式"></div></div>
 <div id="media" class="${i === 2 ? 'race' : ''}"></div>
 <div class="timeline">${steps.map((step, j) => `<button><b>${chapters[i][j].toFixed(2)}s</b>${step}</button>`).join('')}</div>
 </div>
 <aside><small>${d.tag}</small><h3>${d.title}</h3><p>${d.desc}</p>
 <dl>${d.metrics.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>
 <a href="#architecture">体验三时钟模拟器 <span>→</span></a></aside></div>`;
  const markers = [...host.querySelectorAll('.timeline button')];
  let position = 0;
  function mark(time) {
    position = time;
    markers.forEach((m, j) =>
      m.classList.toggle('playing', time >= chapters[i][j] && time < (chapters[i][j + 1] ?? Infinity)),
    );
  }
  controls(
    'formats',
    ['MP4 视频', 'GIF 预览'],
    (format) => {
      gif = !!format;
      const media = el('media');
      media.querySelector('video')?.pause();
      media.innerHTML = gif
        ? `<img src="${r.video.replace('.mp4', '_preview.gif')}" alt="${d.title} GIF 预览">`
        : `<video disablepictureinpicture aria-label="${d.title}" controls autoplay muted loop playsinline src="${r.video}" ${r.frames.length ? 'poster="' + r.frames[0] + '"' : ''}></video>`;
      const video = media.querySelector('video');
      if (video) {
        video.currentTime = position;
        video.ontimeupdate = () => {
          if (video.isConnected) mark(video.currentTime);
        };
        mark(position);
      } else markers.forEach((m) => m.classList.remove('playing'));
    },
    Number(gif),
  );
  markers.forEach((m, j) => {
    m.title = '跳转至 MP4 · ' + steps[j];
    m.onclick = () => {
      if (gif) el('formats').firstElementChild.click();
      const video = host.querySelector('video');
      video.pause();
      video.currentTime = chapters[i][j];
      mark(video.currentTime);
    };
  });
  if (r.frames.length) {
    const strip = document.createElement('div');
    strip.className = 'frames';
    strip.innerHTML = '<div>关键帧<small>KEYFRAMES</small></div>';
    r.frames.forEach((src, j) => {
      const button = document.createElement('button');
      button.innerHTML = `<div class="capture"><img src="${src}" alt=""></div><span>${d.frames[j]} ↗</span>`;
      button.onclick = () => {
        selectFrame(j);
        zoom.showModal();
      };
      strip.append(button);
    });
    host.append(strip);
  }
}
controls('demoTabs', ['半空语音改意图', '半空追碗', '同屏竞速', 'RoboDojo 双臂 RTX', '更多演示'], showDemo, 0, [
  'mic',
  'track',
  'speed',
  'camera',
  'grid',
]);
el('openRobodojo')?.addEventListener('click', () => {
  currentDemo = {
    title: 'RoboDojo 双臂 RTX 仿真',
    frames: ['IsaacSim 5.1 RTX · ARX X5 双臂纯视觉'],
    record: { frames: [data.robodojo.image] },
  };
  selectFrame(0);
  zoom.showModal();
});

const suiteIds = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10'];
// Keep the bar nodes mounted across runs, with fixed scales for comparison.
function chart(container, labels, limit) {
  const host = el(container);
  const bar = `<div class="bar"><svg aria-hidden="true" viewBox="0 0 100 10" preserveAspectRatio="none">
 <rect width="100" height="10"/><rect class="fill" width="100" height="10"/></svg><output></output></div>`;
  host.innerHTML =
    `<div class="axis"><span>${container === 'suites' ? '套件' : '控制策略'}</span><span>完成率 ↑ <b>0 – 100%</b></span><span>平均耗时 ↓ <b>0 – ${limit} s</b></span></div>` +
    labels
      .map(
        (label) =>
          `<div class="plot" tabindex="0"><strong>${label}</strong>${bar}${bar}<span role="tooltip"></span></div>`,
      )
      .join('');
  const rows = host.querySelectorAll('.plot');
  return (index, count, seconds, tip) => {
    const row = rows[index];
    const values = [count * 10 + '%', seconds === null ? '—' : seconds.toFixed(2) + ' s'];
    row.querySelectorAll('output').forEach((o, k) => (o.textContent = values[k]));
    row.querySelectorAll('.fill').forEach((fill, k) => {
      const ratio = k ? (seconds === null ? 0 : Math.min(1, seconds / limit)) : count / 10;
      fill.style.transform = `scaleX(${ratio})`;
      fill.style.opacity = k && seconds === null ? '0' : '1';
    });
    row.querySelector('[role=tooltip]').textContent = tip;
    row.setAttribute('aria-label', tip);
  };
}
const strategies = ['传统逐步控制', '批量宏动作', '流式首段起飞', '三时钟全双工异步'];
const abRow = chart('ablation', strategies, 60);
data.ablation.forEach(({ env_success_count: n, avg_wall_s: t }, i) => {
  const suffix = i === 2 ? ' · 9.22× 提速 · 91.0% Cache' : i === 3 ? ' · 0ms 停顿 · 95.8% Cache · 52.5 Hz' : '';
  abRow(i, n, t, `${strategies[i]} · ${n}/10 @ ${t.toFixed(2)}s${suffix}`);
});
const suiteRow = chart('suites', suiteIds, 40);
function showRun(i) {
  const run = [data.best, data.fast][i];
  el('runinfo').textContent = run
    ? `单轮完成 ${run.env_success_count}/40 · 平均 ${run.avg_wall_s.toFixed(2)} s · 成功任务平均 ${run.avg_success_wall_s.toFixed(2)} s`
    : '单轮最高 24/40，首次起飞 1.98s。图中为各套件跨轮最佳完成率。另一次提速评测平均 40.0s，中位数 15.6s，成功均值 20.3s，其中 Object 完成 8/10，平均 11.38s。';
  suiteIds.forEach((id, j) => {
    const suite = run?.per_suite.find((s) => s.suite === id);
    const n = suite?.env_success_count ?? [8, 9, 6, 4][j],
      t = suite?.avg_wall_s ?? null;
    let tip = id + ' ' + n + '/10' + (t === null ? ' · 该轮耗时未提供' : ' @ ' + t.toFixed(2) + 's');
    if (i === 1 && j === 0) tip += ' · 任务 05 用时 6.92s';
    suiteRow(j, n, t, tip);
  });
}
controls(
  'models',
  ['GPT-6.2 Astra · 最高分轮 82.5%', 'GPT-6.2 Astra · 最快轮 12.65s', 'DeepSeek-V4.1-Flash · 60.0%'],
  showRun,
);
controls('filters', ['全部 40 题', 'Spatial', 'Object', 'Goal', 'LIBERO-10'], (i) => {
  el('tasks').replaceChildren();
  el('tasks').closest('.tablewrap').scrollTop = 0;
  data.tasks
    .filter((t) => !i || t.suite === suiteIds[i - 1])
    .forEach((t) => {
      const row = el('tasks').insertRow();
      [
        t.suite + ' / ' + String(t.task_id).padStart(2, '0'),
        t.task_instruction,
        t.env_success ? '通过' : '失败',
        t.total_turns,
        t.total_wall_s.toFixed(2) + 's',
      ].forEach((v, j) => {
        const cell = row.insertCell();
        const label = document.createElement('span');
        if (j === 2) label.className = t.env_success ? 'pass' : 'fail';
        label.textContent = v;
        cell.append(label);
      });
    });
});
const clocks = [
  [
    '快时钟',
    '55–101 Hz 伺服与看门狗',
    'FAST CLOCK',
    '55.0–68.8 Hz',
    '无头伺服实测，原始 OSC 步进器达 101.3 Hz。SmoothHotSwapOTG 限制加加速度，保持 C² 连续。仅用机器人关节力矩与逆动力学估算外力，自由空间 0.07 N，台面接触 223.8 N。',
    'fast_controller.py · streaming_otg.py',
  ],
  [
    '中时钟',
    '>31 Hz（29.5ms）局部 ROI 视觉',
    'VISION CLOCK',
    '29.48 ms p50',
    'CUDA Graph 加速 SAM 3 /segment_roi。RGB-D 三维追踪端到端耗时 31.85 ms，误差 2.20 mm。局部感知较全帧 220 ms 提速 7.5×。',
    'vision_server.py · visual_perception.py',
  ],
  [
    '慢时钟',
    '连续 SSE 流式大脑（1.25ms 硬掐断）',
    'REASONING CLOCK',
    '1.25 ms',
    '新指令硬掐断旧 SSE 流，STALE_GRIPPER_EPOCH 因果屏障丢弃过期夹爪命令。改意图演示中，零急停 C² 弧线转向最低速度为 0.073 m/s，HUD 实测 40.35 Hz。',
    'vlm_client.py · harness_loop.py',
  ],
  [
    '独立反作弊审计',
    '0/0/0/0 PASS',
    'INDEPENDENT AUDIT',
    'VERDICT · PASS',
    '独立强模型终审覆盖全部 10 个核心模块，共 14,170 行源码。Category A = 0/0/0/0，Category B = 0/0/0/0。allow_sim_oracle=False，禁用物体字典和模拟器接触真值，完成后离线评分。',
    'astra_hack_auditor.py',
  ],
];
controls(
  'nodes',
  clocks.map((c) => c[0] + ' · ' + (c[0] === '独立反作弊审计' ? 'PASS' : c[3])),
  (i) => {
    const c = clocks[i];
    el('inspector').innerHTML =
      `<small><i></i> ${c[2]}</small><h3>${c[3]}</h3><p>${c[4]}</p><code>${c[5]}</code>`;
  },
);
el('copy').onclick = async () => {
  const text = el('commands').textContent;
  let ok = false;
  try {
    await navigator.clipboard.writeText(text);
    ok = true;
  } catch {
    const range = document.createRange();
    range.selectNodeContents(el('commands'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    ok = document.execCommand('copy');
    if (ok) selection.removeAllRanges();
  }
  el('copy').textContent = ok ? '已复制' : '请手动复制';
  setTimeout(() => (el('copy').textContent = '复制'), 2000);
};
const navLinks = [...document.querySelectorAll('nav a')];
function highlightNav() {
  let active = navLinks[0];
  for (const link of navLinks)
    if (document.querySelector(link.hash).getBoundingClientRect().top < 160) active = link;
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 1)
    active = navLinks.at(-1);
  navLinks.forEach((link) => link.classList.toggle('current', link === active));
}
window.addEventListener('scroll', highlightNav, { passive: true });
highlightNav();

// Simulation coordinates are pixels at 700 px/m. A quintic shift has zero
// velocity and acceleration at both ends, preserving C² at each splice.
const duration = 5.8,
  pickup = 2.6,
  release = duration,
  scale = 700;
const start = [167, 219],
  cabinet = [580, 87],
  plate = [580, 280];
const shift = (chase.tracked_shift_cm * scale) / 100;
function ease(u) {
  u = Math.min(1, Math.max(0, u));
  return u * u * u * (10 + u * (-15 + 6 * u));
}
function nominal(t) {
  const f = ease(t / duration);
  return [
    start[0] + (cabinet[0] - start[0]) * f,
    start[1] + (cabinet[1] - start[1]) * f - 36 * Math.sin(Math.PI * f),
  ];
}
const bowl = nominal(pickup);
const scenarioLabels = [
  '常规抓取演示',
  '半空语音改意图（木柜 → 盘子）',
  '半空挪碗 13.8cm（本地 31Hz 追抓）',
];
const scopeLabels = [
  ['快时钟', '68.8 Hz'],
  ['中时钟', '31.4 Hz · 29.5 ms'],
  ['慢时钟', 'SSE · 1.25 ms 掐断'],
  ['末端速度', '0.000 m/s'],
];
el('signals').innerHTML = scopeLabels
  .map(
    ([name, value]) =>
      `<div><div class="screenhead">${name}<output>${value}</output></div><svg viewBox="0 0 280 34" preserveAspectRatio="none" aria-hidden="true"><path/></svg></div>`,
  )
  .join('');
const traces = el('signals').querySelectorAll('path');
const ctx = el('arm').getContext('2d');
ctx.scale(2, 2);
let mode = 0,
  trigger = Infinity,
  elapsed = 0,
  origin,
  animation,
  minimum;
const latency = () => (mode === 1 ? intent.stream_abort_ms_list[0] / 1000 : 0.0295);
function position(t, switched) {
  const [x, y] = nominal(t);
  if (!switched) return [x, y];
  const lock = trigger + latency();
  if (mode === 1) return [x, y + (plate[1] - cabinet[1]) * ease((t - lock) / (release - lock))];
  const approach = shift * ease((t - lock) / (pickup - lock));
  const carry = (plate[1] - cabinet[1] - shift) * ease((t - pickup) / (release - pickup));
  return [x, y + approach + carry];
}
function speed(t) {
  const a = position(t - 0.001, t - 0.001 >= trigger),
    b = position(t + 0.001, t + 0.001 >= trigger);
  return Math.hypot(b[0] - a[0], b[1] - a[1]) / (0.002 * scale);
}
function signals(t) {
  traces.forEach((path, i) => {
    let d = '';
    const windowS = [0.18, 0.18, 2, duration][i];
    for (let k = 0; k <= 280; k++) {
      const s = t - ((280 - k) / 280) * windowS;
      let height = 0;
      if (s >= 0 || i < 3) {
        if (i < 2) height = (20 + s * (i ? 31.4 : 68.8)) % 1 < 0.23 ? 23 : 2;
        else if (i === 2) height = mode === 1 && s >= trigger && s < trigger + 0.12 ? 1 : 16;
        else height = Math.min(30, speed(s) * 85);
      }
      d += (k ? 'L' : 'M') + k + ' ' + (31 - height).toFixed(2);
    }
    path.setAttribute('d', d);
    path
      .closest('div')
      .classList.toggle('flash', i === (mode === 1 ? 2 : 1) && t >= trigger && t < trigger + 0.65);
  });
  el('signals').lastElementChild.querySelector('output').textContent = speed(t).toFixed(3) + ' m/s';
}
function stroke(a, b, color, width) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.stroke();
}
function circle([x, y], r, fill, edge) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  if (edge) {
    ctx.strokeStyle = edge;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}
function label(text, x, y, color = '#bdd0ee') {
  ctx.textAlign = 'center';
  ctx.fillStyle = color;
  ctx.font = '500 18px Arial, sans-serif';
  ctx.fillText(text, x, y);
}
function robot([x, y], closed) {
  // Two-link inverse kinematics, with the wrist held parallel to the table.
  const base = [350, 340],
    wrist = [x - 43, y],
    dx = wrist[0] - base[0],
    dy = y - base[1];
  const upper = 225,
    forearm = 111;
  const reach = Math.hypot(dx, dy);
  const bend = Math.acos((reach ** 2 + upper ** 2 - forearm ** 2) / (2 * reach * upper));
  const a = Math.atan2(dy, dx) - bend;
  const elbow = [base[0] + upper * Math.cos(a), base[1] + upper * Math.sin(a)];
  for (const [from, to] of [
    [base, elbow],
    [elbow, wrist],
  ]) {
    stroke(from, to, '#0a111f', 48);
    stroke(from, to, '#93a6bb', 42);
    stroke(from, to, '#deebf9', 33);
    stroke(from, to, '#f9fcff', 19);
  }
  for (const joint of [base, elbow, wrist]) {
    circle(joint, 25, '#162337', '#9cb3cc');
    circle(joint, 18, '#b4c7db', '#f5faff');
    circle(joint, 10, '#4e6683');
  }
  const gap = closed ? 25 : 32;
  stroke([x - 42, y - 20], [x - 42, y + 20], '#253956', 19);
  for (const side of [-1, 1]) {
    stroke([x - 42, y + side * 16], [x - 23, y + side * gap], '#a0b5ca', 8);
    stroke([x - 23, y + side * gap], [x + 8, y + side * gap], '#f3f8ff', 7);
  }
  circle(wrist, 6, '#4a98ff');
}
function route(from, to, changed, planned) {
  ctx.beginPath();
  for (let k = 0; k <= 100; k++) {
    const p = position(from + ((to - from) * k) / 100, changed);
    if (k) ctx.lineTo(...p);
    else ctx.moveTo(...p);
  }
  ctx.lineWidth = planned ? 2.5 : 4;
  ctx.strokeStyle = planned ? '#86aaff' : '#4ae7c5';
  ctx.setLineDash(planned ? [6, 8] : []);
  ctx.stroke();
  ctx.setLineDash([]);
}
function drawSimulation(t) {
  const active = t >= trigger,
    locked = t >= trigger + latency(),
    held = t >= pickup;
  const hand = position(t, locked);
  const target = [bowl[0], bowl[1] + (active && mode === 2 ? shift : 0)];
  const [bx, by] = held ? hand : target;
  ctx.clearRect(0, 0, 720, 380);
  ctx.lineCap = 'round';
  ctx.fillStyle = '#bb906a';
  ctx.beginPath();
  ctx.roundRect(520, 44, 120, 86, 7);
  ctx.fill();
  for (let i = 0; i < 6; i++) stroke([529 + i * 19, 50], [529 + i * 19, 123], '#d8ac84', 16);
  stroke([564, 122], [596, 122], '#634533', 5);
  label('木柜', 674, 92);
  circle(plate, 48, '#e1eafa', '#fff');
  circle(plate, 34, '#bfcee4', '#9caec8');
  label('盘子', 580, 355);
  if (mode === 2 && active) {
    ctx.setLineDash([5, 6]);
    circle(bowl, 22, '#0000', '#89a4c1');
    stroke(bowl, target, '#8aafce', 2);
    ctx.setLineDash([]);
    label('13.8 cm', bowl[0] + 105, bowl[1] + 37);
  }
  route(t, duration, locked, true);
  route(0, t, locked, false);
  circle([bx, by], 23, '#080f19', '#c0d3df');
  circle([bx, by], 17, '#253141', '#48596e');
  if (!held) {
    const tint = active && !locked ? '#ffc87e' : '#55f0c3';
    for (const i of [-1, 1])
      for (const j of [-1, 1]) {
        const corner = [bx + i * 33, by + j * 33];
        stroke(corner, [bx + i * 22, corner[1]], tint, 2);
        stroke(corner, [corner[0], by + j * 22], tint, 2);
      }
    label(locked ? 'ROI · 已锁定' : '黑碗', bx, by - 46, tint);
  }
  robot(hand, held && t < duration);
  const event = mode === 1 ? 'SSE 掐断 1.25 ms' : '本地 ROI 锁定 29.5 ms';
  let phase = held ? '抓取完成 · 飞向木柜' : '接近黑碗';
  if (t === 0) phase = '选择场景开始';
  if (active) {
    phase = mode === 1 ? '中断旧指令' : '黑碗移位';
    if (locked) phase = event;
    if (t > trigger + 1.3) phase = held ? '连续转向 · 飞向盘子' : '本地追抓 · 无需云端推理';
  }
  if (t === duration) phase = mode ? '已放上盘子' : '已放上木柜';
  if (el('phase').textContent !== phase) el('phase').textContent = phase;
  if (active && t < trigger + 0.75) {
    label(mode === 1 ? 'SSE ABORT' : 'ROI UPDATE', 360, 45, '#ffd083');
  }
  // Measure the switch itself. Exclude the final approach to rest at the plate.
  const turning = mode === 1 ? ease((t - trigger) / (duration - trigger)) <= 0.95 : t <= pickup;
  if (active && turning) minimum = Math.min(minimum, speed(t));
  el('minimum').textContent = Number.isFinite(minimum)
    ? '转向 min_v ' + minimum.toFixed(3) + ' m/s · 零急停'
    : active
      ? event
      : 'C² 连续';
  signals(t);
}
function tick(now) {
  elapsed = Math.min(duration, Math.max(0, (now - origin) / 1000));
  drawSimulation(elapsed);
  animation = elapsed < duration ? requestAnimationFrame(tick) : null;
}
function startSimulation(next) {
  const eventTime = [Infinity, 3.32, 0.94][next];
  const resume = animation && mode === 0 && next !== 0 && elapsed < (next === 1 ? 4.1 : 1.45);
  cancelAnimationFrame(animation);
  if (!resume) {
    elapsed = 0;
    origin = performance.now();
  }
  mode = next;
  minimum = Infinity;
  trigger = resume ? Math.max(elapsed, next === 1 ? pickup + 0.12 : 0.35) : eventTime;
  drawSimulation(elapsed);
  animation = requestAnimationFrame(tick);
}
controls('scenarios', scenarioLabels, startSimulation, null, ['play', 'mic', 'hand']);
drawSimulation(0);
