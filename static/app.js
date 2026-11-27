const MONACO = 'https://cdnjs.cloudflare.com/ajax/libs/monaco-editor/0.52.2/min';
const LANG_LABEL = { pytorch: 'PyTorch', triton: 'Triton', cuda: 'CUDA', jax: 'JAX' };
const $ = (selector) => document.querySelector(selector);
const esc = (s) => s.replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
const api = (path) => fetch(path).then((r) => (r.ok ? r.json() : Promise.reject(r)));
const capitalize = (s) => s[0].toUpperCase() + s.slice(1);
// Browser storage can be unavailable (private windows, blocked site data): never let that break the page.
const store = {
  get: (key) => {
    try { return localStorage.getItem(key); } catch { return null; }
  },
  set: (key, value) => {
    try { localStorage.setItem(key, value); } catch {}
  },
};
// MathJax rather than KaTeX: statements use \text{a_b}, which KaTeX rejects.
window.MathJax = {
  tex: { inlineMath: [['\\(', '\\)']], displayMath: [['$$', '$$'], ['\\[', '\\]']] },
  startup: { typeset: false },
};
let mathQueue = new Promise((resolve) => {
  const script = document.createElement('script');
  script.src = 'https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-chtml.min.js';
  script.onload = () => MathJax.startup.promise.then(resolve);
  document.head.appendChild(script);
});
// MathJax typesets must not overlap, so they are chained.
const renderMath = (el) => (mathQueue = mathQueue.then(() => MathJax.typesetPromise([el])).catch(() => {}));
const fmtMs = (ms) => `${ms.toFixed(ms < 10 ? 4 : 2)} ms`;
const fmtSpeedup = (x) => `${x >= 10 ? x.toFixed(0) : x.toFixed(1)}×`;

let info, challenges; // server info and challenge list
let challenge, language, editor; // state of the challenge page
let running = false;
let filter = 'all';
let topic = 'all';

// ------------------------------------------------------------------ routing
function navigate(path) {
  history.pushState(null, '', path);
  route();
}

function route() {
  const match = location.pathname.match(/^\/challenges\/([^/]+)/);
  $('#list-view').hidden = !!match;
  $('#challenge-view').hidden = !match;
  if (match) showChallenge(match[1]);
  else showList();
}

document.addEventListener('click', (e) => {
  const link = e.target.closest('a[href^="/"]');
  if (!link || e.ctrlKey || e.metaKey) return;
  e.preventDefault();
  navigate(link.getAttribute('href'));
});
window.addEventListener('popstate', route);

// ------------------------------------------------------------------ challenge list
async function showList() {
  document.title = 'LeetRL';
  if (running) cancel();
  challenges = await api('/api/challenges');
  renderTopics();
  renderGrid();
}

// Algorithms in the order of the family tree (on-policy, value-based, off-policy actor-critic,
// offline); every other tag is a broader topic.
const ALGORITHMS = [
  'REINFORCE', 'Actor-Critic', 'TRPO', 'PPO', 'IMPALA', 'Q-Learning', 'DQN', 'Double DQN', 'DDPG',
  'TD3', 'SAC', 'Behavior Cloning', 'AWR', 'AWAC', 'IQL', 'CQL', 'TD3+BC',
];

function renderTopics() {
  const counts = {};
  challenges.forEach((c) => c.tags.forEach((t) => (counts[t] = (counts[t] || 0) + 1)));
  if (topic !== 'all' && !counts[topic]) topic = 'all';
  const pill = (t, label = t) =>
    `<button class="topic ${topic === t ? 'active' : ''}" data-topic="${esc(t)}">${esc(label)}` +
    (t === 'all' ? '' : `<span class="count">${counts[t]}</span>`) +
    '</button>';
  const algorithms = ALGORITHMS.filter((t) => counts[t]);
  const others = Object.keys(counts)
    .filter((t) => !ALGORITHMS.includes(t))
    .sort((a, b) => counts[b] - counts[a] || a.localeCompare(b));
  const row = (label, pills) =>
    pills.length ? `<div class="topic-row"><span class="topic-label">${label}</span>${pills.join('')}</div>` : '';
  $('#topics').innerHTML =
    row('Algorithms', [pill('all', 'All'), ...algorithms.map((t) => pill(t))]) +
    row('Topics', others.map((t) => pill(t)));
}

$('#topics').addEventListener('click', (e) => {
  const button = e.target.closest('[data-topic]');
  if (!button) return;
  topic = button.dataset.topic;
  renderTopics();
  renderGrid();
});

function renderGrid() {
  const query = $('#search').value.trim().toLowerCase();
  const items = challenges.filter(
    (c) =>
      (filter === 'all' || c.difficulty === filter) &&
      (topic === 'all' || c.tags.includes(topic)) &&
      (c.name.toLowerCase().includes(query) ||
        c.summary.toLowerCase().includes(query) ||
        c.tags.some((t) => t.toLowerCase().includes(query))),
  );
  $('#progress').textContent =
    `${challenges.filter((c) => c.solved.length).length} / ${challenges.length} solved`;
  $('#grid').innerHTML =
    items
      .map(
        (c) => `
      <a class="card ${c.solved.length ? 'solved' : ''}" href="/challenges/${c.slug}">
        <div class="card-top">
          <span class="badge ${c.difficulty}">${capitalize(c.difficulty)}</span>
          <span class="spacer"></span>
          ${solvedTags(c)}
        </div>
        <h2>${esc(c.name)}</h2>
        <p>${esc(c.summary)}</p>
        <div class="card-tags">${c.tags.map((t) => `<span class="topic-tag">${esc(t)}</span>`).join('')}</div>
      </a>`,
      )
      .join('') || '<div class="empty">No challenges found.</div>';
  renderMath($('#grid'));
}

function solvedTags(c) {
  return c.languages
    .filter((l) => c.solved.includes(l))
    .map((l) => `<span class="solved-tag" title="Solved in ${LANG_LABEL[l]}">&#10003; ${LANG_LABEL[l]}</span>`)
    .join('');
}

$('#search').addEventListener('input', renderGrid);
document.querySelectorAll('.pill').forEach((pill) =>
  pill.addEventListener('click', () => {
    filter = pill.dataset.filter;
    document.querySelectorAll('.pill').forEach((p) => p.classList.toggle('active', p === pill));
    renderGrid();
  }),
);

// ------------------------------------------------------------------ challenge page
const editorReady = new Promise((resolve) => {
  // The worker has to be same-origin, so a local shim loads Monaco's worker from the CDN.
  window.MonacoEnvironment = { getWorkerUrl: () => '/static/monaco-worker.js' };
  require.config({ paths: { vs: `${MONACO}/vs` } });
  require(['vs/editor/editor.main'], () => {
    editor = monaco.editor.create($('#editor'), {
      theme: 'vs-dark',
      automaticLayout: true,
      minimap: { enabled: false },
      fontSize: 14,
      scrollBeyondLastLine: false,
      padding: { top: 8 },
    });
    editor.onDidChangeModelContent(() => {
      if (challenge) store.set(codeKey(), editor.getValue());
    });
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, () => run('run'));
    editor.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyMod.Shift | monaco.KeyCode.Enter, () => run('submit'));
    resolve();
  });
});

const codeKey = () => `code:${challenge.slug}:${language}`;
const editorLanguage = (lang) => (lang === 'cuda' ? 'cpp' : 'python');

async function showChallenge(slug) {
  if (running) cancel();
  try {
    challenge = await api(`/api/challenges/${slug}`);
  } catch {
    return navigate('/challenges');
  }
  document.title = `${challenge.name} | LeetRL`;
  $('#title').textContent = challenge.name;
  renderMeta();
  // Statements and editorials are this repository's own HTML; the page's CSP blocks scripts anyway.
  $('#statement').innerHTML = challenge.html;
  renderMath($('#statement'));
  renderEditorial();
  $('#left').scrollTop = 0;
  $('#language').innerHTML = challenge.languages
    .map((l) => `<option value="${l}">${LANG_LABEL[l]}</option>`)
    .join('');
  const preferred = store.get('language');
  showTab(TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'description');
  $('#console').textContent = '';
  await editorReady;
  setLanguage(challenge.languages.includes(preferred) ? preferred : challenge.languages[0]);
}

function renderMeta() {
  const d = challenge.difficulty;
  const baseline =
    challenge.baseline_ms != null
      ? `<span class="baseline-tag" title="Median time of the reference implementation on this GPU">reference ${fmtMs(challenge.baseline_ms)}</span>`
      : '';
  $('#meta').innerHTML =
    `<span class="badge ${d}">${capitalize(d)}</span>` +
    challenge.tags.map((t) => `<span class="topic-tag">${esc(t)}</span>`).join('') +
    solvedTags(challenge) +
    baseline;
}

function setLanguage(lang, code) {
  language = lang;
  $('#language').value = lang;
  $('#filename').textContent = lang === 'cuda' ? 'solution.cu' : 'solution.py';
  $('#version').textContent = info.versions[lang];
  monaco.editor.setModelLanguage(editor.getModel(), editorLanguage(lang));
  editor.setValue(code ?? store.get(codeKey()) ?? challenge.starters[lang]);
}

$('#language').addEventListener('change', (e) => {
  store.set('language', e.target.value);
  setLanguage(e.target.value);
});

$('#reset').addEventListener('click', () => {
  if (confirm('Reset to the starter code? Your current code will be lost.')) {
    setLanguage(language, challenge.starters[language]);
  }
});

// ------------------------------------------------------------------ editorial
// The hints (collapsed <details>) are always visible; everything after them waits for a click.
function renderEditorial() {
  const html = challenge.editorial || '<p>No editorial yet.</p>';
  const split = html.indexOf('<h2>', html.indexOf('<h2>') + 1);
  $('#hints').innerHTML = split > 0 ? html.slice(0, split) : '';
  $('#editorial').innerHTML = split > 0 ? html.slice(split) : html;
  const langs = Object.keys(challenge.solutions);
  $('#solutions').innerHTML = langs.length
    ? `<h2>Solutions</h2>
       <div class="solution-bar">
         ${langs.map((l, i) => `<button class="chip chip-blue chip-mono ${i ? '' : 'active'}" data-solution="${l}">${LANG_LABEL[l]}</button>`).join('')}
         <span class="spacer"></span>
         <button class="chip chip-blue chip-mono" id="load-solution" title="Replace the editor's code with this solution">Load into editor</button>
       </div>
       <pre class="code" id="solution-code"></pre>`
    : '';
  const revealed = store.get(`editorial:${challenge.slug}`) === 'shown';
  $('#editorial-gate').hidden = revealed;
  $('#editorial-body').hidden = !revealed;
  renderMath($('#hints'));
  if (revealed) showEditorialBody();
  if (langs.length) showSolution(langs[0]);
}

function showEditorialBody() {
  $('#editorial-gate').hidden = true;
  $('#editorial-body').hidden = false;
  renderMath($('#editorial'));
}

$('#reveal').addEventListener('click', () => {
  store.set(`editorial:${challenge.slug}`, 'shown');
  showEditorialBody();
});

let shownSolution;
async function showSolution(lang) {
  shownSolution = lang;
  document.querySelectorAll('[data-solution]').forEach((b) => b.classList.toggle('active', b.dataset.solution === lang));
  const code = challenge.solutions[lang];
  $('#solution-code').textContent = code;
  await editorReady;
  if (shownSolution !== lang) return;
  $('#solution-code').innerHTML = await monaco.editor.colorize(code, editorLanguage(lang), { tabSize: 4 });
}

$('#solutions').addEventListener('click', (e) => {
  const button = e.target.closest('[data-solution]');
  if (button) return showSolution(button.dataset.solution);
  if (e.target.closest('#load-solution') && confirm('Load this solution into the editor? It replaces your current code.')) {
    store.set('language', shownSolution);
    setLanguage(shownSolution, challenge.solutions[shownSolution]);
  }
});

// ------------------------------------------------------------------ run / submit
function print(text, cls = '') {
  const out = $('#console');
  const line = document.createElement('div');
  line.className = cls;
  line.textContent = text || ' ';
  out.appendChild(line);
  out.scrollTop = out.scrollHeight;
}

function setRunning(value) {
  running = value;
  $('#run').disabled = $('#submit').disabled = value;
  $('#stop').hidden = !value;
}

const cancel = () =>
  fetch('/api/cancel', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });

async function run(mode) {
  if (running) return;
  setRunning(true);
  $('#console').textContent = '';
  try {
    const response = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ slug: challenge.slug, language, mode, code: editor.getValue() }),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      return print(error.error || `Request failed (${response.status}).`, 'err');
    }
    // The server streams one JSON event per line while the solution runs.
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split('\n');
      buffer = lines.pop();
      lines.forEach((line) => onEvent(JSON.parse(line)));
    }
  } catch {
    print('Lost connection to the local server.', 'err');
  } finally {
    setRunning(false);
  }
}

function onEvent(event) {
  if (event.type === 'out') return print(event.text);
  if (event.type === 'log') return print(event.text, event.cls);
  const ok = event.status === 'Accepted' || event.status === 'Example Passed';
  if (event.status === 'Cancelled') print('Cancelled', 'verdict dim');
  else if (event.runtime_ms != null) print(`✓ ${event.status} — ${fmtMs(event.runtime_ms)}`, 'verdict ok');
  else print(`${ok ? '✓' : '✗'} ${event.status}`, `verdict ${ok ? 'ok' : 'err'}`);
  if (event.runtime_ms != null && event.baseline_ms != null) {
    print(`${fmtSpeedup(event.baseline_ms / event.runtime_ms)} the speed of the reference implementation (${fmtMs(event.baseline_ms)})`, 'speedup');
    if (challenge.baseline_ms == null) {
      challenge.baseline_ms = event.baseline_ms;
      renderMeta();
    }
  }
  if (event.submission_id) {
    if (ok && !challenge.solved.includes(language)) {
      challenge.solved.push(language);
      renderMeta();
    }
    if (!$('#tab-submissions').hidden) loadSubmissions();
  }
}

$('#run').addEventListener('click', () => run('run'));
$('#submit').addEventListener('click', () => run('submit'));
$('#stop').addEventListener('click', cancel);
$('#copy').addEventListener('click', () => navigator.clipboard.writeText($('#console').innerText));

// ------------------------------------------------------------------ tabs + submissions
const TABS = ['description', 'editorial', 'submissions'];

// The tab is kept in the URL hash, so /challenges/<slug>#editorial links straight to it.
function showTab(tab) {
  document.querySelectorAll('[data-tab]').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  TABS.forEach((t) => ($(`#tab-${t}`).hidden = tab !== t));
  history.replaceState(null, '', location.pathname + (tab === 'description' ? '' : `#${tab}`));
  if (tab === 'submissions') loadSubmissions();
}

document.querySelectorAll('[data-tab]').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));

async function loadSubmissions() {
  const rows = await api(`/api/submissions?slug=${challenge.slug}`);
  if (!rows.length) {
    $('#tab-submissions').innerHTML = '<div class="empty">No submissions yet.</div>';
    return;
  }
  const best = {}; // fastest accepted runtime per language
  rows.forEach((r) => {
    if (r.runtime_ms != null) best[r.language] = Math.min(best[r.language] ?? Infinity, r.runtime_ms);
  });
  $('#tab-submissions').innerHTML = `
    <table class="subs">
      <thead><tr><th>Status</th><th>Language</th><th>Runtime</th><th>Speedup</th><th>Submitted</th><th></th></tr></thead>
      <tbody>${rows
        .map(
          (r) => `
        <tr data-id="${r.id}" title="Load this code into the editor">
          <td class="${r.status === 'Accepted' ? 'status-ok' : 'status-bad'}">${esc(r.status)}</td>
          <td>${LANG_LABEL[r.language]}</td>
          <td class="mono ${r.runtime_ms === best[r.language] ? 'best' : ''}">${r.runtime_ms != null ? fmtMs(r.runtime_ms) : '—'}</td>
          <td class="mono" title="Relative to the reference implementation">${r.runtime_ms != null && r.baseline_ms != null ? fmtSpeedup(r.baseline_ms / r.runtime_ms) : '—'}</td>
          <td class="mono">${esc(r.created_at)}</td>
          <td>${r.trace ? '<button class="chip chip-blue chip-mono" data-trace title="Open the performance trace in Perfetto">Trace</button>' : ''}</td>
        </tr>`,
        )
        .join('')}
      </tbody>
    </table>`;
}

$('#tab-submissions').addEventListener('click', async (e) => {
  const row = e.target.closest('tr[data-id]');
  if (row && e.target.closest('[data-trace]')) return openTrace(row.dataset.id);
  if (!row || !confirm('Load this submission into the editor? It replaces your current code.')) return;
  const submission = await api(`/api/submissions/${row.dataset.id}`);
  store.set('language', submission.language);
  setLanguage(submission.language, submission.code);
});

// Opens a submission's trace in the Perfetto UI. The trace is handed to the Perfetto tab with
// postMessage (Perfetto's documented deep-linking handshake) and is processed in the browser.
function openTrace(id) {
  const PERFETTO = 'https://ui.perfetto.dev';
  const tab = window.open(PERFETTO); // must happen synchronously in the click, or it is blocked
  if (!tab) return print('Pop-up blocked: allow pop-ups for this page to open traces in Perfetto.', 'warn');
  const trace = fetch(`/api/submissions/${id}/trace`).then((r) => r.arrayBuffer());
  const ping = setInterval(() => (tab.closed ? stop() : tab.postMessage('PING', PERFETTO)), 100);
  const stop = () => {
    clearInterval(ping);
    window.removeEventListener('message', onMessage);
  };
  const onMessage = async (e) => {
    if (e.source !== tab || e.data !== 'PONG') return;
    stop();
    const title = `${challenge.name} — submission ${id}`;
    tab.postMessage({ perfetto: { buffer: await trace, title, fileName: `leetrl-${id}.json` } }, PERFETTO);
  };
  window.addEventListener('message', onMessage);
}

// ------------------------------------------------------------------ resizable panels
function draggable(handle, onMove) {
  handle.addEventListener('pointerdown', (e) => {
    handle.setPointerCapture(e.pointerId);
    handle.addEventListener('pointermove', onMove);
    handle.addEventListener('pointerup', () => handle.removeEventListener('pointermove', onMove), { once: true });
  });
}
draggable($('#split-x'), (e) => {
  $('#left').style.width = `${e.clientX - $('#left').getBoundingClientRect().left}px`;
});
draggable($('#split-y'), (e) => {
  $('#console-panel').style.height = `${$('.right').getBoundingClientRect().bottom - e.clientY}px`;
});

// ------------------------------------------------------------------ start
api('/api/info').then((data) => {
  info = data;
  document.querySelectorAll('.gpu-name').forEach((el) => (el.textContent = info.gpu));
  route();
});
