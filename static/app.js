// ---------- helpers ----------
const $ = s => document.querySelector(s);
const esc = t => String(t ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const STOP = new Set('a an the of to in on for and or is are be by with at from as it this that what which who how when where can i my me do does did will shall would should must have has had any all about there their they them we you your if not no than then so such into under over per get got'.split(' '));
const terms = q => [...new Set((q.toLowerCase().match(/[a-z0-9%+]+/g) || []).filter(t => t.length > 2 && !STOP.has(t)))];
function highlight(text, q) {
  let html = esc(text);
  const ts = terms(q).map(t => t.replace(/[.*+?^${}()|[\]\\%]/g, '\\$&'));
  if (!ts.length) return html;
  return html.replace(new RegExp('\\b(' + ts.join('|') + ')\\w*', 'gi'), '<mark>$&</mark>');
}
const inline = t => esc(t).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/\[(\d+)\]/g, '<span class="cite">$1</span>');
function md(t) {
  let html = '', list = false;
  for (let line of t.split('\n')) {
    line = line.trim();
    const b = line.match(/^(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (b) { if (!list) { html += '<ul>'; list = true; } html += '<li>' + inline(b[1]) + '</li>'; continue; }
    if (list) { html += '</ul>'; list = false; }
    if (line) html += '<p>' + inline(line.replace(/^#{1,4}\s*/, '')) + '</p>';
  }
  return html + (list ? '</ul>' : '');
}
const pageLink = p => `/doc/KLH_Document.pdf#page=${p}`;
// PDF page(s) plus the number printed on the page (always PDF page + 1 in this document)
const pgl = pages => pages.length === 1 ? `p. ${pages[0]} (printed ${pages[0] + 1})`
  : `pp. ${pages[0]}-${pages.at(-1)} (printed ${pages[0] + 1}-${pages.at(-1) + 1})`;

// streaming ask: calls onDelta(textSoFar), resolves with final payload
async function askStream(question, onDelta, history = []) {
  const res = await fetch('/api/ask/stream', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question, history})});
  const reader = res.body.getReader(), dec = new TextDecoder();
  let buf = '', text = '', final = null;
  for (;;) {
    const {value, done} = await reader.read(); if (done) break;
    buf += dec.decode(value, {stream:true});
    let i; while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1); if (!line) continue;
      const ev = JSON.parse(line);
      if (ev.type === 'delta') { text += ev.text; onDelta && onDelta(text); } else final = ev;
    }
  }
  return final || {answer: text, sources: [], found: !!text};
}

// ---------- router ----------
const loaded = {};
function route() {
  const page = (location.hash.replace('#/', '') || 'ask').split('?')[0];
  const known = ['ask', 'how', 'kb', 'eval'].includes(page) ? page : 'ask';
  document.querySelectorAll('.page').forEach(p => p.hidden = p.id !== 'page-' + known);
  document.querySelectorAll('.nav a').forEach(a => a.classList.toggle('active', a.dataset.page === known));
  if (!loaded[known]) { loaded[known] = true; ({how: initHow, kb: initKb, eval: initEval}[known] || (() => {}))(); }
}
addEventListener('hashchange', route);

// ---------- ASK ----------
const TOPICS = {
  'Attendance': ['What is the minimum attendance needed for course promotion and to write the semester-end exam?',
                 'I have 78% attendance because of a medical emergency. Can I write the semester-end exam?'],
  'Grading': ['Under absolute grading, what letter grade and grade point does 72% get?',
              'What are the conditions for First Class with Distinction?'],
  'Registration': ['What is the maximum number of credits I can register for in a regular semester and in the summer term?',
                   'Can I change my branch? Who is eligible?'],
  'Exams': ['Who is eligible for a betterment exam, and how does it affect an Honors degree?',
            'What are the penalties for impersonation in an examination?'],
};
const chat = $('#chat'), scroller = $('#scroller'), form = $('#form'), q = $('#q'), send = $('#send');
$('#topics').innerHTML = Object.entries(TOPICS).map(([k, qs]) =>
  `<div class="topic"><h4>${k}</h4>${qs.map(x => `<button type="button">${esc(x)}</button>`).join('')}</div>`).join('');
$('#topics').addEventListener('click', e => { if (e.target.tagName === 'BUTTON') { q.value = e.target.textContent; form.requestSubmit(); } });

const answers = [];
function showEvidence(idx, flashRef) {
  const a = answers[idx]; if (!a) return;
  document.querySelectorAll('.a-card').forEach(c => c.classList.toggle('active', +c.dataset.idx === idx));
  const ev = $('#evBody');
  $('#evMeta').textContent = a.sources.length ? `${a.sources.length} passage${a.sources.length > 1 ? 's' : ''}` : '';
  if (!a.sources.length) { ev.innerHTML = `<p class="empty">${a.found === false ? 'No passage in the regulations covers this question.' : 'No passages cited.'}</p>`; return; }
  ev.innerHTML = a.sources.map(s => `
    <div class="ev" id="ev-${s.ref}">
      <div class="ev-h"><span class="ev-n">${s.ref}</span><span class="ev-s" title="${esc(s.section)}">${esc(s.section)}</span>
        <a class="ev-p" href="${pageLink(s.pages[0])}" target="_blank" title="Open the PDF at this page">${s.page_label} ↗</a></div>
      <div class="ev-x">${highlight(s.excerpt, a.question)}</div>
    </div>`).join('');
  ev.querySelectorAll('.ev-x').forEach(x => x.onclick = () => x.classList.toggle('open'));
  if (flashRef) { const el = $('#ev-' + flashRef); if (el) { el.scrollIntoView({block:'nearest'}); el.classList.add('flash'); setTimeout(() => el.classList.remove('flash'), 1200); } }
}

form.addEventListener('submit', async e => {
  e.preventDefault();
  const question = q.value.trim(); if (!question || send.disabled) return;
  $('#hero')?.remove();
  q.value = ''; q.style.height = 'auto'; send.disabled = true;
  const wrap = document.createElement('div'); wrap.className = 'msg';
  const idx = answers.length;
  wrap.innerHTML = `<div class="q-bubble">${esc(question)}</div>
    <div class="msg"><div class="a-card" data-idx="${idx}"><span class="typing"><span></span><span></span><span></span></span></div></div>`;
  chat.appendChild(wrap); scroller.scrollTop = scroller.scrollHeight;
  const card = wrap.querySelector('.a-card');
  let r;
  // the last two answered turns, so follow-ups like "and in the summer term?" keep their context
  const history = answers.filter(a => a && a.found).slice(-2).map(a => ({q: a.interpreted_as || a.question, a: a.answer}));
  try { r = await askStream(question, text => { card.innerHTML = md(text); scroller.scrollTop = scroller.scrollHeight; }, history); }
  catch (err) { r = {answer: 'The server did not answer. Check that app.py is running, then ask again.', sources: [], found: false}; }
  r.question = question; answers[idx] = r;
  const tabs = r.sources.map(s => `<span class="ptab" data-ref="${s.ref}"><b>${s.ref}</b>${esc(s.section)}<span class="pg">${s.page_label}</span></span>`).join('');
  card.innerHTML = md(r.answer) + (tabs ? `<div class="tabs">${tabs}</div>` : '') +
    (r.latency_ms ? `<div class="meta">${r.interpreted_as ? 'Read as: "' + esc(r.interpreted_as) + '" · ' : ''}${(r.latency_ms / 1000).toFixed(1)} s${r.best_similarity ? ' · relevance ' + r.best_similarity.toFixed(2) : ''}</div>` : '');
  if (r.found === false) card.classList.add('na');
  card.onclick = e => { const t = e.target.closest('.ptab,.cite'); showEvidence(idx, t ? (t.dataset.ref || t.textContent) : null); };
  showEvidence(idx);
  send.disabled = false; q.focus();
  scroller.scrollTop = Math.max(0, wrap.offsetTop - 16);
});
q.addEventListener('input', () => { q.style.height = 'auto'; q.style.height = Math.min(q.scrollHeight, 140) + 'px'; });
q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });

// ---------- HOW IT WORKS ----------
const arrow = '<div class="arrow"><svg viewBox="0 0 24 24"><path d="M5 12h13M13 6l6 6-6 6"/></svg></div>';
const step = (k, t, d, n) => `<div class="step"><div class="k">${k}</div><div class="t">${t}</div><div class="d">${d}</div>${n ? `<div class="n">${n}</div>` : ''}</div>`;
let STATS = null;
const getStats = async () => STATS || (STATS = await (await fetch('/api/stats')).json());
async function initHow() {
  const s = await getStats();
  $('#flowIndex').innerHTML = [
    step('Source', 'Regulations PDF', 'KLH_Document.pdf, the only knowledge source', `${s.pages} pages`),
    step('Parse', 'Text, tables, OCR', 'PyMuPDF reads text and vector tables; RapidOCR reads image tables cell by cell', `${s.sections} sections · ${s.tables} tables`),
    step('Chunk', 'Section-aware chunks', 'Never cross a section; tables kept whole', `${s.chunks} chunks · ~${s.avg_chunk_chars} chars`),
    step('Embed', 'bge-small-en-v1.5', 'Normalised sentence vectors', `${s.dim} dimensions`),
    step('Store', 'ChromaDB', 'Persistent collection, cosine distance', 'chroma_db/'),
  ].join(arrow);
  $('#flowAnswer').innerHTML = [
    step('Input', 'Your question', 'Plain English, any wording'),
    `<div class="step par"><div><div class="k">Meaning</div><div class="t">Dense search</div><div class="d">bge query vector → ChromaDB top 12</div></div>
       <div><div class="k">Keywords</div><div class="t">BM25 search</div><div class="d">exact terms → top 12</div></div></div>`,
    step('Merge', 'Rank fusion', 'Reciprocal Rank Fusion of both lists', `k=${s.rrf_k} · keep top ${s.top_k}`),
    step('Gate', 'Relevance check', 'Too far from every passage → "not available"', `similarity ≥ ${s.threshold}`),
    step('Generate', 'Grounded LLM', 'Answers only from the numbered passages, citing [n]', 'Claude'),
    step('Output', 'Cited answer', 'Section name and PDF page for each fact'),
  ].join(arrow);
  runTrace();
}
async function runTrace() {
  const question = $('#traceQ').value.trim(); if (!question) return;
  $('#traceOut').innerHTML = '<p class="empty">Tracing…</p>';
  const t = await (await fetch('/api/trace', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question})})).json();
  const ok = t.best_similarity >= t.threshold;
  const maxB = Math.max(...t.bm25.map(x => x.score), 1), maxF = Math.max(...t.fused.map(x => x.rrf), 0.0001);
  const row = (x, val, w, cls = '') => `<div class="trow"><div class="nm">${esc(x.section)} <small>p.${x.pages.join(',')}</small></div><div class="bar ${cls}" title="${val}"><i style="width:${Math.max(4, w * 100)}%"></i></div></div>`;
  $('#traceOut').innerHTML = `<span class="gate ${ok ? 'ok' : 'no'}">${ok ? 'Passes' : 'Fails'} relevance gate · best similarity ${t.best_similarity.toFixed(3)} (needs ${t.threshold})</span>
    <div class="trace-cols">
      <div class="tcol"><h4>Meaning · dense</h4>${t.dense.slice(0, 7).map(x => row(x, x.sim, x.sim)).join('')}</div>
      <div class="tcol"><h4>Keywords · BM25</h4>${t.bm25.slice(0, 7).map(x => row(x, x.score, x.score / maxB, 'k')).join('') || '<p class="empty">No keyword matches.</p>'}</div>
      <div class="tcol"><h4>Fused · sent to LLM</h4>${t.fused.map(x => row(x, x.rrf, x.rrf / maxF)).join('')}</div>
    </div>`;
}
$('#traceForm').addEventListener('submit', e => { e.preventDefault(); runTrace(); });

// ---------- KNOWLEDGE BASE ----------
let CHUNKS = [];
async function initKb() {
  const [s, c] = await Promise.all([getStats(), fetch('/api/chunks').then(r => r.json())]);
  CHUNKS = c;
  $('#kbStats').innerHTML = [[s.pages, 'PDF pages'], [s.sections, 'sections'], [s.chunks, 'chunks indexed'], [s.tables, 'table chunks']]
    .map(([n, l]) => `<div class="stat"><b>${n}</b><span>${l}</span></div>`).join('');
  const list = $('#kbSections');
  list.innerHTML = s.section_list.map(x => `<li data-s="${esc(x.section)}"><span>${esc(x.section)}</span><small>${x.chunks} · p.${x.pages[0]}${x.pages.length > 1 ? '–' + x.pages.at(-1) : ''}</small></li>`).join('');
  list.onclick = e => { const li = e.target.closest('li'); if (!li) return; list.querySelectorAll('li').forEach(l => l.classList.toggle('active', l === li)); $('#kbFilter').value = ''; renderChunks(CHUNKS.filter(c => c.section === li.dataset.s)); };
  $('#kbFilter').oninput = e => { const v = e.target.value.trim().toLowerCase(); if (v.length < 2) return; list.querySelectorAll('li').forEach(l => l.classList.remove('active')); renderChunks(CHUNKS.filter(c => c.text.toLowerCase().includes(v)), v); };
  list.querySelector('li')?.click();
}
function renderChunks(cs, query = '') {
  $('#kbView').innerHTML = cs.length ? cs.map(c => `<div class="chunk"><div class="chunk-h">${c.id} · ${esc(c.section)} · <a class="ev-p" href="${pageLink(c.pages[0])}" target="_blank">${pgl(c.pages)} ↗</a>${c.has_table ? '<span class="pill tbl">table</span>' : ''}</div>
    <pre>${query ? highlight(c.text.split('\n').slice(1).join('\n'), query) : esc(c.text.split('\n').slice(1).join('\n'))}</pre></div>`).join('')
    : '<p class="empty">No chunk contains that text. Try a shorter word.</p>';
}

// ---------- EVALUATION ----------
let TEST = null;
async function initEval() {
  TEST = await (await fetch('/api/testset')).json();
  const row = (q, i, id) => `<div class="erow" id="${id}"><div class="erow-h"><span class="erow-n">${i}</span><span class="erow-q">${esc(q)}</span>
    <button class="btn btn-ghost" data-run="${id}">Run</button><span class="st">not run</span></div><div class="erow-a"></div></div>`;
  $('#evalHandout').innerHTML = TEST.handout.map((q, i) => row(q, 'Q' + (i + 1), 'h' + i)).join('');
  $('#evalOos').innerHTML = TEST.out_of_scope.map((q, i) => row(q, 'O' + (i + 1), 'o' + i)).join('');
  document.querySelectorAll('[data-run]').forEach(b => b.onclick = () => runOne(b.dataset.run));
  updateEvalStats();
}
const evalRes = {};
function qFor(id) { return id[0] === 'h' ? TEST.handout[+id.slice(1)] : TEST.out_of_scope[+id.slice(1)]; }
async function runOne(id) {
  const el = $('#' + id), st = el.querySelector('.st');
  st.className = 'st run'; st.textContent = 'running…';
  const r = await askStream(qFor(id));
  evalRes[id] = r;
  st.className = 'st ' + (r.found ? 'ok' : 'na'); st.textContent = (r.found ? 'answered' : 'not available') + ` · ${(r.latency_ms / 1000).toFixed(1)} s`;
  el.querySelector('.erow-a').innerHTML = md(r.answer) + (r.sources.length ? `<div class="tabs">${r.sources.map(s => `<a class="ptab" href="${pageLink(s.pages[0])}" target="_blank"><b>${s.ref}</b>${esc(s.section)}<span class="pg">${s.page_label}</span></a>`).join('')}</div>` : '');
  updateEvalStats();
}
function updateEvalStats() {
  const ids = Object.keys(evalRes), h = ids.filter(i => i[0] === 'h'), o = ids.filter(i => i[0] === 'o');
  const cited = h.filter(i => evalRes[i].found && evalRes[i].sources.length).length;
  const refused = o.filter(i => !evalRes[i].found).length;
  const lat = ids.length ? (ids.reduce((a, i) => a + (evalRes[i].latency_ms || 0), 0) / ids.length / 1000).toFixed(1) + ' s' : '–';
  $('#evalStats').innerHTML = [[`${h.length}/${TEST.handout.length}`, 'handout queries run'], [`${cited}/${h.length || 0}`, 'answered with citations'],
    [`${refused}/${o.length || 0}`, 'out-of-scope refused'], [lat, 'average response time']].map(([n, l]) => `<div class="stat"><b>${n}</b><span>${l}</span></div>`).join('');
}
$('#runAll').onclick = async () => {
  const b = $('#runAll'); b.disabled = true; b.textContent = 'Running…';
  for (const id of [...TEST.handout.map((_, i) => 'h' + i), ...TEST.out_of_scope.map((_, i) => 'o' + i)]) await runOne(id);
  b.disabled = false; b.textContent = 'Run again';
};

route();
