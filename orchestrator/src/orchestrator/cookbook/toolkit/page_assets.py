"""Stylesheet and script of the generated recipe page (see make_page.py)."""

# CSS copied from page1.html, with three additions marked
# "ADDED": underline support (.w.u, .legend .u-sample), multi-recipe
# headings (.recipe-heading), and single-column mode (main.single),
# plus a TIGHTENED pass: smaller transcription type, tighter spacing,
# and a print stylesheet fitting one A4 page.
CSS = r"""  :root { --paper:#f6f1e6; --card:#fdfbf6; --ink:#26221c; --muted:#6f675a; --line:#ddd3bd; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--paper); color:var(--ink); font-family:Georgia, 'Times New Roman', serif; }
  header { padding:0.7rem 1.1rem 0.4rem; }
  header h1 { margin:0; font-size:1.45rem; font-weight:normal; }
  header p { margin:0.2rem 0 0; color:var(--muted); font-size:0.88rem; }
  main { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:1.1rem; padding:0.8rem 1.1rem 1.2rem; align-items:start; }
  @media (max-width: 860px) { main { grid-template-columns:1fr; } }
  .scan-wrap { position:relative; background:var(--card); border:1px solid var(--line); padding:0.45rem; }
  .scan-wrap img { display:block; width:100%; height:auto; }
  .checks { position:absolute; top:0.7rem; right:0.7rem; background:rgba(253,251,246,.92); border:1px solid var(--line); padding:0.35rem 0.5rem; font-size:0.85rem; line-height:1.45; }
  .checks label { display:block; cursor:pointer; }
  .views { display:flex; gap:0.4rem; padding:0.4rem 0.4rem 0.1rem; }
  .views button { font-family:inherit; font-size:0.82rem; background:transparent; border:1px solid var(--line); padding:0.22rem 0.55rem; cursor:pointer; color:var(--ink); }
  .views button.active { background:var(--ink); color:var(--paper); border-color:var(--ink); }
  .transcription { background:var(--card); border:1px solid var(--line); padding:0.8rem 1rem; }
  .transcription h2 { font-size:1rem; font-weight:normal; border-bottom:1px solid var(--line); padding-bottom:0.2rem; margin:0.85rem 0 0.45rem; }
  .transcription h2:first-child { margin-top:0; }
  .line { margin-bottom:0.4rem; }
  .pl { font-size:1rem; line-height:1.35; }
  .en { color:var(--muted); font-size:0.88rem; margin-top:0.1rem; }
  .note { color:#a33b3b; font-size:0.8rem; }
  .w { border-bottom:2px solid transparent; }
  .cert-high { border-bottom-color:#9cc49e; }
  .cert-medium { border-bottom-color:#e6cf7a; }
  .cert-low { border-bottom-color:#e08a8a; }
  .legend { font-size:0.8rem; color:var(--muted); margin-bottom:0.35rem; }
  .swatch { display:inline-block; width:0.8em; border-bottom:2px solid; vertical-align:baseline; }
  .notes-section { background:var(--card); border:1px solid var(--line); padding:0.7rem 0.9rem; margin:0 1.1rem 0.9rem; }
  .notes-section h2 { font-size:1rem; font-weight:normal; margin:0 0 0.35rem; }
  .notes-section ul { margin:0; padding-left:1.2rem; line-height:1.45; font-size:0.92rem; }
  .comments { background:var(--card); border:1px solid var(--line); padding:0.7rem 0.9rem; margin:0 1.1rem 1.2rem; }
  .comments h2 { font-size:1rem; font-weight:normal; margin:0 0 0.35rem; }
  .comments textarea { width:100%; min-height:3.5rem; font-family:inherit; font-size:0.95rem; padding:0.5rem; border:1px solid var(--line); background:#fff; resize:vertical; }
  .comments button { font-family:inherit; font-size:0.88rem; margin-top:0.4rem; padding:0.35rem 0.9rem; border:1px solid var(--ink); background:transparent; cursor:pointer; }
  #comment-list { list-style:none; padding:0; margin:0.7rem 0 0; }
  #comment-list li { border-top:1px solid var(--line); padding:0.35rem 0; font-size:0.92rem; }
  #comment-list .when { color:var(--muted); font-size:0.8rem; margin-left:0.5rem; }
  footer { padding:0 1.1rem 1.2rem; color:var(--muted); font-size:0.8rem; }
  /* ADDED: grandma's underlining (not present in page1.html). */
  .w.u { text-decoration:underline; text-underline-offset:0.18em; }
  .legend .u-sample { text-decoration:underline; text-underline-offset:0.18em; }
  /* ADDED: heading separating recipes on a multi-recipe scan. */
  .recipe-heading { font-size:1.12rem; margin:1rem 0 0.45rem; border-bottom:2px solid var(--line); padding-bottom:0.2rem; }
  .recipe-heading:first-child { margin-top:0; }
  /* ADDED: single-column mode when there is no scan image. */
  main.single { grid-template-columns:1fr; }
  /* TIGHTENED print: fit the whole page (scan + transcription) on one A4 sheet. */
  @page { margin: 10mm; }
  @media print {
    body { background:#fff; }
    header { padding:0.3rem 0.4rem 0.15rem; }
    header h1 { font-size:1.2rem; }
    header p { font-size:0.8rem; }
    main { grid-template-columns:36% 1fr; gap:0.6rem; padding:0.3rem 0.4rem; }
    .scan-wrap { padding:0.3rem; }
    .scan-wrap img { width:auto; max-width:100%; max-height:225mm; }
    .checks, .views, .comments { display:none; }
    .transcription { padding:0.55rem 0.7rem; }
    .pl { font-size:0.92rem; line-height:1.3; }
    .line { margin-bottom:0.3rem; }
    .transcription h2 { margin:0.6rem 0 0.3rem; }
    .recipe-heading { margin:0.7rem 0 0.3rem; }
    .notes-section { margin:0.4rem 0.4rem; padding:0.55rem 0.7rem; }
    footer { padding:0 0.4rem 0.3rem; }
  }
"""

JS_TEMPLATE = r"""  const KEY = __KEY__;
  const state = JSON.parse(localStorage.getItem(KEY) || '{"sprawdzone":false,"ugotowane":false,"comments":[]}');
  const save = () => localStorage.setItem(KEY, JSON.stringify(state));
  const renderComments = () => {
    const ul = document.getElementById('comment-list');
    ul.innerHTML = state.comments.map(c =>
      `<li>${c.text.replace(/</g,'&lt;')} <span class="when">${c.when}</span></li>`).join('');
  };
  document.getElementById('check-sprawdzone').checked = state.sprawdzone;
  document.getElementById('check-ugotowane').checked = state.ugotowane;
  document.getElementById('check-sprawdzone').addEventListener('change', e => { state.sprawdzone = e.target.checked; save(); });
  document.getElementById('check-ugotowane').addEventListener('change', e => { state.ugotowane = e.target.checked; save(); });
  document.querySelectorAll('.views button').forEach(b => b.addEventListener('click', () => {
    document.querySelectorAll('.views button').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    document.getElementById('scan').src = b.dataset.view;
  }));
  document.getElementById('comment-add').addEventListener('click', () => {
    const ta = document.getElementById('comment-text');
    const text = ta.value.trim();
    if (!text) return;
    state.comments.push({ text, when: new Date().toLocaleString('pl-PL') });
    ta.value = ''; save(); renderComments();
  });
  renderComments();"""
