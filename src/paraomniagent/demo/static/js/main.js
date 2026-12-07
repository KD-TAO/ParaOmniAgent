// Wiring: the form, the live multi-turn run, and the exports.
//
// Every piece of server or user text reaches the page through textContent.

import {
  cancelRun, getConfig, getTrajectory, mediaUrl, openEvents, releaseRun,
  sendFollowup, startRun, videoUrl,
} from './api.js';
import { byId, clear, css, el, on, setText, show } from './dom.js';
import {
  GOOD_STATUS, formatModelName, hms, letterFor, renderMarkdown, statusText,
} from './format.js';
import { ConversationState } from './model.js';
import { Trace } from './trace.js';
import { isSafeZipPath, makeZip } from './zip.js';

const MAX_OPTIONS = 26;
const MIN_OPTIONS = 2;
const MAX_OPTION_CHARS = 500;
const MAX_ZIP_FILES = 5000;
const DEFAULT_MAX_QUESTION_CHARS = 2000;
const RUN_HASH_RE = /^#run=([0-9a-f]{32})$/;

const ui = {};
let config = null;
let session = null;        // the run on screen
let starting = false;

// ───────────────────────────────────────────────────────── boot

function collect() {
  const ids = ['setup', 'run', 'boot-error', 'run-form', 'video-input', 'drop',
    'drop-empty', 'drop-file', 'drop-name', 'drop-meta', 'video-hint', 'video-preview',
    'question', 'question-count', 'options-block', 'options-list', 'add-option', 'options-hint',
    'key-missing', 'form-error', 'upload-progress', 'upload-bar', 'upload-text', 'run-button',
    'q-text', 'q-len', 'q-model', 'q-opts',
    'run-status', 'run-file', 'cancel-button', 'json-button', 'zip-button', 'new-button',
    'run-notices', 'source-video',
    'followup-form', 'followup-input', 'followup-count', 'followup-hint',
    'followup-send', 'followup-error',
    'trace-scroll', 'turns', 'answer-card', 'answer-letter', 'answer-text',
    'answer-toggle', 'answer-note', 'followups', 'follow-button', 'home-link'];
  for (const id of ids) ui[camel(id)] = byId(id);
}

const camel = (id) => id.replace(/-([a-z])/g, (_, c) => c.toUpperCase());

function maxQuestionChars() {
  return (config && Number(config.max_question_chars)) || DEFAULT_MAX_QUESTION_CHARS;
}

function readRunHash() {
  if (typeof window === 'undefined' || !window.location) return null;
  const match = RUN_HASH_RE.exec(window.location.hash || '');
  return match ? match[1] : null;
}

function setRunHash(runId) {
  if (typeof window === 'undefined' || !window.history || !window.location) return;
  const nextHash = runId ? `#run=${runId}` : '';
  if (window.location.hash === nextHash) return;
  const url = `${window.location.pathname}${window.location.search}${nextHash}`;
  try {
    window.history.replaceState(null, '', url);
  } catch (err) {
    /* ignore restricted history environments */
  }
}

async function boot() {
  wireForm();
  wireRunView();
  try {
    config = await getConfig();
  } catch (error) {
    setText(ui.bootError, `The server configuration could not be read: ${error.message}`);
    show(ui.bootError, true);
    show(ui.setup, true);
    return;
  }
  applyConfig();
  const savedRunId = readRunHash();
  if (savedRunId) {
    openRun(savedRunId, { restored: true });
    return;
  }
  show(ui.setup, true);
}

function applyConfig() {
  const maxChars = maxQuestionChars();
  ui.question.maxLength = maxChars;
  ui.followupInput.maxLength = maxChars;
  updateQuestionCount();
  updateFollowupCount();
  setText(ui.videoHint,
    `${(config.video_suffixes || []).join(', ')} · up to ${config.max_upload_mb} MB · `
    + `up to ${config.max_duration_min} minutes`);
  const missingKey = !config.server_key;
  setText(
    ui.keyMissing,
    missingKey
      ? 'Set DASHSCOPE_API_KEY in your environment or .env file and restart paraomniagent demo.'
      : '',
  );
  show(ui.keyMissing, missingKey);
  setText(byId('options-hint'),
    `${MIN_OPTIONS} to ${MAX_OPTIONS} options, each up to ${MAX_OPTION_CHARS} characters.`);
}

function updateQuestionCount() {
  setText(ui.questionCount, `${ui.question.value.length} / ${maxQuestionChars()}`);
}

function updateFollowupCount() {
  setText(ui.followupCount, `${ui.followupInput.value.length} / ${maxQuestionChars()}`);
}

// ───────────────────────────────────────────────────────── the form

function wireForm() {
  // video
  on(ui.videoInput, 'change', () => pickVideo(ui.videoInput.files[0] || null));
  for (const type of ['dragenter', 'dragover']) {
    on(ui.drop, type, (event) => {
      event.preventDefault();
      ui.drop.classList.add('over');
    });
  }
  for (const type of ['dragleave', 'drop']) {
    on(ui.drop, type, (event) => {
      event.preventDefault();
      ui.drop.classList.remove('over');
    });
  }
  on(ui.drop, 'drop', (event) => {
    const file = event.dataTransfer && event.dataTransfer.files[0];
    if (!file) return;
    try {
      const transfer = new DataTransfer();
      transfer.items.add(file);
      ui.videoInput.files = transfer.files;
    } catch (err) {
      /* older browsers: the file still works, the input just stays empty */
    }
    pickVideo(file);
  });

  // question
  on(ui.question, 'input', updateQuestionCount);
  updateQuestionCount();

  // answer format
  for (const radio of document.querySelectorAll('input[name=answer-format]')) {
    on(radio, 'change', () => {
      const choice = radio.value === 'choice' && radio.checked;
      show(ui.optionsBlock, choice);
      if (choice && ui.optionsList.children.length === 0) {
        addOption();
        addOption();
      }
    });
  }
  on(ui.addOption, 'click', () => addOption(true));

  on(ui.runForm, 'submit', submitRun);
}

function pauseMedia(root) {
  if (!root) return;
  const targets = [];
  if (typeof root.pause === 'function') targets.push(root);
  if (typeof root.querySelectorAll === 'function') {
    targets.push(...root.querySelectorAll('video, audio'));
  }
  for (const media of targets) {
    try {
      if (typeof media.pause === 'function') media.pause();
    } catch (err) {
      /* ignore playback errors on hidden or detached media elements */
    }
  }
}

function pickVideo(file) {
  pauseMedia(ui.videoPreview);
  if (ui.previewUrl) {
    URL.revokeObjectURL(ui.previewUrl);
    ui.previewUrl = null;
  }
  ui.videoFile = file || null;
  show(ui.dropEmpty, !file);
  show(ui.dropFile, Boolean(file));
  show(ui.videoPreview, Boolean(file));
  if (!file) {
    ui.videoPreview.removeAttribute('src');
    return;
  }
  setText(ui.dropName, file.name);
  setText(ui.dropMeta, `${(file.size / (1024 * 1024)).toFixed(1)} MB`);
  ui.previewUrl = URL.createObjectURL(file);
  ui.videoPreview.src = ui.previewUrl;
}

function addOption(focus) {
  const rows = ui.optionsList.children;
  if (rows.length >= MAX_OPTIONS) return;
  const row = el('li', 'option-row', ui.optionsList);
  const letter = el('span', 'option-letter mono', row);
  const input = el('input', null, row);
  input.type = 'text';
  input.maxLength = MAX_OPTION_CHARS;
  input.placeholder = 'Option text';
  const remove = el('button', 'btn ghost small option-remove', row, 'Remove');
  remove.type = 'button';
  on(remove, 'click', () => {
    row.remove();
    relabelOptions();
  });
  relabelOptions();
  if (focus) input.focus();
}

function relabelOptions() {
  [...ui.optionsList.children].forEach((row, index) => {
    const letter = letterFor(index);
    setText(row.querySelector('.option-letter'), letter);
    const input = row.querySelector('input');
    input.setAttribute('aria-label', `Option ${letter}`);
  });
  show(ui.addOption, ui.optionsList.children.length < MAX_OPTIONS);
}

function readOptions() {
  const choice = document.querySelector('input[name=answer-format]:checked').value === 'choice';
  if (!choice) return [];
  return [...ui.optionsList.querySelectorAll('input')]
    .map((input) => input.value.trim())
    .filter(Boolean);
}

function formError(message) {
  setText(ui.formError, message || '');
  show(ui.formError, Boolean(message));
  if (message) ui.formError.scrollIntoView({ block: 'nearest' });
}

async function submitRun(event) {
  event.preventDefault();
  if (starting) return;
  formError('');
  const file = ui.videoFile;
  const question = ui.question.value.trim();
  const options = readOptions();

  if (!file) return formError('Choose a video file.');
  const suffixes = config.video_suffixes || [];
  const suffix = file.name.includes('.') ? file.name.slice(file.name.lastIndexOf('.')).toLowerCase() : '';
  if (suffixes.length && !suffixes.includes(suffix)) {
    return formError(`Supported videos: ${suffixes.join(', ')}.`);
  }
  if (config.max_upload_mb && file.size > config.max_upload_mb * 1024 * 1024) {
    return formError(`The video is larger than ${config.max_upload_mb} MB.`);
  }
  if (!question) return formError('Ask a question.');
  if (options.length && (options.length < MIN_OPTIONS || options.length > MAX_OPTIONS)) {
    return formError(`A multiple-choice question needs ${MIN_OPTIONS} to ${MAX_OPTIONS} options.`);
  }

  pauseMedia(ui.videoPreview);
  starting = true;
  ui.runButton.disabled = true;
  setText(ui.runButton, 'Uploading…');
  show(ui.uploadProgress, true);
  setProgress(0, file.size);
  try {
    const runId = await startRun({
      video: file,
      question,
      options,
      onProgress: setProgress,
    });
    openRun(runId, { videoFile: file, question, options });
  } catch (error) {
    formError(error && error.message ? error.message : 'The run could not be started.');
  } finally {
    starting = false;
    ui.runButton.disabled = false;
    setText(ui.runButton, 'Run the agent');
    show(ui.uploadProgress, false);
  }
}

function setProgress(loaded, total) {
  const pct = total > 0 ? Math.min(100, (loaded / total) * 100) : 0;
  css(ui.uploadBar, 'width', `${pct}%`);
  setText(ui.uploadText, `${pct.toFixed(0)}% of ${(total / (1024 * 1024)).toFixed(1)} MB`);
}

// ───────────────────────────────────────────────────────── the run view

function wireRunView() {
  on(ui.newButton, 'click', () => leaveRun());
  on(ui.cancelButton, 'click', doCancel);
  on(ui.jsonButton, 'click', downloadJson);
  on(ui.zipButton, 'click', downloadZip);
  on(ui.followButton, 'click', () => {
    const next = !(session && session.follow);
    setFollow(next);
    if (next) scrollTraceToBottom({ smooth: true });
  });
  on(ui.answerToggle, 'click', () => {
    if (!session) return;
    const view = session.exchanges.get(1);
    if (view) toggleAnswer(view);
  });
  on(ui.followupInput, 'input', () => {
    updateFollowupCount();
    syncFollowupControls();
  });
  on(ui.followupInput, 'keydown', (event) => {
    if (event.key !== 'Enter' || event.shiftKey) return;
    if (event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    submitFollowup();
  });
  on(ui.followupForm, 'submit', (event) => {
    event.preventDefault();
    submitFollowup();
  });
  const cancelAutoScroll = () => { if (session) session.autoScrollUntil = 0; };
  on(ui.traceScroll, 'wheel', cancelAutoScroll, { passive: true });
  on(ui.traceScroll, 'touchmove', cancelAutoScroll, { passive: true });
  on(ui.traceScroll, 'pointerdown', cancelAutoScroll, { passive: true });
  on(ui.traceScroll, 'scroll', () => {
    if (!session || session.finished) return;
    if (performance.now() < (session.autoScrollUntil || 0)) return;
    const box = ui.traceScroll;
    if (box.scrollHeight <= box.clientHeight + 2) return;
    const distance = box.scrollHeight - box.scrollTop - box.clientHeight;
    if (distance > 36 && session.follow) {
      setFollow(false);
    } else if (distance <= 12 && !session.follow) {
      setFollow(true);
    }
  }, { passive: true });
  on(ui.homeLink, 'click', (event) => {
    event.preventDefault();
    leaveRun();
  });
}

function createPrimaryView() {
  return {
    turn: 1,
    root: null,
    trace: ui.trace,
    turnsEl: ui.turns,
    answerCard: ui.answerCard,
    answerLetter: ui.answerLetter,
    answerText: ui.answerText,
    answerToggle: ui.answerToggle,
    answerNote: ui.answerNote,
    noticesEl: ui.runNotices,
    noticesSeen: new Set(),
    answerExpanded: false,
  };
}

function ensureExchangeView(current, turnNo, question) {
  const key = Math.max(1, Number(turnNo) || 1);
  let view = current.exchanges.get(key);
  if (view) {
    if (key > 1 && question && view.questionEl && !view.questionEl.textContent) {
      setText(view.questionEl, question);
    }
    return view;
  }
  const root = el('section', 'followup-exchange', ui.followups);
  const divider = el('div', 'followup-divider', root);
  el('span', 'followup-badge', divider, `Follow-up ${key - 1}`);
  const questionEl = el('p', 'followup-question', divider, question || '');
  const turnsEl = el('ol', 'turns', root);
  const trace = new Trace(turnsEl, { idPrefix: `turn-${key}` });

  const answerCard = el('div', 'answer-card', root);
  show(answerCard, false);
  el('span', 'answer-lab', answerCard, 'Answer');
  const main = el('div', 'answer-main', answerCard);
  const answerLetter = el('span', 'answer-letter mono', main);
  show(answerLetter, false);
  const body = el('div', 'answer-body', main);
  const answerTextId = `answer-text-${key}`;
  const answerText = el('div', 'answer-text', body);
  answerText.id = answerTextId;
  const answerToggle = el('button', 'answer-toggle', body, 'Show full answer');
  answerToggle.type = 'button';
  answerToggle.setAttribute('aria-expanded', 'false');
  answerToggle.setAttribute('aria-controls', answerTextId);
  show(answerToggle, false);
  const answerNote = el('p', 'answer-note', answerCard);
  show(answerNote, false);

  const noticesEl = el('div', 'exchange-notices', root);

  view = {
    turn: key,
    root,
    questionEl,
    trace,
    turnsEl,
    answerCard,
    answerLetter,
    answerText,
    answerToggle,
    answerNote,
    noticesEl,
    noticesSeen: new Set(),
    answerExpanded: false,
  };
  on(answerToggle, 'click', () => toggleAnswer(view));
  current.exchanges.set(key, view);
  return view;
}

function newSession(kind, id) {
  pauseMedia(ui.videoPreview);
  closeSession();
  session = {
    kind, id,
    conversation: new ConversationState(),
    exchanges: new Map(),
    stream: null,
    lastEventId: -1,
    follow: true,
    finished: false,
    submittingFollowup: false,
    expired: false,
    kept: true,
    restored: false,
    objectUrl: null,
    exporting: null,
    options: [],
    autoScrollUntil: 0,
  };
  ui.trace.reset();
  clear(ui.followups);
  session.exchanges.set(1, createPrimaryView());
  ui.traceScroll.scrollTop = 0;
  clear(ui.runNotices);
  clear(ui.answerText);
  ui.answerText.classList.remove('is-collapsed');
  show(ui.answerToggle, false);
  show(ui.answerCard, false);
  show(ui.qOpts, false);
  show(ui.qLen, false);
  show(ui.qModel, false);
  setText(ui.qText, '');
  setText(ui.runFile, '');
  ui.followupInput.value = '';
  updateFollowupCount();
  followupError('');
  show(ui.followupForm, kind === 'runs');
  // A cancel in an earlier session leaves the button disabled and relabelled.
  ui.cancelButton.disabled = false;
  setText(ui.cancelButton, 'Cancel run');
  ui.jsonButton.disabled = false;
  ui.zipButton.disabled = false;
  show(ui.cancelButton, false);
  show(ui.jsonButton, false);
  show(ui.zipButton, false);
  show(ui.setup, false);
  show(ui.run, true);
  setFollow(true);
  syncFollowupControls();
  window.scrollTo({ top: 0 });
  return session;
}

function closeSession() {
  pauseMedia(ui.sourceVideo);
  if (!session) return;
  if (session.exchanges) {
    for (const view of session.exchanges.values()) {
      if (view.trace) view.trace.reset();
    }
  }
  if (session.stream) session.stream.close();
  if (session.exporting) session.exporting.cancelled = true;
  if (session.objectUrl) URL.revokeObjectURL(session.objectUrl);
  session = null;
}

function leaveRun() {
  pauseMedia(ui.sourceVideo);
  if (session && session.kind === 'runs' && session.finished && !session.expired) {
    releaseRun(session.id);
  }
  setRunHash(null);
  closeSession();
  show(ui.run, false);
  show(ui.setup, true);
  window.scrollTo({ top: 0 });
}

function openRun(runId, { videoFile = null, question = '', options = [], restored = false } = {}) {
  const current = newSession('runs', runId);
  current.videoFile = videoFile || null;
  current.options = Array.isArray(options) ? options : [];
  current.restored = Boolean(restored);
  setRunHash(runId);
  if (question) setText(ui.qText, question);
  renderModel(config && config.model);
  renderOptions(options);
  if (videoFile) {
    attachSourceVideo(videoFile);
    setText(ui.runFile, videoFile.name);
  } else {
    ui.sourceVideo.src = videoUrl(runId);
    show(ui.sourceVideo, true);
  }
  setStatus('live', restored ? 'Loading' : 'Starting');
  show(ui.cancelButton, !restored);
  syncFollowupControls();
  connectEvents(current, -1);
}

function connectEvents(current, after) {
  if (current.stream) current.stream.close();
  current.stream = openEvents(current.id, {
    after,
    onEvent: (event, id) => { if (session === current) handleEvent(event, id); },
    onState: (state, detail) => { if (session === current) streamState(state, detail); },
  });
}

function renderModel(model) {
  const label = formatModelName(model || (config && config.model));
  setText(ui.qModel, label);
  show(ui.qModel, Boolean(label));
}

function renderOptions(options) {
  const list = clear(ui.qOpts);
  const values = Array.isArray(options) ? options : [];
  show(ui.qOpts, values.length > 0);
  values.forEach((text, index) => {
    const item = el('li', 'opt-chip', list);
    el('b', null, item, letterFor(index));
    el('span', null, item, text);
  });
}

function attachSourceVideo(file) {
  if (!session) return;
  if (session.objectUrl) URL.revokeObjectURL(session.objectUrl);
  session.objectUrl = URL.createObjectURL(file);
  ui.sourceVideo.src = session.objectUrl;
  show(ui.sourceVideo, true);
  setText(ui.runFile, file.name);
}

function setStatus(kind, text) {
  ui.runStatus.className = `status ${kind}`;
  setText(ui.runStatus, text);
}

function scrollTraceToBottom({ smooth = true } = {}) {
  const box = ui.traceScroll;
  if (!box) return;
  if (box.scrollHeight > box.clientHeight + 2) {
    const reduced = typeof window !== 'undefined'
      && typeof window.matchMedia === 'function'
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const behavior = smooth && !reduced ? 'smooth' : 'auto';
    if (session) session.autoScrollUntil = performance.now() + (behavior === 'smooth' ? 450 : 50);
    if (typeof box.scrollTo === 'function') {
      box.scrollTo({ top: box.scrollHeight, behavior });
    } else {
      box.scrollTop = box.scrollHeight;
    }
    return;
  }
  const target = ui.followups.lastElementChild
    || (!ui.answerCard.hidden ? ui.answerCard : ui.turns.lastElementChild);
  if (target && typeof target.scrollIntoView === 'function') {
    target.scrollIntoView({ block: 'nearest' });
  }
}

function setFollow(on_) {
  if (!session) return;
  session.follow = Boolean(on_);
  ui.followButton.setAttribute('aria-pressed', String(session.follow));
  setText(ui.followButton, session.follow ? 'Following live' : 'Follow live');
}

function notice(kind, text, view = null) {
  const container = view && view.noticesEl ? view.noticesEl : ui.runNotices;
  const seen = view && view.noticesSeen
    ? view.noticesSeen
    : (session ? (session.notices = session.notices || new Set()) : null);
  if (seen) {
    if (seen.has(text)) return null;
    seen.add(text);
  }
  return el('p', `notice ${kind}`, container, text);
}

function followupError(message) {
  setText(ui.followupError, message || '');
  show(ui.followupError, Boolean(message));
}

function syncFollowupControls() {
  if (!session || session.kind !== 'runs') {
    show(ui.followupForm, false);
    return;
  }
  show(ui.followupForm, true);
  if (session.expired || session.kept === false) {
    ui.followupInput.disabled = true;
    ui.followupSend.disabled = true;
    setText(ui.followupHint, 'Session expired. Start a new run to continue.');
    return;
  }
  if (!session.finished || session.submittingFollowup) {
    ui.followupInput.disabled = true;
    ui.followupSend.disabled = true;
    setText(ui.followupHint, 'Waiting for the current answer...');
    return;
  }
  ui.followupInput.disabled = false;
  ui.followupSend.disabled = !ui.followupInput.value.trim();
  setText(ui.followupHint, 'Enter to send · Shift+Enter for new line');
}

function streamState(state, detail) {
  if (!session) return;
  if (state === 'reconnecting') {
    setStatus('bad', `Reconnecting (${detail.attempt})`);
  } else if (state === 'open' && !session.finished) {
    setStatus('live', 'Running');
    show(ui.cancelButton, true);
  } else if (state === 'gone') {
    session.expired = true;
    session.finished = true;
    show(ui.cancelButton, false);
    setRunHash(null);
    setStatus('bad', 'Run not found');
    notice('warn', 'The server no longer has this run. Finished runs are kept for a limited time.');
    syncFollowupControls();
  } else if (state === 'failed') {
    setStatus('bad', 'Disconnected');
    notice('error', 'The connection to the server was lost and could not be restored. '
      + 'The run may still be going; reload the page to try again.');
  }
}

// ───────────────────────────────────────────────────────── follow-up

async function submitFollowup() {
  const current = session;
  if (!current || current.kind !== 'runs') return;
  if (!current.finished || current.submittingFollowup || current.expired || current.kept === false) {
    return;
  }
  const question = ui.followupInput.value.trim();
  if (!question) return;
  const maxChars = maxQuestionChars();
  if (question.length > maxChars) {
    followupError(`Ask a question of 1 to ${maxChars} characters.`);
    return;
  }

  followupError('');
  ui.followupInput.value = '';
  updateFollowupCount();

  const prevStatusClass = ui.runStatus.className;
  const prevStatusText = ui.runStatus.textContent;
  current.submittingFollowup = true;
  current.finished = false;
  ui.cancelButton.disabled = false;
  setText(ui.cancelButton, 'Cancel run');
  show(ui.cancelButton, true);
  show(ui.jsonButton, false);
  show(ui.zipButton, false);
  setStatus('live', 'Starting');
  setFollow(true);
  syncFollowupControls();

  try {
    await sendFollowup(current.id, { question });
    if (session !== current) return;
    current.submittingFollowup = false;
    connectEvents(current, current.lastEventId);
  } catch (error) {
    if (session !== current) return;
    current.submittingFollowup = false;
    current.finished = true;
    ui.followupInput.value = question;
    updateFollowupCount();
    if (error && (error.status === 404 || error.status === 410)) {
      current.expired = true;
      setRunHash(null);
    }
    followupError(error && error.message ? error.message : 'The follow-up could not be started.');
    show(ui.cancelButton, false);
    const downloadable = !current.expired && current.kept !== false;
    show(ui.jsonButton, downloadable);
    show(ui.zipButton, downloadable);
    ui.runStatus.className = prevStatusClass;
    setText(ui.runStatus, prevStatusText);
    syncFollowupControls();
  }
}

// ───────────────────────────────────────────────────────── events

function handleEvent(event, eventId) {
  if (!session) return;
  if (Number.isFinite(eventId) && eventId > session.lastEventId) {
    session.lastEventId = eventId;
  }
  const { turn, touched } = session.conversation.apply(event);
  const exchange = session.conversation.ensureExchange(turn);
  const view = ensureExchangeView(session, turn, exchange.question);
  const state = exchange.state;

  if (event.type === 'meta') {
    if (event.question) setText(ui.qText, event.question);
    if (Array.isArray(event.options)) session.options = event.options;
    renderOptions(event.options);
    if (Number(event.duration) > 0) {
      setText(ui.qLen, hms(event.duration));
      show(ui.qLen, true);
    }
    renderModel(event.model);
    if (event.video && !session.videoFile) setText(ui.runFile, event.video);
    if (event.has_audio === false) notice('info', 'This video has no audio track.');
  }

  if (event.type === 'turn_start') {
    session.finished = false;
    session.submittingFollowup = false;
    ui.cancelButton.disabled = false;
    setText(ui.cancelButton, 'Cancel run');
    show(ui.cancelButton, true);
    show(ui.jsonButton, false);
    show(ui.zipButton, false);
    setStatus('live', 'Running');
    syncFollowupControls();
    if (session.follow) scrollTraceToBottom({ smooth: true });
  }

  for (const round of touched) {
    const turnItem = state.turns.get(round);
    view.trace.render(turnItem, { active: !exchange.finished });
  }
  if (touched.length && session.follow) scrollTraceToBottom({ smooth: true });

  if (event.type === 'answer') {
    renderAnswerCard(view, state, turn === 1 ? session.options : []);
    if (session.follow) scrollTraceToBottom({ smooth: true });
  }
  if (event.type === 'cancelled') {
    notice('warn', state.cancelled.reason === 'time_limit'
      ? 'This turn stopped because it reached its time limit.'
      : 'This turn was cancelled.', view);
  }
  if (event.type === 'error') notice('error', state.error, view);
  if (event.type === 'done') finishExchange(view, state, Boolean(event.more));
}

function isLongAnswer(text, container) {
  if (text.length > 320) return true;
  const blocks = container.children ? container.children.length : 0;
  const items = container.querySelectorAll ? container.querySelectorAll('li').length : 0;
  if (blocks >= 3 || items >= 3) return true;
  if (typeof container.scrollHeight === 'number' && container.scrollHeight > 160) return true;
  return false;
}

function toggleAnswer(view) {
  view.answerExpanded = !view.answerExpanded;
  view.answerText.classList.toggle('is-collapsed', !view.answerExpanded);
  view.answerToggle.setAttribute('aria-expanded', String(view.answerExpanded));
  setText(view.answerToggle, view.answerExpanded ? 'Show less' : 'Show full answer');
}

function renderAnswerCard(view, state, fallbackOptions = []) {
  const answer = state.answer;
  if (!answer) return;
  show(view.answerCard, true);
  const flagged = answer.status && !GOOD_STATUS.has(answer.status);
  view.answerCard.classList.toggle('is-flagged', Boolean(flagged || answer.incomplete));
  let displayText = (answer.answer || '').trim();
  if (answer.choice) {
    const choice = String(answer.choice).trim().toUpperCase();
    setText(view.answerLetter, choice);
    show(view.answerLetter, true);
    const opts = (state.meta && Array.isArray(state.meta.options) && state.meta.options.length
      ? state.meta.options
      : fallbackOptions) || [];
    const optionText = opts[choice.charCodeAt(0) - 65];
    const normalized = displayText.replace(/^[(\s]+|[).\s]+$/g, '').toUpperCase();
    if (optionText && (!displayText || normalized === choice)) {
      displayText = optionText;
    }
  } else {
    show(view.answerLetter, false);
  }
  const shown = displayText || '(no answer)';
  view.answerText.classList.remove('is-collapsed');
  renderMarkdown(view.answerText, shown);
  const collapsible = isLongAnswer(shown, view.answerText);
  if (collapsible) {
    const expanded = Boolean(view.answerExpanded);
    view.answerText.classList.toggle('is-collapsed', !expanded);
    view.answerToggle.setAttribute('aria-expanded', String(expanded));
    setText(view.answerToggle, expanded ? 'Show less' : 'Show full answer');
    show(view.answerToggle, true);
  } else {
    show(view.answerToggle, false);
  }
  const notes = [];
  if (answer.incomplete) notes.push(`Incomplete: ${answer.incomplete}`);
  if (flagged) notes.push(statusText(answer.status));
  setText(view.answerNote, notes.join(' · '));
  show(view.answerNote, notes.length > 0);

  // mark the chosen option for Turn 1
  if (view.turn === 1 && answer.choice) {
    const index = answer.choice.charCodeAt(0) - 65;
    [...ui.qOpts.children].forEach((node, position) => {
      node.classList.toggle('picked', position === index);
      node.classList.toggle('dimmed', position !== index);
    });
  }
}

function finishExchange(view, state, hasMore) {
  const record = state.done || {};
  renderAnswerCard(view, state, view.turn === 1 ? session.options : []);
  if (state.unrecoveredRefusal) notice('warn', state.unrecoveredRefusal, view);
  if (record.error) notice('error', String(record.error), view);
  if (record.incomplete) notice('warn', `Incomplete: ${record.incomplete}`, view);
  for (const turn of state.turnList) view.trace.render(turn, { active: false, ended: true });

  // When replaying historical turns on refresh, keep streaming until the final turn.
  if (hasMore) return;

  session.finished = true;
  session.submittingFollowup = false;
  ui.cancelButton.disabled = false;
  setText(ui.cancelButton, 'Cancel run');
  show(ui.cancelButton, false);
  const kept = record.kept !== false;
  session.kept = kept;
  if (!kept) {
    notice('warn', 'The server no longer keeps this run\'s files, so it cannot be downloaded.');
  }
  show(ui.jsonButton, kept);
  show(ui.zipButton, kept);
  finishStatus(record.status);
  syncFollowupControls();
  if (session.follow) scrollTraceToBottom({ smooth: true });
}

function finishStatus(status) {
  if (!session) return;
  const latest = session.conversation.latestExchange;
  const state = latest ? latest.state : null;
  const final = status || (state && state.done && state.done.status) || 'clean';
  if (!final || GOOD_STATUS.has(final)) setStatus('done', 'Finished');
  else if (final === 'cancelled') setStatus('bad', 'Cancelled');
  else setStatus('bad', statusText(final));
}

async function doCancel() {
  const current = session;
  if (!current || current.kind !== 'runs') return;
  ui.cancelButton.disabled = true;
  setText(ui.cancelButton, 'Cancelling…');
  try {
    await cancelRun(current.id);
    if (session !== current) return;
    // 202 only means the request was accepted: the turn ends when its events say so.
    if (!current.finished) setStatus('bad', 'Cancelling');
    const latest = current.conversation.latestExchange;
    const view = latest ? current.exchanges.get(latest.turn) : null;
    notice('info', 'Cancellation requested. Waiting for the agent to stop.', view);
  } catch (error) {
    if (session !== current) return;
    notice('error', error && error.message ? error.message : 'The run could not be cancelled.');
    ui.cancelButton.disabled = false;
    setText(ui.cancelButton, 'Cancel run');
  }
}

// ───────────────────────────────────────────────────────── exports

async function fetchDocument(owner) {
  return getTrajectory(owner.id);
}

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const link = el('a', null, document.body);
  link.href = url;
  link.download = name;
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

async function downloadJson() {
  const current = session;
  if (!current || current.downloading) return;
  current.downloading = true;
  ui.jsonButton.disabled = true;
  try {
    const document_ = await fetchDocument(current);
    if (session !== current) return;   // left before it arrived: no download
    saveBlob(new Blob([JSON.stringify(document_, null, 1)], { type: 'application/json' }),
      'trajectory.json');
  } catch (error) {
    if (session === current) notice('error', `The trajectory could not be downloaded: ${error.message}`);
  } finally {
    current.downloading = false;
    if (session === current) ui.jsonButton.disabled = false;
  }
}

/**
 * The run's trajectory and media in one stored .zip, built in the browser.
 * The export belongs to the session that started it: it stops, saves nothing and
 * leaves the page alone once that session is left or the export is cancelled.
 */
async function downloadZip() {
  const current = session;
  if (!current || current.exporting) return;
  const job = { cancelled: false };
  current.exporting = job;
  const live = () => !job.cancelled && session === current;
  const line = el('p', 'notice info', ui.runNotices, 'Preparing the export…');
  ui.zipButton.disabled = true;
  const cancel = el('button', 'result-link', line, ' Cancel');
  cancel.type = 'button';
  on(cancel, 'click', () => {
    job.cancelled = true;
    setText(line, 'Export cancelled.');
  });

  try {
    const document_ = await fetchDocument(current);
    if (!live()) return;
    const json = new TextEncoder().encode(JSON.stringify(document_, null, 1));
    const replayLimit = (Number(config.max_replay_mb) || 20) * 1024 * 1024;
    if (json.length > replayLimit) {
      line.className = 'notice error';
      setText(line, `The trajectory is larger than the ${Math.round(replayLimit / (1024 * 1024))} MB `
        + 'that can be imported again, so no archive was made. The JSON download still works.');
      return;
    }
    const limit = Math.max(Number(config.max_upload_mb) || 200, Number(config.max_replay_mb) || 20)
      * 1024 * 1024;
    const entries = [{ name: 'trajectory.json', data: json }];
    let total = json.length;
    const all = current.conversation.allFiles();
    const files = all.filter(isSafeZipPath);
    const missing = [];
    let skippedForSize = 0;

    for (let index = 0; index < files.length; index++) {
      if (!live()) return;
      const file = files[index];
      if (entries.length >= MAX_ZIP_FILES) {
        skippedForSize = files.length - index;
        break;
      }
      setText(line, `Packing ${index + 1} of ${files.length} files…`);
      let data = null;
      try {
        const response = await fetch(mediaUrl(current.kind, current.id, file));
        if (!response.ok) {
          missing.push(file);
          continue;
        }
        data = new Uint8Array(await response.arrayBuffer());
      } catch (error) {
        missing.push(file);
        continue;
      }
      if (total + data.length + 200 > limit) {
        skippedForSize = files.length - index;
        break;
      }
      total += data.length + 200;
      entries.push({ name: file, data });
    }
    if (!live()) return;

    const blob = makeZip(entries);
    saveBlob(blob, 'paraomniagent-run.zip');
    const parts = [`Exported ${entries.length} files (${(blob.size / (1024 * 1024)).toFixed(1)} MB).`];
    if (missing.length) {
      parts.push(`${missing.length} media file${missing.length === 1 ? '' : 's'} could not be fetched `
        + 'and are not in the archive (the server may no longer keep them).');
    }
    if (skippedForSize) {
      parts.push(`${skippedForSize} more file${skippedForSize === 1 ? '' : 's'} were left out to stay `
        + `under the ${Math.round(limit / (1024 * 1024))} MB import limit.`);
    }
    if (missing.length || skippedForSize) {
      line.className = 'notice warn';
      parts.push('The JSON download is complete either way.');
    }
    setText(line, parts.join(' '));
  } catch (error) {
    if (!live()) return;
    line.className = 'notice error';
    setText(line, `The export failed: ${error.message}`);
  } finally {
    cancel.remove();
    if (current.exporting === job) current.exporting = null;
    if (session === current) ui.zipButton.disabled = false;
  }
}

function start() {
  collect();
  ui.trace = new Trace(ui.turns, { idPrefix: 'turn' });
  boot();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', start, { once: true });
} else {
  start();
}
