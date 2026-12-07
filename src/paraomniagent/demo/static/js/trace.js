// The main agent's trace: one card per turn.
//
// The full thinking text is always preserved in the DOM when expanded. During a
// live run, each new turn's thinking flashes briefly with a typewriter preview
// and then smoothly collapses so tool calls stay the visual focus; clicking the
// per-turn toggle opens or closes the full text at any time.

import { clear, el, on, setText, show } from './dom.js';
import { hms, paramsText, round as num, toolInfo } from './format.js';

const PREVIEW_CHARS = 200;
const TYPE_MS = 1150;
const MIN_TYPE_MS = 550;
const HOLD_MS = 220;
const COLLAPSE_MS = 280;
const SUB_CLAMP_CHARS = 180;
const SUB_CLAMP_LINES = 3;

function prefersReducedMotion() {
  return typeof window !== 'undefined'
    && typeof window.matchMedia === 'function'
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function previewText(full) {
  const compact = full.replace(/\s+/g, ' ').trim();
  if (compact.length <= PREVIEW_CHARS) return compact;
  return `${compact.slice(0, PREVIEW_CHARS).trimEnd()}…`;
}

function needsSubClamp(text) {
  if (text.length > SUB_CLAMP_CHARS) return true;
  return text.split('\n').length > SUB_CLAMP_LINES;
}

export class Trace {
  constructor(listNode, { idPrefix = 'turn' } = {}) {
    this.list = listNode;
    this.idPrefix = idPrefix;
    this.nodes = new Map();       // round → {root, …}
    this.subExpanded = new Set(); // "round:index" keys manually expanded
    this.ended = false;
  }

  reset() {
    for (const node of this.nodes.values()) this.cancelFlash(node);
    clear(this.list);
    this.nodes.clear();
    this.subExpanded.clear();
    this.ended = false;
  }

  /** create or update the card for one turn */
  render(turn, { active = false, ended = false } = {}) {
    let node = this.nodes.get(turn.round);
    if (!node) {
      // Collapse any earlier unpinned thinking block as soon as a new turn starts.
      this.collapseUnpinned();
      node = this.build(turn.round);
      this.nodes.set(turn.round, node);
      this.list.appendChild(node.root);
    }
    node.root.classList.toggle('is-active', active);
    this.ended = ended;
    this.fill(node, turn, { ended });
    return node.root;
  }

  build(round) {
    const root = el('li', 'turn');
    const head = el('div', 'turn-head', root);
    const no = el('span', 'turn-no', head, `Turn ${round}`);
    const chip = el('span', 'chip', head);

    const thinkId = `${this.idPrefix}-think-${round}`;
    const thinkToggle = el('button', 'think-btn', head, 'Thinking ▸');
    thinkToggle.type = 'button';
    thinkToggle.setAttribute('aria-expanded', 'false');
    thinkToggle.setAttribute('aria-controls', thinkId);
    show(thinkToggle, false);

    const think = el('div', 'think is-collapsed', root);
    think.id = thinkId;
    think.setAttribute('aria-hidden', 'true');
    const thinkText = el('p', 'think-text', think);
    show(think, false);

    const body = el('div', 'turn-body', root);
    const node = {
      root,
      no,
      chip,
      think,
      thinkText,
      thinkToggle,
      body,
      thinkFull: '',
      open: false,
      userToggled: false,
      flashStarted: false,
      flashing: false,
      rafId: 0,
      timerId: 0,
    };

    on(thinkToggle, 'click', () => this.toggleThink(node));
    return node;
  }

  toggleThink(node) {
    node.userToggled = true;
    this.cancelFlash(node);
    if (node.open) {
      this.setCollapsed(node);
    } else {
      this.setExpanded(node);
    }
  }

  setCollapsed(node) {
    node.open = false;
    node.flashing = false;
    setText(node.thinkText, node.thinkFull);
    node.think.classList.remove('is-open', 'is-flashing', 'is-typing');
    node.think.classList.add('is-collapsed');
    node.think.setAttribute('aria-hidden', 'true');
    node.thinkToggle.setAttribute('aria-expanded', 'false');
    setText(node.thinkToggle, 'Thinking ▸');
  }

  setExpanded(node) {
    node.open = true;
    node.flashing = false;
    setText(node.thinkText, node.thinkFull);
    node.think.classList.remove('is-collapsed', 'is-flashing', 'is-typing');
    node.think.classList.add('is-open');
    node.think.setAttribute('aria-hidden', 'false');
    node.thinkToggle.setAttribute('aria-expanded', 'true');
    setText(node.thinkToggle, 'Hide thinking ▾');
  }

  cancelFlash(node) {
    if (node.rafId) {
      cancelAnimationFrame(node.rafId);
      node.rafId = 0;
    }
    if (node.timerId) {
      clearTimeout(node.timerId);
      node.timerId = 0;
    }
    node.flashing = false;
    node.think.classList.remove('is-flashing', 'is-typing');
  }

  collapseUnpinned() {
    for (const node of this.nodes.values()) {
      if (node.userToggled) continue;
      if (node.flashing || node.open || node.timerId || node.rafId) {
        this.cancelFlash(node);
        this.setCollapsed(node);
      }
    }
  }

  startFlash(node) {
    this.cancelFlash(node);
    const preview = previewText(node.thinkFull);
    if (!preview) {
      this.setCollapsed(node);
      return;
    }
    const duration = Math.max(MIN_TYPE_MS, Math.min(TYPE_MS, Math.round(preview.length * 6)));
    node.flashing = true;
    node.open = false;
    node.think.classList.remove('is-collapsed', 'is-open');
    node.think.classList.add('is-flashing', 'is-typing');
    node.think.setAttribute('aria-hidden', 'false');
    node.thinkToggle.setAttribute('aria-expanded', 'false');
    setText(node.thinkToggle, 'Thinking ▸');
    setText(node.thinkText, '');

    let startedAt = null;
    const step = (now) => {
      if (!node.flashing || node.userToggled) return;
      if (startedAt === null) startedAt = now;
      const progress = Math.min(1, Math.max(0, (now - startedAt) / duration));
      const count = Math.max(1, Math.ceil(progress * preview.length));
      setText(node.thinkText, preview.slice(0, count));
      if (progress < 1) {
        node.rafId = requestAnimationFrame(step);
        return;
      }
      node.rafId = 0;
      node.think.classList.remove('is-typing');
      node.timerId = setTimeout(() => {
        node.timerId = 0;
        if (!node.flashing || node.userToggled) return;
        node.flashing = false;
        node.think.classList.remove('is-flashing', 'is-open');
        node.think.classList.add('is-collapsed');
        node.think.setAttribute('aria-hidden', 'true');
        node.timerId = setTimeout(() => {
          node.timerId = 0;
          if (!node.open && !node.flashing) setText(node.thinkText, node.thinkFull);
        }, COLLAPSE_MS);
      }, HOLD_MS);
    };
    node.rafId = requestAnimationFrame(step);
  }

  fill(node, turn, { ended = false } = {}) {
    setText(node.no, `Turn ${turn.round}`);

    // chip: what this turn did
    const chipInfo = turnChip(turn);
    node.chip.className = `chip k-${chipInfo.kind}`;
    setText(node.chip, chipInfo.label);
    show(node.chip, Boolean(chipInfo.label));

    // thinking: flash-typewriter once on live turns, collapsed at rest, full on demand
    const full = turn.think || '';
    const hasThink = Boolean(full.trim());
    node.thinkFull = full;
    show(node.thinkToggle, hasThink);
    show(node.think, hasThink);
    if (!hasThink) {
      this.cancelFlash(node);
      this.setCollapsed(node);
    } else if (!node.flashStarted) {
      node.flashStarted = true;
      if (!ended && !prefersReducedMotion() && !node.userToggled) {
        this.startFlash(node);
      } else if (!node.open) {
        this.setCollapsed(node);
      } else {
        this.setExpanded(node);
      }
    } else if (!node.flashing && !node.timerId) {
      setText(node.thinkText, full);
    }

    const body = clear(node.body);

    if (turn.rejected) {
      const text = turn.rejected.actions.length
        ? `Turn rejected (${turn.rejected.actions.join(', ')}): ${turn.rejected.reason || ''}`
        : `Turn rejected: ${turn.rejected.reason || ''}`;
      el('p', 'notice warn', body, text.trim());
    }
    if (turn.blocked) {
      el('p', 'notice warn', body,
        `${toolInfo(turn.blocked.action).name} was refused: ${turn.blocked.reason || ''}`.trim());
    }

    if (turn.call) this.renderCall(body, turn);
    if (turn.subs.size) this.renderSubs(body, turn);
  }

  renderCall(body, turn) {
    const { action, range, params } = turn.call;
    const info = toolInfo(action);
    const line = el('div', `call k-${info.kind}`, body);
    el('span', 'call-fn', line, `${info.name} `);
    const args = [range || '', paramsText(params)].filter(Boolean).join('  ·  ');
    el('span', 'call-args', line, args);

    if (!turn.result && this.ended) {
      el('p', 'result', body, 'No media: the run ended before this call finished.');
      return;
    }
    if (!turn.result) {
      const waiting = el('p', 'waiting', body);
      el('i', null, waiting);
      el('i', null, waiting);
      el('i', null, waiting);
      el('span', null, waiting, 'waiting for the media');
      return;
    }
    const result = el('p', 'result', body);
    el('span', 'mono', result, '↩');
    el('span', null, result, describeMedia(turn.result));
  }

  renderSubs(body, turn) {
    const subs = [...turn.subs.values()].sort((a, b) => a.index - b.index);
    const wrap = el('div', 'subs', body);
    el('p', 'subs-note', wrap,
      `${subs.length} sub-agent${subs.length > 1 ? 's' : ''} in parallel. `
      + 'Each perceives its own window and returns a text report.');
    for (const sub of subs) {
      const card = el('div', 'sub-card', wrap);
      card.classList.toggle('is-pending', Boolean(sub.pending));
      card.classList.toggle('is-incomplete', Boolean(sub.incomplete));
      const head = el('div', 'sub-head', card);
      el('span', 'sub-no', head, `Sub-agent ${sub.index}`);
      const info = toolInfo(sub.subagentType);
      const chip = el('span', `chip k-${info.kind}`, head);
      setText(chip, info.name);
      el('span', 'sub-range', head, sub.range || '');
      if (sub.description) el('p', 'sub-desc', card, sub.description);
      if (sub.pending && this.ended) {
        el('p', 'sub-flag', card, 'No report: the run ended before this sub-agent finished.');
      } else if (sub.pending) {
        const waiting = el('p', 'waiting', card);
        el('i', null, waiting);
        el('i', null, waiting);
        el('i', null, waiting);
        el('span', null, waiting, 'working');
      } else {
        const text = sub.report || '(no report)';
        const report = el('p', 'sub-report', card, text);
        const clampable = needsSubClamp(text);
        const key = `${turn.round}:${sub.index}`;
        const expanded = this.subExpanded.has(key);
        if (clampable && !expanded) report.classList.add('is-clamped');
        if (sub.incomplete) el('p', 'sub-flag', card, `Incomplete: ${sub.incomplete}`);
        if (clampable) {
          const actions = el('div', 'sub-actions', card);
          const toggle = el('button', 'result-link', actions, expanded ? 'Show less' : 'Show more');
          toggle.type = 'button';
          toggle.setAttribute('aria-expanded', String(expanded));
          on(toggle, 'click', () => {
            const next = !this.subExpanded.has(key);
            if (next) this.subExpanded.add(key);
            else this.subExpanded.delete(key);
            report.classList.toggle('is-clamped', !next);
            toggle.setAttribute('aria-expanded', String(next));
            setText(toggle, next ? 'Show less' : 'Show more');
          });
        }
      }
    }
  }
}

function turnChip(turn) {
  if (turn.answer) return { kind: 'answer', label: 'Answer' };
  if (turn.subs.size) return { kind: 'sub', label: 'Delegate' };
  if (turn.blocked || turn.rejected) return { kind: 'blocked', label: 'Refused' };
  if (turn.call) {
    const info = toolInfo(turn.call.action);
    return { kind: info.kind, label: info.name };
  }
  return { kind: 'look', label: '' };
}

function describeMedia(result) {
  const media = result.media || {};
  const kind = media.kind;
  const bits = [];
  const nFrames = result.nFrames === null || result.nFrames === undefined ? NaN : Number(result.nFrames);
  if (kind === 'sample_frames' || (!kind && Number.isFinite(nFrames))) {
    const frames = Number(media.frames ?? nFrames);
    if (Number.isFinite(frames)) bits.push(`${frames} frame${frames === 1 ? '' : 's'}`);
    if (media.fps !== undefined && media.fps !== null) bits.push(`${num(media.fps)} fps`);
    if (media.resolution) bits.push(`${media.resolution} resolution`);
  } else if (kind === 'get_audio') {
    bits.push(`${hms(media.seconds)} of audio`);
  } else if (kind === 'get_clip') {
    bits.push(`${hms(media.seconds)} clip with audio`);
    if (media.resolution) bits.push(`${media.resolution} resolution`);
  } else if (Array.isArray(media.files)) {
    bits.push(`${media.files.length} file${media.files.length === 1 ? '' : 's'}`);
  }
  return bits.length ? `Received ${bits.join('  ·  ')}` : 'Received media';
}
