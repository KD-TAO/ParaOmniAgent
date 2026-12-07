// Formatting of machine values. The agent speaks in H:MM:SS, so the page does too.

import { clear, el } from './dom.js';

export function hms(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return `${h}:${String(m).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

/** H:MM:SS.t — for frame timestamps, where tenths matter */
export function hmsTenths(seconds) {
  const v = Math.max(0, Number(seconds) || 0);
  const whole = Math.floor(v);
  return `${hms(whole)}.${Math.floor((v - whole) * 10)}`;
}

export function bytes(n) {
  const v = Number(n) || 0;
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(0)} KB`;
  if (v < 1024 * 1024 * 1024) return `${(v / (1024 * 1024)).toFixed(1)} MB`;
  return `${(v / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function letterFor(index) {
  return String.fromCharCode(65 + index);
}

/** the three perception tools, as the page labels and colours them */
const TOOLS = {
  sample_frames: { name: 'Look', kind: 'look' },
  get_audio: { name: 'Listen', kind: 'listen' },
  get_clip: { name: 'Watch', kind: 'watch' },
};

export function toolInfo(action) {
  return TOOLS[action] || { name: action || 'Tool', kind: 'look' };
}

/** "0:10:00-0:10:30" → {start, end} in seconds, or null */
export function parseRange(range) {
  if (typeof range !== 'string') return null;
  const parts = range.split('-');
  if (parts.length !== 2) return null;
  const toSec = (text) => {
    const bits = text.trim().split(':').map(Number);
    if (bits.length !== 3 || bits.some((n) => !Number.isFinite(n))) return null;
    return bits[0] * 3600 + bits[1] * 60 + bits[2];
  };
  const start = toSec(parts[0]);
  const end = toSec(parts[1]);
  return start === null || end === null ? null : { start, end };
}

/** the window a call covers, preferring the numeric fields the backend sends */
export function callWindow(event) {
  const start = Number(event.start_sec);
  const end = Number(event.end_sec);
  if (Number.isFinite(start) && Number.isFinite(end) && end >= start) return { start, end };
  return parseRange(event.range);
}

export function paramsText(params) {
  if (!params || typeof params !== 'object') return '';
  const bits = [];
  if (params.fps !== undefined && params.fps !== null) bits.push(`fps ${round(params.fps)}`);
  if (params.resolution) bits.push(String(params.resolution));
  return bits.join('  ·  ');
}

export function round(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);
  return String(Math.round(n * 100) / 100);
}

/** how a status from the backend reads on screen */
const STATUS_TEXT = {
  clean: 'Finished',
  cancelled: 'Cancelled',
  error: 'Error',
  harness_error: 'Harness error',
  truncated: 'Truncated',
  format_fail: 'Answer format not accepted',
  toolcall_leak: 'Malformed tool call',
  think_leak: 'Malformed reasoning block',
  timeout: 'Timed out',
};

export function statusText(status) {
  if (!status) return 'Finished';
  return STATUS_TEXT[status] || String(status);
}

export const GOOD_STATUS = new Set(['clean']);

/** human-readable display label for a model id */
export function formatModelName(model) {
  const value = String(model || '').trim();
  if (!value) return '';
  if (value.toLowerCase() === 'qwen3.8-omni-flash') return 'Qwen3.8-Omni-Flash';
  return value;
}

const INLINE_RE = /`([^`\n]+)`|\*\*((?:[^*\n]|\*(?!\*))+?)\*\*|__([^_\n]+?)__|\*(?!\s)([^*\n]+?)(?<!\s)\*/;

function appendInline(parent, text, depth = 0) {
  const source = String(text || '');
  if (!source) return;
  if (depth >= 3) {
    parent.appendChild(document.createTextNode(source));
    return;
  }
  let cursor = 0;
  const re = new RegExp(INLINE_RE.source, 'g');
  let match = re.exec(source);
  while (match !== null) {
    if (match.index > cursor) {
      parent.appendChild(document.createTextNode(source.slice(cursor, match.index)));
    }
    if (match[1] !== undefined) {
      el('code', null, parent, match[1]);
    } else if (match[2] !== undefined || match[3] !== undefined) {
      const strong = el('strong', null, parent);
      appendInline(strong, match[2] !== undefined ? match[2] : match[3], depth + 1);
    } else if (match[4] !== undefined) {
      const em = el('em', null, parent);
      appendInline(em, match[4], depth + 1);
    }
    cursor = match.index + match[0].length;
    match = re.exec(source);
  }
  if (cursor < source.length) {
    parent.appendChild(document.createTextNode(source.slice(cursor)));
  }
}

/**
 * Render lightweight Markdown into `parent` using only DOM APIs (no innerHTML).
 * Supports paragraphs, headings, unordered/ordered lists, bold, italic and inline code.
 */
export function renderMarkdown(parent, text) {
  clear(parent);
  const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  let paragraph = [];
  let list = null;
  let listKind = null;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    const p = el('p', null, parent);
    paragraph.forEach((line, index) => {
      if (index > 0) el('br', null, p);
      appendInline(p, line);
    });
    paragraph = [];
  };

  const flushList = () => {
    list = null;
    listKind = null;
  };

  for (const raw of lines) {
    const trimmed = raw.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    const ulMatch = /^\s*[-*•]\s+(.+)$/.exec(raw);
    if (ulMatch) {
      flushParagraph();
      if (listKind !== 'ul') {
        list = el('ul', null, parent);
        listKind = 'ul';
      }
      const li = el('li', null, list);
      appendInline(li, ulMatch[1].trim());
      continue;
    }

    const olMatch = /^\s*\d+[.)]\s+(.+)$/.exec(raw);
    if (olMatch) {
      flushParagraph();
      if (listKind !== 'ol') {
        list = el('ol', null, parent);
        listKind = 'ol';
      }
      const li = el('li', null, list);
      appendInline(li, olMatch[1].trim());
      continue;
    }

    const headMatch = /^\s*#{1,6}\s+(.+)$/.exec(raw);
    if (headMatch) {
      flushParagraph();
      flushList();
      const p = el('p', 'md-head', parent);
      const strong = el('strong', null, p);
      appendInline(strong, headMatch[1].trim());
      continue;
    }

    flushList();
    paragraph.push(trimmed);
  }

  flushParagraph();
  flushList();
}
