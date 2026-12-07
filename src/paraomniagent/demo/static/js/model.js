// The run as the page understands it: events in, a small state object out.
//
// Blocked or rejected retry turns are folded into the next accepted turn so the
// trace shows one continuous turn sequence (Turn 1, Turn 2, ...) with merged
// thinking and only the action that actually ran.

import { callWindow, toolInfo } from './format.js';

export class RunState {
  constructor() {
    this.meta = null;
    this.turns = new Map();         // displayRound → turn
    this.order = [];                // displayRounds, in the order they appeared
    this.media = [];                // every media item the agent received
    this.answer = null;             // {answer, choice, status, incomplete, round}
    this.done = null;               // the done record
    this.cancelled = null;
    this.error = null;
    this.rawToDisplay = new Map();  // raw round → displayRound
    this.bufferedThinks = new Map();// raw round → buffered think text before action
    this.pendingThinks = [];        // thinking chunks carried over from refused turns
    this.lastRefusal = null;        // latest refusal summary while unrecovered
    this.unrecoveredRefusal = null; // refusal kept if the run ends without recovering
  }

  turn(round) {
    const key = Number(round) || 0;
    let turn = this.turns.get(key);
    if (!turn) {
      turn = { round: key, think: '', call: null, result: null, subs: new Map(),
               answer: null, blocked: null, rejected: null };
      this.turns.set(key, turn);
      this.order.push(key);
    }
    return turn;
  }

  get turnList() {
    return this.order.map((round) => this.turns.get(round));
  }

  /** bind a raw round to a display round and fold any pending refusal thinking into it */
  commitTurn(rawRound) {
    const raw = Number(rawRound) || 0;
    if (this.rawToDisplay.has(raw)) {
      return this.turn(this.rawToDisplay.get(raw));
    }
    const displayRound = this.order.length + 1;
    this.rawToDisplay.set(raw, displayRound);
    const turn = this.turn(displayRound);
    const ownThink = this.bufferedThinks.has(raw) ? this.bufferedThinks.get(raw) : '';
    this.bufferedThinks.delete(raw);
    const chunks = [...this.pendingThinks, ownThink]
      .map((chunk) => String(chunk || '').trim())
      .filter(Boolean);
    if (chunks.length) turn.think = chunks.join('\n\n');
    this.pendingThinks = [];
    this.lastRefusal = null;
    return turn;
  }

  flushUnrecovered() {
    if (this.lastRefusal) {
      this.unrecoveredRefusal = this.lastRefusal;
      this.lastRefusal = null;
    }
    this.pendingThinks = [];
    this.bufferedThinks.clear();
  }

  /** apply one event; returns the display rounds whose view needs redrawing */
  apply(event) {
    const type = event && event.type;
    switch (type) {
      case 'meta':
        this.meta = event;
        return [];
      case 'think': {
        const raw = Number(event.round) || 0;
        const text = typeof event.text === 'string' ? event.text : '';
        if (this.rawToDisplay.has(raw)) {
          const turn = this.turn(this.rawToDisplay.get(raw));
          turn.think = text;
          return [turn.round];
        }
        this.bufferedThinks.set(raw, text);
        return [];
      }
      case 'tool_start': {
        const turn = this.commitTurn(event.round);
        turn.call = {
          action: event.action,
          range: event.range,
          params: event.params || {},
          window: callWindow(event),
        };
        turn.result = null;
        return [turn.round];
      }
      case 'tool_result': {
        const turn = this.commitTurn(event.round);
        if (!turn.call) {
          turn.call = { action: event.action, range: event.range, params: {},
                        window: callWindow(event) };
        }
        turn.result = { nFrames: event.n_frames, media: event.media || null };
        const item = this.addMedia({
          round: turn.round, action: event.action, via: 'main',
          window: turn.call.window, media: event.media,
        });
        turn.result.mediaKey = item ? item.key : null;
        return [turn.round];
      }
      case 'tool_blocked': {
        const raw = Number(event.round) || 0;
        const ownThink = this.bufferedThinks.has(raw) ? this.bufferedThinks.get(raw) : '';
        this.bufferedThinks.delete(raw);
        if (ownThink && ownThink.trim()) this.pendingThinks.push(ownThink.trim());
        const name = toolInfo(event.action).name;
        const reason = typeof event.reason === 'string' ? event.reason.trim() : '';
        this.lastRefusal = reason ? `${name} was refused: ${reason}` : `${name} was refused.`;
        return [];
      }
      case 'turn_rejected': {
        const raw = Number(event.round) || 0;
        const ownThink = this.bufferedThinks.has(raw) ? this.bufferedThinks.get(raw) : '';
        this.bufferedThinks.delete(raw);
        if (ownThink && ownThink.trim()) this.pendingThinks.push(ownThink.trim());
        const actions = Array.isArray(event.actions) ? event.actions.filter(Boolean) : [];
        const reason = typeof event.reason === 'string' ? event.reason.trim() : '';
        const head = actions.length ? `Turn rejected (${actions.join(', ')})` : 'Turn rejected';
        this.lastRefusal = reason ? `${head}: ${reason}` : `${head}.`;
        return [];
      }
      case 'agent_start': {
        const turn = this.commitTurn(event.round);
        for (const call of event.calls || []) {
          turn.subs.set(Number(call.index), {
            index: Number(call.index),
            subagentType: call.subagent_type,
            range: call.range,
            window: callWindow(call),
            description: call.description || '',
            prompt: call.prompt || '',
            fps: call.fps,
            resolution: call.resolution,
            report: null,
            incomplete: null,
            mediaKey: null,
            pending: true,
          });
        }
        return [turn.round];
      }
      case 'agent_done': {
        const turn = this.commitTurn(event.round);
        const index = Number(event.index);
        const sub = turn.subs.get(index) || { index, subagentType: event.subagent_type,
          range: event.range, window: callWindow(event), description: '', prompt: '' };
        sub.pending = false;
        sub.report = typeof event.text === 'string' ? event.text : '';
        sub.incomplete = event.incomplete || null;
        const item = this.addMedia({
          round: turn.round, action: event.subagent_type, via: 'sub', index,
          window: sub.window, media: event.media,
        });
        sub.mediaKey = item ? item.key : null;
        turn.subs.set(index, sub);
        return [turn.round];
      }
      case 'answer': {
        const turn = this.commitTurn(event.round);
        turn.answer = {
          answer: typeof event.answer === 'string' ? event.answer : '',
          choice: event.choice || null,
          status: event.status || null,
          incomplete: event.incomplete || null,
        };
        this.answer = { ...turn.answer, round: turn.round };
        return [turn.round];
      }
      case 'cancelled':
        this.cancelled = { round: event.round, reason: event.reason || 'cancelled' };
        this.flushUnrecovered();
        return [];
      case 'error':
        this.error = typeof event.message === 'string' ? event.message : 'The run failed.';
        this.flushUnrecovered();
        return [];
      case 'done':
        this.done = event.record || {};
        this.flushUnrecovered();
        if (!this.answer && this.done.answer) {
          this.answer = { answer: this.done.answer, choice: this.done.choice || null,
                          status: this.done.status || null,
                          incomplete: this.done.incomplete || null, round: null };
        }
        return [];
      case 'round':
      default:
        return [];
    }
  }

  addMedia({ round, action, via, index, window, media }) {
    if (!media || !Array.isArray(media.files) || media.files.length === 0) return null;
    const key = `m${this.media.length}`;
    const item = {
      key, round, action, via, index: index || 0, window: window || null,
      kind: media.kind || action,
      seconds: media.seconds,
      frames: media.frames,
      fps: media.fps,
      resolution: media.resolution,
      timestamps: Array.isArray(media.timestamps) ? media.timestamps : null,
      files: media.files.map(String),
    };
    this.media.push(item);
    return item;
  }

  mediaByKey(key) {
    return this.media.find((item) => item.key === key) || null;
  }

  /** every file the run produced, for the client-side export */
  allFiles() {
    const files = [];
    for (const item of this.media) for (const file of item.files) files.push(file);
    return [...new Set(files)];
  }

  get duration() {
    return this.meta && Number.isFinite(Number(this.meta.duration)) ? Number(this.meta.duration) : 0;
  }
}

/**
 * Multi-turn conversation state: one RunState per user Q&A exchange (Turn 1,
 * Follow-up 1, Follow-up 2, ...) while sharing top-level video metadata and
 * aggregating media files across every turn for export.
 */
export class ConversationState {
  constructor() {
    this.meta = null;
    this.exchanges = new Map();     // turnNumber (1, 2, ...) -> {turn, question, state, finished}
    this.exchangeOrder = [];
    this.activeTurn = 1;
    this.ensureExchange(1, '');
  }

  ensureExchange(turnNumber, question = '') {
    const key = Math.max(1, Number(turnNumber) || 1);
    let ex = this.exchanges.get(key);
    if (!ex) {
      ex = { turn: key, question: question || '', state: new RunState(), finished: false };
      if (this.meta) ex.state.meta = this.meta;
      this.exchanges.set(key, ex);
      this.exchangeOrder.push(key);
    } else if (question && !ex.question) {
      ex.question = question;
    }
    return ex;
  }

  get exchangeList() {
    return this.exchangeOrder.map((turn) => this.exchanges.get(turn));
  }

  get latestExchange() {
    return this.exchanges.get(this.exchangeOrder[this.exchangeOrder.length - 1]);
  }

  apply(event) {
    const type = event && event.type;
    if (type === 'meta') {
      this.meta = event;
      const first = this.ensureExchange(1, typeof event.question === 'string' ? event.question : '');
      first.state.apply(event);
      this.activeTurn = 1;
      return { turn: 1, touched: [], created: false };
    }
    if (type === 'turn_start') {
      const turnNo = Math.max(2, Number(event.turn) || this.exchangeOrder.length + 1);
      const existed = this.exchanges.has(turnNo);
      const question = typeof event.question === 'string' ? event.question : '';
      const ex = this.ensureExchange(turnNo, question);
      if (question) ex.question = question;
      ex.finished = false;
      this.activeTurn = turnNo;
      return { turn: turnNo, touched: [], created: !existed };
    }
    const turnNo = Number(event && event.turn) || this.activeTurn || 1;
    const existed = this.exchanges.has(turnNo);
    const ex = this.ensureExchange(turnNo, '');
    this.activeTurn = turnNo;
    const touched = ex.state.apply(event);
    if (type === 'done') ex.finished = true;
    return { turn: turnNo, touched, created: !existed };
  }

  allFiles() {
    const files = [];
    for (const ex of this.exchangeList) {
      for (const file of ex.state.allFiles()) files.push(file);
    }
    return [...new Set(files)];
  }

  get duration() {
    return this.meta && Number.isFinite(Number(this.meta.duration)) ? Number(this.meta.duration) : 0;
  }
}
