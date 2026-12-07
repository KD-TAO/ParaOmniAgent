// The backend, as this page uses it.
//
// Every URL is relative (no leading slash) so the page also works behind a path
// prefix proxy. The API key travels only in the request header of POST api/runs:
// it is never put in a URL, in storage, or in anything this module logs.

const KEY_HEADER_DEFAULT = 'X-DashScope-API-Key';

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function readError(response, fallback) {
  let message = fallback;
  try {
    const body = await response.json();
    if (body && typeof body.error === 'string' && body.error) message = body.error;
  } catch (err) {
    /* a non-JSON error body: keep the fallback */
  }
  return new ApiError(message, response.status);
}

export async function getConfig() {
  const response = await fetch('api/config', { headers: { accept: 'application/json' } });
  if (!response.ok) throw await readError(response, 'The server did not return its configuration.');
  return response.json();
}

/**
 * Start a run. Uses XMLHttpRequest for upload progress; resolves with the run id.
 * `signal` aborts the upload. The key goes in the configured header only.
 */
export function startRun({ video, question, options, questionStyle, reasoningEffort, apiKey,
                           keyHeader = KEY_HEADER_DEFAULT, onProgress, signal }) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('video', video, video.name);
    form.append('question', question);
    for (const option of options || []) form.append('option', option);
    if (questionStyle) form.append('question_style', questionStyle);
    if (reasoningEffort) form.append('reasoning_effort', reasoningEffort);

    const request = new XMLHttpRequest();
    request.open('POST', 'api/runs', true);
    request.responseType = 'text';
    if (apiKey) request.setRequestHeader(keyHeader, apiKey);
    if (onProgress) {
      request.upload.onprogress = (event) => {
        if (event.lengthComputable) onProgress(event.loaded, event.total);
      };
    }
    const abort = () => request.abort();
    if (signal) {
      if (signal.aborted) {
        reject(new DOMException('Aborted', 'AbortError'));
        return;
      }
      signal.addEventListener('abort', abort, { once: true });
    }
    const cleanup = () => signal && signal.removeEventListener('abort', abort);
    request.onload = () => {
      cleanup();
      let body = null;
      try {
        body = JSON.parse(request.responseText);
      } catch (err) {
        body = null;
      }
      if (request.status === 201 && body && body.run_id) {
        resolve(String(body.run_id));
        return;
      }
      const message = body && typeof body.error === 'string' && body.error
        ? body.error
        : 'The run could not be started.';
      reject(new ApiError(message, request.status));
    };
    request.onerror = () => {
      cleanup();
      reject(new ApiError('The connection to the server failed.', 0));
    };
    request.onabort = () => {
      cleanup();
      reject(new DOMException('Aborted', 'AbortError'));
    };
    request.send(form);
  });
}

export async function cancelRun(runId) {
  const response = await fetch(`api/runs/${encodeURIComponent(runId)}/cancel`, { method: 'POST' });
  if (!response.ok) throw await readError(response, 'The run could not be cancelled.');
  return response.json();
}

export async function sendFollowup(runId, { question, apiKey, keyHeader = KEY_HEADER_DEFAULT }) {
  const headers = { 'content-type': 'application/json', accept: 'application/json' };
  if (apiKey) headers[keyHeader] = apiKey;
  const response = await fetch(`api/runs/${encodeURIComponent(runId)}/followup`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ question }),
  });
  if (!response.ok) throw await readError(response, 'The follow-up could not be started.');
  return response.json();
}

export function videoUrl(runId) {
  return `api/runs/${encodeURIComponent(runId)}/video`;
}

export function releaseRun(runId) {
  fetch(`api/runs/${encodeURIComponent(runId)}`, { method: 'DELETE', keepalive: true })
    .catch(() => {});
}

export async function getTrajectory(runId) {
  const response = await fetch(`api/runs/${encodeURIComponent(runId)}/trajectory`);
  if (!response.ok) throw await readError(response, 'The trajectory is not available.');
  return response.json();
}

export async function uploadReplay(file, signal) {
  const form = new FormData();
  form.append('file', file, file.name);
  const response = await fetch('api/replays', { method: 'POST', body: form, signal });
  if (!response.ok) throw await readError(response, 'The file could not be imported.');
  return response.json();
}

export async function getReplay(replayId) {
  const response = await fetch(`api/replays/${encodeURIComponent(replayId)}`);
  if (!response.ok) throw await readError(response, 'The replay could not be read.');
  return response.json();
}

/** media files keep their relative path; each segment is encoded separately */
export function mediaUrl(kind, id, file) {
  const path = String(file).split('/').map(encodeURIComponent).join('/');
  return `api/${kind}/${encodeURIComponent(id)}/media/${path}`;
}

export async function getPeaks(kind, id, file, count) {
  const url = `api/${kind}/${encodeURIComponent(id)}/peaks?file=${encodeURIComponent(file)}`
    + `&count=${encodeURIComponent(count)}`;
  const response = await fetch(url);
  if (!response.ok) throw await readError(response, 'The waveform is not available.');
  const body = await response.json();
  return Array.isArray(body.peaks) ? body.peaks : [];
}

/**
 * The run's event stream.
 *
 * EventSource reconnects on its own and resumes with Last-Event-ID, so a dropped
 * connection never restarts the run. Events are delivered in order and at most
 * once (ids are tracked here as well, in case a resume overlaps). On `done` the
 * stream is closed explicitly, which is what stops EventSource from reopening it.
 */
export function openEvents(runId, { onEvent, onState, after = -1 } = {}) {
  const TYPES = ['meta', 'turn_start', 'think', 'tool_start', 'tool_result', 'tool_blocked',
    'turn_rejected', 'agent_start', 'agent_done', 'round', 'answer', 'cancelled', 'error', 'done'];
  let source = null;
  let lastId = after;
  let closed = false;
  let failures = 0;
  let probing = false;

  const state = (name, detail) => onState && onState(name, detail);

  function close() {
    closed = true;
    if (source) {
      source.close();
      source = null;
    }
  }

  function deliver(event) {
    const id = Number(event.lastEventId);
    if (Number.isFinite(id)) {
      if (id <= lastId) return;      // a resume replayed something already seen
      lastId = id;
    }
    let payload = null;
    try {
      payload = JSON.parse(event.data);
    } catch (err) {
      return;                        // not our event: ignore rather than crash the stream
    }
    if (!payload || typeof payload !== 'object') return;
    failures = 0;
    onEvent(payload, Number.isFinite(id) ? id : lastId);
    if (payload.type === 'done' && !payload.more) {
      close();
      state('ended');
    }
  }

  function connect() {
    if (closed) return;
    const base = `api/runs/${encodeURIComponent(runId)}/events`;
    source = new EventSource(lastId >= 0 ? `${base}?after=${lastId}` : base);
    source.onopen = () => {
      failures = 0;
      state('open');
    };
    for (const type of TYPES) source.addEventListener(type, deliver);
    source.onerror = () => {
      if (closed) return;
      failures += 1;
      // EventSource hides the status code, so ask once whether the run is still there.
      if (!probing) {
        probing = true;
        fetch(`${base}?after=${lastId}`, { method: 'GET', headers: { accept: 'text/event-stream' } })
          .then((response) => {
            probing = false;
            if (response.body && response.body.cancel) response.body.cancel();
            if (closed) return;
            if (response.status === 404) {
              close();
              state('gone');
            }
          })
          .catch(() => {
            probing = false;
          });
      }
      if (failures >= 8) {
        close();
        state('failed');
        return;
      }
      state('reconnecting', { attempt: failures });
    };
  }

  connect();
  return { close, get lastId() { return lastId; } };
}
