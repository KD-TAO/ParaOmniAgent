// Small DOM helpers. Everything that carries server or user text goes through
// textContent: no innerHTML anywhere in this app, so an event that contains
// "<img onerror=…>" renders as those characters and nothing else.

export function el(tag, cls, parent, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (parent) parent.appendChild(node);
  return node;
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

export function show(node, visible) {
  node.hidden = !visible;
}

export function setText(node, text) {
  node.textContent = text === undefined || text === null ? '' : String(text);
}

/** set a style property from code (CSP forbids inline style attributes in markup, not this) */
export function css(node, prop, value) {
  node.style.setProperty(prop, value);
  return node;
}

export function on(node, type, handler, options) {
  node.addEventListener(type, handler, options);
}

export const byId = (id) => document.getElementById(id);
